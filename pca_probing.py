"""
PCA linear probing sweep for month modular arithmetic prompts.

For each row in a modulo-month dataset, this script runs the model on the
canonical prompt (`prompt_fixed`), extracts an activation vector at one coarse
position and layer, projects the activation matrix onto its first PCA components,
and fits the first-harmonic circular regression

    sin(2 pi m_i / T), cos(2 pi m_i / T) = beta_0 + sum_j beta_j z_ij + epsilon_i,

where i indexes prompts, j indexes PCA components, z_ij is the PCA score,
m_i is the row["input"] month for the input position and row["answer"] month
for the last-token position, and T defaults to 12.

The reported metric is the average R^2 across the first sine and first cosine
target regressions. The CSV schema is exactly:

    position,layer,average_r2

The default positions are `input` and `last_token`; the offset position is not
used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import torch
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.utilities import get_act_name

from utils import (
    find_text_token_position,
    n_layers_from_hook_dict,
    prompt_tokens,
    rotate_existing_output,
)

MODEL = "microsoft/Phi-mini-MoE-instruct"

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

PatchPosition = Literal["input", "last_token"]
PatchSiteKind = Literal["mlp_out", "resid_pre", "resid_mid", "resid_post"]

POSITIONS: list[PatchPosition] = ["input", "last_token"]
MONTHS: list[str] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTH_TO_INDEX = {month.lower(): idx for idx, month in enumerate(MONTHS)}


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    """Load JSONL rows, optionally taking a deterministic random subset."""

    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    if limit is not None:
        rng = random.Random(0)
        rows = rng.sample(rows, k=min(limit, len(rows)))

    return rows


def boot_model(
    model_name_or_path: str,
    dtype_name: str,
    device_map: str | None,
    trust_remote_code: bool,
):
    """Load a TransformerBridge model using the repository convention."""

    if dtype_name not in DTYPE_MAP:
        valid = ", ".join(sorted(DTYPE_MAP))
        raise ValueError(f"Unknown dtype {dtype_name!r}. Valid choices: {valid}")

    kwargs = {
        "dtype": DTYPE_MAP[dtype_name],
        "trust_remote_code": trust_remote_code,
    }
    if device_map is not None and device_map.lower() != "none":
        kwargs["device_map"] = device_map
    else:
        kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    model = TransformerBridge.boot_transformers(model_name_or_path, **kwargs)
    model.eval()
    return model


def site_candidates(layer: int, kind: PatchSiteKind) -> list[str]:
    """Return plausible hook names for a layer and activation-site kind."""

    if kind == "mlp_out":
        return [
            f"blocks.{layer}.mlp.hook_out",
            get_act_name("mlp_out", layer),
            f"blocks.{layer}.hook_mlp_out",
        ]
    if kind == "resid_pre":
        return [get_act_name("resid_pre", layer), f"blocks.{layer}.hook_resid_pre"]
    if kind == "resid_mid":
        return [get_act_name("resid_mid", layer), f"blocks.{layer}.hook_resid_mid"]
    if kind == "resid_post":
        return [get_act_name("resid_post", layer), f"blocks.{layer}.hook_resid_post"]

    raise ValueError(f"Unsupported site kind: {kind!r}")


def resolve_site(model, layer: int, kind: PatchSiteKind) -> str:
    """Resolve the concrete hook name for a layer and activation-site kind."""

    for name in site_candidates(layer, kind):
        if name in model.hook_dict:
            return name

    nearby = [key for key in model.hook_dict.keys() if f"blocks.{layer}." in key]
    nearby_text = "\n".join(nearby[:80])
    raise KeyError(
        f"No hook site found for layer={layer}, kind={kind!r}. "
        f"Nearby hooks:\n{nearby_text}"
    )


def run_with_cache_sites(model, tokens: torch.Tensor, sites: set[str]):
    """Run the model once and cache the requested activation sites."""

    with torch.no_grad():
        try:
            return model.run_with_cache(tokens, names_filter=lambda name: name in sites)
        except TypeError:
            try:
                return model.run_with_cache(tokens, names_filter=list(sites))
            except TypeError:
                return model.run_with_cache(tokens)


def receiver_position(
    model,
    row: dict,
    position: PatchPosition,
    receiver_tokens: torch.Tensor,
) -> int:
    """Return the token position used for the probe."""

    if position == "input":
        return find_text_token_position(model, row["prompt_fixed"], row["input"])
    if position == "last_token":
        return receiver_tokens.shape[1] - 1

    raise ValueError(f"Unsupported position: {position!r}")


def normalized_month_index(month_name: str) -> int:
    """Map a full English month name to a zero-based circular index."""

    normalized = month_name.strip().strip(".,;:!?()[]{}\"'").lower()
    if normalized not in MONTH_TO_INDEX:
        valid = ", ".join(MONTHS)
        raise ValueError(f"Unknown month {month_name!r}. Expected one of: {valid}")

    return MONTH_TO_INDEX[normalized]


def circular_targets(rows: list[dict], period: int, field: str) -> torch.Tensor:
    """Build first-harmonic regression targets [sin(2*pi*m/T), cos(2*pi*m/T)]."""

    month_indices = torch.tensor(
        [normalized_month_index(row[field]) for row in rows], dtype=torch.float32
    )
    angles = 2.0 * math.pi * month_indices / float(period)
    return torch.stack([torch.sin(angles), torch.cos(angles)], dim=1)


def month_indices(rows: list[dict], field: str) -> torch.Tensor:
    """Return zero-based month indices from a row field."""

    return torch.tensor(
        [normalized_month_index(row[field]) for row in rows], dtype=torch.float32
    )


def target_field_for_position(position: PatchPosition) -> str:
    """Return the dataset field whose month should be probed at a position."""

    return "input" if position == "input" else "answer"


def collect_activation_matrices(
    model,
    rows: list[dict],
    layers: list[int],
    positions: list[PatchPosition],
    site_kind: PatchSiteKind,
) -> dict[tuple[PatchPosition, int], torch.Tensor]:
    """Collect one activation matrix per `(position, layer)` key."""

    sites_by_layer = {layer: resolve_site(model, layer, site_kind) for layer in layers}
    requested_sites = set(sites_by_layer.values())
    activations: dict[tuple[PatchPosition, int], list[torch.Tensor]] = {
        (position, layer): [] for position in positions for layer in layers
    }

    for row_idx, row in enumerate(rows):
        receiver_tokens = prompt_tokens(model, row["prompt_fixed"])
        positions_by_name = {
            position: receiver_position(model, row, position, receiver_tokens)
            for position in positions
        }

        _, cache = run_with_cache_sites(model, receiver_tokens, requested_sites)
        missing_sites = [site for site in requested_sites if site not in cache]
        if missing_sites:
            available = "\n".join(str(key) for key in cache.keys())
            raise KeyError(
                "Some requested sites were not cached: "
                f"{missing_sites!r}. Available keys:\n{available}"
            )

        for layer, site in sites_by_layer.items():
            value = cache[site]
            if value.ndim != 3:
                raise ValueError(
                    f"Expected rank-3 activation at {site}, got shape {tuple(value.shape)}."
                )

            for position in positions:
                pos = positions_by_name[position]
                if pos >= value.shape[1]:
                    raise ValueError(
                        f"Position {pos} exceeds sequence length {value.shape[1]} "
                        f"for row {row_idx}, layer {layer}, site {site}."
                    )

                vec = value[0, pos, :].detach().float().cpu()
                activations[(position, layer)].append(vec)

        if (row_idx + 1) % 25 == 0 or row_idx + 1 == len(rows):
            print(f"Collected activations for {row_idx + 1}/{len(rows)} rows")

    return {key: torch.stack(vectors, dim=0) for key, vectors in activations.items()}


def first_pca_scores(x: torch.Tensor, num_pcs: int) -> torch.Tensor:
    """Return scores on the first principal components of rows in `x`."""

    if x.ndim != 2:
        raise ValueError(
            f"Expected a rank-2 activation matrix, got shape {tuple(x.shape)}"
        )
    if x.shape[0] < 2:
        raise ValueError("Need at least two rows to fit PCA and compute R^2.")

    centered = x.float() - x.float().mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    k = min(num_pcs, vh.shape[0])
    if k < 1:
        raise ValueError("Could not compute any PCA components.")

    return centered @ vh[:k, :].T


def fit_harmonic_targets(
    scores: torch.Tensor, targets: torch.Tensor
) -> tuple[list[float], torch.Tensor]:
    """Fit first-harmonic targets from PCA scores and return R^2 values and fits."""

    if scores.ndim != 2:
        raise ValueError(f"Expected rank-2 PCA scores, got shape {tuple(scores.shape)}")
    if targets.ndim != 2:
        raise ValueError(
            f"Expected rank-2 circular targets, got shape {tuple(targets.shape)}"
        )
    if targets.shape[0] != scores.shape[0]:
        raise ValueError(
            f"Target rows ({targets.shape[0]}) and score rows ({scores.shape[0]}) differ."
        )

    scores = scores.to(dtype=torch.float32)
    targets = targets.to(dtype=torch.float32, device=scores.device)
    intercept = torch.ones(
        (scores.shape[0], 1), dtype=scores.dtype, device=scores.device
    )
    design = torch.cat([intercept, scores], dim=1)
    beta = torch.linalg.lstsq(design, targets).solution
    fitted = design @ beta
    residual = targets - fitted

    sse = (residual * residual).sum(dim=0)
    centered_targets = targets - targets.mean(dim=0, keepdim=True)
    sst = (centered_targets * centered_targets).sum(dim=0)

    r2_values: list[float] = []
    for target_idx in range(targets.shape[1]):
        if float(sst[target_idx]) <= 0.0:
            r2_values.append(float("nan"))
        else:
            r2_values.append(float(1.0 - sse[target_idx] / sst[target_idx]))

    return r2_values, fitted


def average_finite(values: list[float]) -> float:
    """Average finite values and fail loudly if none are finite."""

    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        raise ValueError(f"No finite R^2 values to average: {values!r}")

    return sum(finite) / len(finite)


def evaluate_pca_probes(
    activation_matrices: dict[tuple[PatchPosition, int], torch.Tensor],
    rows: list[dict],
    layers: list[int],
    positions: list[PatchPosition],
    num_pcs: int,
    period: int,
) -> list[dict]:
    """Compute average first-harmonic R^2 for each `(position, layer)`."""

    results: list[dict] = []

    for position in positions:
        target_field = target_field_for_position(position)
        targets = circular_targets(rows, period=period, field=target_field)
        for layer in layers:
            x = activation_matrices[(position, layer)]
            scores = first_pca_scores(x, num_pcs=num_pcs)
            r2_values, _ = fit_harmonic_targets(scores, targets)
            average_r2 = average_finite(r2_values)
            result = {
                "position": position,
                "layer": layer,
                "average_r2": average_r2,
            }
            results.append(result)
            print(
                {
                    **result,
                    "target_r2": [round(value, 6) for value in r2_values],
                }
            )

    return sort_result_rows(results)


def sort_result_rows(rows: list[dict]) -> list[dict]:
    """Sort result rows by position and layer."""

    position_order = {position: idx for idx, position in enumerate(POSITIONS)}
    return sorted(
        rows,
        key=lambda row: (position_order.get(row["position"], 999), row["layer"]),
    )


def write_results(path: Path, rows: list[dict]) -> None:
    """Rotate any existing output file and write aggregate probe results."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rotate_existing_output(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["position", "layer", "average_r2"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(sort_result_rows(rows))


def load_result_rows(path: Path) -> list[dict]:
    """Load aggregate probe rows from a CSV results file."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "position": row["position"],
                    "layer": int(row["layer"]),
                    "average_r2": float(row["average_r2"]),
                }
            )

    return sort_result_rows(rows)


def plot_average_r2(rows: list[dict], output_path: Path) -> None:
    """Plot average R^2 by layer, using one curve per position."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    legend_labels = {
        "input": "input concept at input token",
        "last_token": "output concept at last token",
    }
    positions = [
        position
        for position in POSITIONS
        if any(row["position"] == position for row in rows)
    ]

    fig, ax = plt.subplots(figsize=(9.0, 5.5), constrained_layout=True)
    for position in positions:
        position_rows = sorted(
            [row for row in rows if row["position"] == position],
            key=lambda row: row["layer"],
        )
        layers = [row["layer"] for row in position_rows]
        average_r2 = [row["average_r2"] for row in position_rows]
        ax.plot(layers, average_r2, marker="o", label=legend_labels[position])

    ax.set_xlabel("layer")
    ax.set_ylabel("average R^2 over sine/cosine targets")
    ax.set_title("First-harmonic month probe from PCA scores")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {output_path}")


def plot_pca_cycles(
    activation_matrices: dict[tuple[PatchPosition, int], torch.Tensor],
    rows: list[dict],
    layers: list[int],
    positions: list[PatchPosition],
    num_pcs: int,
    period: int,
    output_dir: Path,
) -> None:
    """Plot fitted first-harmonic cycles from PCA probes for each layer."""

    output_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("hsv", period)

    for position in positions:
        target_field = target_field_for_position(position)
        targets = circular_targets(rows, period=period, field=target_field)
        colors = month_indices(rows, target_field).tolist()

        for layer in layers:
            x = activation_matrices[(position, layer)]
            scores = first_pca_scores(x, num_pcs=num_pcs)
            _, fitted = fit_harmonic_targets(scores, targets)
            fitted = fitted.detach().cpu()

            fig, ax = plt.subplots(figsize=(6.0, 6.0), constrained_layout=True)
            scatter = ax.scatter(
                fitted[:, 1],
                fitted[:, 0],
                c=colors,
                cmap=cmap,
                vmin=-0.5,
                vmax=period - 0.5,
                s=28,
                alpha=0.85,
                edgecolors="none",
            )
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.25)
            ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.25)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("fitted cos")
            ax.set_ylabel("fitted sin")
            ax.set_title(f"{target_field} cycle from PCA scores, layer {layer}")
            ax.grid(True, alpha=0.25)
            colorbar = fig.colorbar(scatter, ax=ax, ticks=list(range(period)))
            if period == len(MONTHS):
                colorbar.ax.set_yticklabels(MONTHS)
            colorbar.set_label(target_field)

            output_path = output_dir / f"{target_field}_layer_{layer}.png"
            fig.savefig(output_path, dpi=200)
            plt.close(fig)
            print(f"Wrote {output_path}")


def parse_layers(layers_text: str, n_layers: int) -> list[int]:
    """Parse comma-separated layer IDs and validate them against model depth."""

    layers = []
    for part in layers_text.split(","):
        part = part.strip()
        if not part:
            continue
        layer = int(part)
        if layer < 0 or layer >= n_layers:
            raise ValueError(
                f"Layer {layer} is outside valid range [0, {n_layers - 1}]."
            )
        layers.append(layer)

    if not layers:
        raise ValueError("--layers did not contain any valid layer IDs.")

    return layers


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the PCA probing sweep."""

    parser = argparse.ArgumentParser(
        description="PCA first-harmonic month probing sweep."
    )
    parser.add_argument("--model", default=os.environ.get("MODEL", MODEL))
    parser.add_argument("--dataset", default="datasets/months.jsonl")
    parser.add_argument("--output", default="results/pca_probing.csv")
    parser.add_argument("--plot-output", default="results/pca_probing_average_r2.png")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_MAP))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--site-kind",
        default="resid_post",
        choices=["mlp_out", "resid_pre", "resid_mid", "resid_post"],
    )
    parser.add_argument("--num-pcs", type=int, default=5)
    parser.add_argument("--period", type=int, default=12)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-layer", type=int, default=None)
    parser.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer IDs to sweep. Overrides --max-layer when set.",
    )
    parser.add_argument(
        "--position",
        default=None,
        choices=POSITIONS,
        help="Run only one coarse position. Defaults to input and last_token.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only plot average R^2 curves from --output; skip model loading and evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.num_pcs < 1:
        raise ValueError("--num-pcs must be at least 1.")
    if args.period < 1:
        raise ValueError("--period must be at least 1.")

    if args.plot_only:
        result_rows = load_result_rows(Path(args.output))
        plot_average_r2(result_rows, Path(args.plot_output))
        raise SystemExit(0)

    rows = load_rows(Path(args.dataset), limit=args.max_rows)
    if len(rows) < 2:
        raise ValueError("Need at least two dataset rows to fit PCA and compute R^2.")

    model = boot_model(args.model, args.dtype, args.device_map, args.trust_remote_code)

    n_layers = n_layers_from_hook_dict(model)
    if args.layers is not None:
        layers = parse_layers(args.layers, n_layers)
    else:
        stop_layer = (
            n_layers if args.max_layer is None else min(args.max_layer, n_layers)
        )
        layers = list(range(stop_layer))

    if not layers:
        raise ValueError("No layers selected.")

    positions: list[PatchPosition] = (
        [args.position] if args.position is not None else POSITIONS
    )

    activation_matrices = collect_activation_matrices(
        model=model,
        rows=rows,
        layers=layers,
        positions=positions,
        site_kind=args.site_kind,
    )
    result_rows = evaluate_pca_probes(
        activation_matrices=activation_matrices,
        rows=rows,
        layers=layers,
        positions=positions,
        num_pcs=args.num_pcs,
        period=args.period,
    )

    write_results(Path(args.output), result_rows)
    print(f"Wrote {args.output}")
    plot_average_r2(result_rows, Path(args.plot_output))
    plot_pca_cycles(
        activation_matrices=activation_matrices,
        rows=rows,
        layers=layers,
        positions=positions,
        num_pcs=args.num_pcs,
        period=args.period,
        output_dir=Path("results/pca_probing_cycle"),
    )

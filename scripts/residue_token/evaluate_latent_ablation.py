"""Evaluate latent ablations for one checkpoint from each residue-TAE ensemble."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from ai_arr.core.residue_token_cache import source_file_manifest
from ai_arr.core.trajectory_dataset import (
    MultiResidueTokenDataset,
    ResidueTokenDataset,
    parse_filename,
    structure_residues,
)
from ai_arr.utils.utils_tae import load_model_and_config


@dataclass(frozen=True)
class SplitMetrics:
    sample_count: int
    element_count: int
    normal_full_mse: float
    zero_latent_full_mse: float
    shuffled_latent_full_mse: float
    elapsed_seconds: float

    @property
    def zero_ratio(self) -> float:
        return self.zero_latent_full_mse / self.normal_full_mse

    @property
    def shuffle_ratio(self) -> float:
        return self.shuffled_latent_full_mse / self.normal_full_mse


@dataclass(frozen=True)
class CheckpointResult:
    run_name: str
    checkpoint_prefix: str
    mask_probability: float
    epochs: int
    train: SplitMetrics
    validation: SplitMetrics


def evaluate_loader(
        model,
        loader,
        *,
        device: str,
) -> SplitMetrics:
    """Compute unmasked full MSE for normal, zero, and batch-shifted latents."""

    squared_error = {condition: 0.0 for condition in ("normal", "zero", "shuffle")}
    element_count = 0
    sample_count = 0
    started = time.perf_counter()
    model.eval()

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x.to(device, non_blocking=True)
            if x.size(0) < 2:
                raise ValueError(
                    "Shuffled-latent evaluation requires at least two samples in every "
                    f"batch; batch {batch_index} has {x.size(0)}"
                )
            for condition in squared_error:
                reconstruction = model(
                    x,
                    decoder_mask=None,
                    latent_ablation=condition,
                )
                squared_error[condition] += float(
                    torch.nn.functional.mse_loss(
                        reconstruction,
                        x,
                        reduction="sum",
                    ).item()
                )
            sample_count += x.size(0)
            element_count += x.numel()

    if element_count == 0:
        raise ValueError("Cannot evaluate an empty data loader")
    return SplitMetrics(
        sample_count=sample_count,
        element_count=element_count,
        normal_full_mse=squared_error["normal"] / element_count,
        zero_latent_full_mse=squared_error["zero"] / element_count,
        shuffled_latent_full_mse=squared_error["shuffle"] / element_count,
        elapsed_seconds=time.perf_counter() - started,
    )


def discover_checkpoint_prefixes(
        ensemble_root: Path,
        model_index: int,
) -> list[Path]:
    pattern = f"*/checkpoints/*_{model_index}.json"
    config_paths = sorted(ensemble_root.glob(pattern))
    prefixes = [path.with_suffix("") for path in config_paths]
    missing_weights = [prefix.with_suffix(".pth") for prefix in prefixes
                       if not prefix.with_suffix(".pth").is_file()]
    if missing_weights:
        raise FileNotFoundError(f"Missing checkpoint weights: {missing_weights}")
    if not prefixes:
        raise FileNotFoundError(
            f"No model {model_index} checkpoints found below {ensemble_root}"
        )
    return prefixes


def load_checkpoint_config(prefix: Path) -> dict:
    with prefix.with_suffix(".json").open(encoding="utf-8") as handle:
        return json.load(handle)


def input_layout(configs: list[dict], pdb_path) -> tuple[int, bool]:
    """Shared input width of the checkpoints and whether it includes chain V.

    A token's features are its distances to every residue the dataset reads from the structure
    (``trajectory_dataset.ca_selection``): chain B alone (the basal models: 418 residues of
    beta-arrestin 1, 409 of beta-arrestin 2) or chains B and V (the V2Rpp-bound complex, 447).
    Every evaluated checkpoint must use the same input, and the width must be one of the
    structure's two residue counts. Returns the width and whether chain V is part of it.
    """
    widths = {int(config["input_dim"]) for config in configs}
    if len(widths) != 1:
        raise ValueError(f"Checkpoints mix input widths {sorted(widths)}; evaluate them separately")
    width = widths.pop()
    with_v, without_v = (len(structure_residues(pdb_path, load_v)[0]) for load_v in (True, False))
    if width == with_v:
        return width, with_v != without_v
    if width == without_v:
        return width, False
    raise ValueError(f"Unsupported input width {width}; the structure {pdb_path} gives {without_v} "
                     f"(chain B) or {with_v} (chains B and V)")


def token_count(configs: list[dict]) -> int:
    """Shared number of tail tokens of the checkpoints (``num_tokens``: 62 for beta-arrestin 1,
    60 for beta-arrestin 2), which selects the training cache shards the evaluation reads."""
    counts = {int(config["num_tokens"]) for config in configs}
    if len(counts) != 1:
        raise ValueError(f"Checkpoints mix token counts {sorted(counts)}; evaluate them separately")
    return counts.pop()


def validate_checkpoint_config(
        config: dict,
        *,
        model_index: int | None,
        train_replicas: list[int],
        validation_replicas: list[int],
) -> None:
    if model_index is not None and config.get("model_index", model_index) != model_index:
        raise ValueError(
            f"Checkpoint model_index={config.get('model_index')} does not match {model_index}"
        )
    for key, expected in (
            ("train_replicas", train_replicas),
            ("validation_replicas", validation_replicas),
    ):
        recorded = config.get(key)
        if recorded is not None and list(recorded) != expected:
            raise ValueError(f"Checkpoint {key}={recorded} does not match {expected}")
    decoder_input_mode = config.get("decoder_input_mode", "input")
    if decoder_input_mode not in {"input", "masked_input"}:
        raise ValueError(f"Unsupported decoder_input_mode={decoder_input_mode!r}")
    if not config.get("use_latent_layer"):
        raise ValueError("Latent-ablation comparison requires use_latent_layer=True")


def _format_table(results: list[CheckpointResult], split: str) -> list[str]:
    lines = [
        "| Ensemble run | Training mask | Normal full MSE | Zero full MSE | Zero / normal | "
        "Shuffled full MSE | Shuffled / normal |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = getattr(result, split)
        lines.append(
            f"| `{result.run_name}` | {result.mask_probability:.1f} | "
            f"{metrics.normal_full_mse:.8f} | {metrics.zero_latent_full_mse:.8f} | "
            f"{metrics.zero_ratio:.4f} | {metrics.shuffled_latent_full_mse:.8f} | "
            f"{metrics.shuffle_ratio:.4f} |"
        )
    return lines


def render_markdown(
        results: list[CheckpointResult],
        *,
        model_index: int,
        train_replicas: list[int],
        validation_replicas: list[int],
        batch_size: int,
        device: str,
        cache_dir: Path,
        cache_fingerprints: dict[int, str],
        additional_checkpoint_prefixes: list[Path],
        input_dim: int,
        num_tokens: int,
        load_v: bool,
        exclusion: int,
) -> str:
    train_samples = results[0].train.sample_count
    validation_samples = results[0].validation.sample_count
    validation_shuffle = sorted(
        results,
        key=lambda item: item.validation.shuffle_ratio,
        reverse=True,
    )
    validation_zero = sorted(
        results,
        key=lambda item: item.validation.zero_ratio,
        reverse=True,
    )
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        f"# Model {model_index} full-input latent-ablation diagnostic",
        "",
        f"Generated: `{generated}`",
        "",
        "> [!WARNING]",
        "> Reconstruction MSE does not evaluate a latent directly. It evaluates a decoder's "
        "reconstruction from the latent plus whatever decoder input remains available. Full "
        "versus masked MSE changes which output errors are scored; it does not remove the "
        "decoder or make the metric an intrinsic measure of latent informativeness. With "
        "evaluation mask zero, this report measures how much the full-input decoder depends "
        "on latent memory and must not be used to rank downstream latent quality.",
        "",
        "## Summary",
        "",
        "Higher zero/normal or shuffled/normal ratios mean the full-input decoder relies "
        "more on the latent for reconstruction. They do not rank intrinsic latent "
        "informativeness or downstream clustering quality. A latent can organize "
        "conformations well while the decoder relies mainly on its complete input. "
        "Zeroing also changes latent magnitude; the reported shuffle is only a one-sample "
        "cyclic shift within ordered batches, so structurally similar neighboring frames can "
        "make it underestimate sensitivity to a genuinely unrelated latent.",
        "",
        "Validation latent-ablation ranking by shuffled/normal ratio: "
        + ", ".join(
            f"`{item.run_name}` ({item.validation.shuffle_ratio:.4f})"
            for item in validation_shuffle
        )
        + ".",
        "",
        "Validation latent-ablation ranking by zero/normal ratio: "
        + ", ".join(
            f"`{item.run_name}` ({item.validation.zero_ratio:.4f})"
            for item in validation_zero
        )
        + ".",
        "",
        "## Theoretical interpretation",
        "",
        "The encoder always receives the complete frame; masking is applied only to the "
        "decoder's side input. This differs from a classical masked encoder: increasing the "
        "mask does not directly train corruption invariance in the latent. Instead, it forces "
        "the fixed 64-dimensional latent to support prediction of many individually missing "
        "contact features.",
        "",
        "Under squared-error training, the optimal missing-feature prediction is a conditional "
        "mean. With limited latent capacity, optimization therefore rewards directions that "
        "reduce contact-imputation error, especially high-variance and broadly predictable "
        "directions. It does not reward Euclidean separation of conformational modes; "
        "mode-specific details can be entangled or averaged even when they matter strongly "
        "for clustering.",
        "",
        "More fundamentally, reconstruction does not identify latent geometry. If `z` is "
        "replaced by `A z` for any invertible matrix `A`, the latent decoder can replace its "
        "first weight matrix `W` by `W A^-1` and produce exactly the same reconstruction and "
        "MSE. General invertible transforms change Euclidean distances and clustering. Thus "
        "neither full nor masked reconstruction MSE can determine which latent will cluster "
        "best.",
        "",
        "The mask-0 model's complete decoder input does not prevent latent learning. Its "
        "reconstruction loss has two differentiable routes: a detailed per-token route from "
        "the complete input, and a global route through the encoder, PMA readout, 64-dimensional "
        "latent, and decoder cross-attention memory. Reconstruction gradients update both. "
        "Because the latent-derived memory is one sample-specific global vector repeated across "
        "tokens, the architecture encourages a division in which the direct route carries local "
        "detail while the latent carries coordinated whole-frame variation. That global signal "
        "can be highly useful for conformational clustering even when reconstruction is already "
        "accurate through the direct route.",
        "",
        "Masked-only training changes that role: the latent route receives stronger, "
        "mask-dependent pressure to support individual contact imputations. This can replace a "
        "smooth global organization with a geometry optimized for conditional error reduction. "
        "Together with reconstruction's geometric non-identifiability, this explains how "
        "stronger masked-reconstruction pressure can yield worse clusters; it does not imply "
        "that mask zero must be optimal for every dataset or architecture.",
        "",
        "## Training split",
        "",
        *_format_table(results, "train"),
        "",
        "## Validation split",
        "",
        *_format_table(results, "validation"),
        "",
        "## Protocol",
        "",
        f"- Checkpoints: ensemble member `{model_index}` from every discovered ensemble, "
        f"plus `{len(additional_checkpoint_prefixes)}` explicitly requested legacy "
        "checkpoint(s).",
        f"- Training replicas: `{train_replicas}` ({train_samples:,} frames).",
        f"- Validation replicas: `{validation_replicas}` ({validation_samples:,} frames).",
        f"- Input: cached normalized residue-token contacts with shape `{num_tokens} x {input_dim}` per "
        f"frame; the first {exclusion:,} trajectory frames were excluded; chain V "
        f"{'is part of the input' if load_v else 'is absent from the structure'}.",
        f"- Cache: `{cache_dir}`. Cache hits were mandatory for all replicas.",
        f"- Evaluation: all frames, deterministic order, batch size `{batch_size}`, device "
        f"`{device}`.",
        "- Evaluation mask: `0` for every checkpoint. The complete input was supplied to the "
        "decoder; table mask values are training settings only.",
        "- Shuffling: the model's established shuffled-latent diagnostic, a one-sample cyclic "
        "shift within each ordered evaluation batch. This is not a global random permutation.",
        "- Full MSE: squared error summed over every token and feature, divided by the total "
        "number of elements.",
        "",
        "## Cache fingerprints",
        "",
        "| Replica | Fingerprint |",
        "|---:|---|",
    ]
    lines.extend(
        f"| {replica} | `{fingerprint}` |"
        for replica, fingerprint in sorted(cache_fingerprints.items())
    )
    lines.extend(["", "## Checkpoints", ""])
    lines.extend(
        f"- `{result.run_name}`: `{result.checkpoint_prefix}` "
        f"(training mask `{result.mask_probability:.1f}`, epochs `{result.epochs}`)"
        for result in results
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble-root", type=Path, required=True)
    parser.add_argument("--model-index", type=int, default=35)
    parser.add_argument(
        "--additional-checkpoint-prefix",
        type=Path,
        action="append",
        default=[],
        help="additional checkpoint prefix (without .json/.pth) to include",
    )
    parser.add_argument("--pdb-path", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--train-replicas", type=int, nargs="+", required=True)
    parser.add_argument("--validation-replicas", type=int, nargs="+", required=True)
    parser.add_argument("--exclusion", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _build_dataset(args: argparse.Namespace, replicas: list[int], num_tokens: int):
    trajectories = {}
    for path in args.data_dir.glob("*.dcd"):
        try:
            _, replica = parse_filename(str(path))
        except ValueError:
            continue
        trajectories[replica] = path
    missing = sorted(set(replicas) - set(trajectories))
    if missing:
        raise FileNotFoundError(f"Requested replicas not found in {args.data_dir}: {missing}")

    for replica in replicas:
        dcd_path = trajectories[replica]
        probe = object.__new__(ResidueTokenDataset)
        probe.dcd_path = str(dcd_path)
        probe.pdb_path = str(args.pdb_path)
        probe.device = "cpu"
        probe.exclusion = args.exclusion
        probe.subset_for_tokens = True
        # Load as training does (chain V requested, the CLI default), so that the
        # training cache shards are reused; a structure without chain V yields
        # the same arrestin-only input.
        probe.load_v = True
        probe.requested_num_residues_subset = num_tokens
        probe.num_residues_subset = num_tokens
        probe.cache_dir = str(args.cache_dir)
        protein_name, trajectory_id = parse_filename(str(dcd_path))
        cache = probe._processed_cache(protein_name, trajectory_id)
        cached = cache.load(
            configuration=probe._cache_configuration(),
            source_files=source_file_manifest((args.pdb_path, dcd_path)),
        )
        if cached is None:
            raise FileNotFoundError(
                f"A valid residue-token cache shard is required for replica {replica}"
            )

    dataset = MultiResidueTokenDataset(
        pdb_path=str(args.pdb_path),
        data_dir=str(args.data_dir),
        rep_list=replicas,
        device="cpu",
        exclusion=args.exclusion,
        num_residues_subset=num_tokens,
        subset_for_tokens=True,
        load_v=True,
        cache_dir=str(args.cache_dir),
    )
    misses = [item.trajectory.trajectory_id for item in dataset.datasets if not item.cache_hit]
    if misses:
        raise RuntimeError(f"Cache preflight passed but dataset loading missed replicas {misses}")
    return dataset


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.batch_size < 2:
        raise ValueError("batch_size must be at least 2 for shuffled-latent evaluation")
    train_replicas = list(args.train_replicas)
    validation_replicas = list(args.validation_replicas)
    discovered_prefixes = discover_checkpoint_prefixes(args.ensemble_root, args.model_index)
    additional_prefixes = list(args.additional_checkpoint_prefix)
    for prefix in additional_prefixes:
        for suffix in (".json", ".pth"):
            path = prefix.with_suffix(suffix)
            if not path.is_file():
                raise FileNotFoundError(f"Missing additional checkpoint file: {path}")
    prefixes = discovered_prefixes + additional_prefixes
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("Checkpoint prefixes must be unique")
    logging.info(
        "Evaluating %d model-%d checkpoints and %d additional checkpoints",
        len(discovered_prefixes),
        args.model_index,
        len(additional_prefixes),
    )

    configs = [load_checkpoint_config(prefix) for prefix in prefixes]
    input_dim, load_v = input_layout(configs, args.pdb_path)
    num_tokens = token_count(configs)
    logging.info("Input width %d per token, %d tokens; chain V %s", input_dim, num_tokens,
                 "included" if load_v else "absent")
    train_dataset = _build_dataset(args, train_replicas, num_tokens)
    validation_dataset = _build_dataset(args, validation_replicas, num_tokens)
    if tuple(train_dataset[0][0].shape) != (num_tokens, input_dim):
        raise ValueError(f"Loaded input shape {tuple(train_dataset[0][0].shape)} does not match "
                         f"the checkpoints' {(num_tokens, input_dim)}")
    cache_fingerprints = {
        dataset.trajectory.trajectory_id: dataset.cache_fingerprint
        for dataset in train_dataset.datasets + validation_dataset.datasets
    }
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    results = []
    for prefix in prefixes:
        config = load_checkpoint_config(prefix)
        validate_checkpoint_config(
            config,
            model_index=(args.model_index if prefix in discovered_prefixes else None),
            train_replicas=train_replicas,
            validation_replicas=validation_replicas,
        )
        logging.info("Evaluating %s", prefix)
        model = load_model_and_config(str(prefix), device=args.device)
        common = {"device": args.device}
        train_metrics = evaluate_loader(model, train_loader, **common)
        validation_metrics = evaluate_loader(model, validation_loader, **common)
        results.append(CheckpointResult(
            run_name=(
                prefix.parent.parent.name
                if prefix.parent.name == "checkpoints"
                else prefix.parent.name
            ),
            checkpoint_prefix=str(prefix),
            mask_probability=float(config.get("decoder_mask_prob", 0.0)),
            epochs=int(config["num_epochs"]),
            train=train_metrics,
            validation=validation_metrics,
        ))
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
        elif args.device == "cuda":
            torch.cuda.empty_cache()

    report = render_markdown(
        results,
        model_index=args.model_index,
        train_replicas=train_replicas,
        validation_replicas=validation_replicas,
        batch_size=args.batch_size,
        device=args.device,
        cache_dir=args.cache_dir,
        cache_fingerprints=cache_fingerprints,
        additional_checkpoint_prefixes=additional_prefixes,
        input_dim=input_dim,
        num_tokens=num_tokens,
        load_v=load_v,
        exclusion=args.exclusion,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(args.output)
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()

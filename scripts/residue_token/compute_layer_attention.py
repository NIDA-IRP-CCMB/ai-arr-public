"""Calculate pooled and per-layer ensemble attention statistics for a trained run."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ai_arr.config import dynamic_config
from ai_arr.residue_modules.layer_variability import layer_statistics, replay_layer_maps
from ai_arr.residue_modules.workflow import load_ensemble_artifact
from ai_arr.utils.utils_io import add_residue_cache_arguments, load_model_dataset, parse_common_args, set_path


def main():
    args = parse_common_args(__doc__, configure_parser=add_residue_cache_arguments)
    dynamic_config.real_target = args.target
    prefix = Path(set_path(args))
    artifact = load_ensemble_artifact(prefix.with_name(f"{prefix.name}_ensemble_mean_raw_attn_data.npz"))
    loader, models, checkpoint_names, offset = load_model_dataset(args, str(prefix))
    if artifact.residue_offset != offset:
        raise ValueError(f"First tail residue differs between the dataset ({offset}) and archive ({artifact.residue_offset})")
    named_models = ((Path(name).name, model) for name, model in zip(checkpoint_names, models, strict=True))
    layers = replay_layer_maps(named_models, loader, artifact)
    mean, sd, cv = layer_statistics(artifact.attention_stack, layers, cap=args.cap_attention)
    output = prefix.with_name(f"{prefix.name}_ensemble_layer_attention.npz")
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        np.savez_compressed(
            staged, mean_attention=mean, sd=sd, cv=cv, attention_cap=args.cap_attention,
            members=np.asarray(artifact.member_names), residues=np.arange(offset, offset + mean.shape[1]),
            layers=np.array(["all", *(str(i) for i in range(1, mean.shape[0]))]),
        )
        staged.replace(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

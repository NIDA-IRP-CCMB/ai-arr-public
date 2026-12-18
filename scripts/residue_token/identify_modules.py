"""Command-line entry point for residue-module attention analysis."""

import logging

from ai_arr.config import dynamic_config
from ai_arr.residue_modules.workflow import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    run_selected_pass,
)
from ai_arr.utils.utils_io import (
    add_residue_cache_arguments,
    parse_common_args,
    set_path,
)


def add_identify_modules_arguments(parser):
    add_residue_cache_arguments(parser)
    parser.add_argument(
        "--module_bootstrap_iterations",
        type=int,
        default=BOOTSTRAP_ITERATIONS,
        help="number of ensemble-member bootstrap replicates (default: %(default)s)",
    )
    parser.add_argument(
        "--module_bootstrap_seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help="deterministic ensemble bootstrap seed (default: %(default)s)",
    )


def main():
    args = parse_common_args(
        "identify_ctail_model",
        configure_parser=add_identify_modules_arguments,
        n_modules_default=None,
    )
    dynamic_config.real_target = args.target
    model_path_prefix = set_path(args)

    if args.reprocess:
        run_selected_pass(args, model_path_prefix, reprocess=True)
        return

    run_selected_pass(args, model_path_prefix, reprocess=False)
    logging.info(
        "Initial attention pass complete; starting automatic reprocessing pass"
    )
    run_selected_pass(args, model_path_prefix, reprocess=True)


if __name__ == "__main__":
    main()

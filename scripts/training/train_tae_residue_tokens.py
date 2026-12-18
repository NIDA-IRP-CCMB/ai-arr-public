import os
import logging
import torch
from datetime import datetime

from ai_arr.core.transformer_autoencoder_protein import TransformerAutoEncoder
from ai_arr.core.trajectory_dataset import validated_input_dim
from ai_arr.core.residue_training import build_residue_training_loaders, seed_training_process
from ai_arr.core.residue_training_ensemble import (
    build_residue_ensemble_members,
    select_residue_ensemble_members,
)
from ai_arr.utils.utils_tae import train_autoencoder
from ai_arr.utils.training_plots import plot_loss_curve
from ai_arr.utils.utils_logging import setup_logging
from ai_arr.utils.utils_io import (
    add_residue_training_arguments,
    ensure_output_dirs,
    parse_common_args,
    validate_residue_training_arguments,
)

from ai_arr.config import dynamic_config
import ai_arr.config as config
from ai_arr.config import (
    num_workers,
    model_dir,
    model_params as MODEL_DEFAULT,
    train_params as TRAIN_DEFAULT,
)

torch.set_num_threads(num_workers)


def update_default_parameters(args):
    # reusing the parse_common_args options for hierarchical models, so mostly cannot use the defaults in utils_io.py
    MODEL_DEFAULT["d_model"] = args.d_model
    MODEL_DEFAULT["latent_dim"] = MODEL_DEFAULT["d_model"] // 2
    MODEL_DEFAULT["nhead"] = MODEL_DEFAULT["d_model"] // 32
    MODEL_DEFAULT["dim_feedforward"] = 2 * MODEL_DEFAULT["d_model"]

    MODEL_DEFAULT["num_layers"] = args.num_layers_s
    MODEL_DEFAULT["dropout"] = args.dropout
    MODEL_DEFAULT["readout"] = args.readout
    MODEL_DEFAULT["r"] = args.r
    MODEL_DEFAULT["num_tokens"] = args.num_residues

    TRAIN_DEFAULT["train_shuffle"] = args.train_shuffle
    TRAIN_DEFAULT["batch_size"] = args.batch_size
    TRAIN_DEFAULT["learning_rate"] = args.lr
    TRAIN_DEFAULT["num_models"] = args.num_models
    TRAIN_DEFAULT["max_epochs"] = args.max_epochs

    logging.info(f"default model parameters: {MODEL_DEFAULT}")
    logging.info(f"default training parameters: {TRAIN_DEFAULT}")


def main():
    args = parse_common_args(
        description="Train TAE model on protein trajectories",
        configure_parser=add_residue_training_arguments,
    )
    validate_residue_training_arguments(args)

    ensure_output_dirs(model_dir)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    log_suffix = "" if args.model_index is None else f"_{args.model_index}"
    log_path = os.path.join(model_dir, f"protein_train_{run_id}{log_suffix}.log")
    setup_logging(log_path)

    dynamic_config.real_target = args.target
    config.num_residues = args.num_residues
    config.exclusion = args.exclusion
    load_v = args.load_v
    # the input width from the target's structure (418 for beta-arrestin 1, 447 with V2Rpp, 409 for
    # beta-arrestin 2), after checking that the tokens start at the target's first tail residue
    MODEL_DEFAULT["input_dim"] = validated_input_dim(
        dynamic_config.real_target, dynamic_config.pdb_path, load_v, config.num_residues)

    assert MODEL_DEFAULT["input_dim"] >= config.num_residues, "input_dim must be >= num_residues"

    if config.num_residues < MODEL_DEFAULT["input_dim"]:
        subset_for_tokens = True
    else:
        subset_for_tokens = False

    if subset_for_tokens:
        logging.info(f"only normalizing the data for the subset of residues being tokens")

    update_default_parameters(args)

    if args.trajs is not None:
        train(args, load_v, run_id, subset_for_tokens,
              model_num=0,
              model_seed=args.model_seed_base,
              train_reps=None,
              val_reps=None,
              ensemble_size=None,
              )
    else:
        num_models = TRAIN_DEFAULT["num_models"]
        members = build_residue_ensemble_members(
            num_models,
            split_seed=config.split_seed,
            model_seed_base=args.model_seed_base,
        )
        selected_members = select_residue_ensemble_members(members, args.model_index)
        logging.info(f"Deterministic split seed: {config.split_seed}")
        logging.info(f"Model seed base: {args.model_seed_base}")
        logging.info(f"Ensemble members selected: {[member.index for member in selected_members]}")

        for member in selected_members:
            train_reps = list(member.train_replicas)
            val_reps = list(member.validation_replicas)
            logging.info(
                f"Model {member.index}: seed={member.model_seed}, "
                f"train_reps={train_reps}, val_reps={val_reps}"
            )
            train(args, load_v, run_id, subset_for_tokens,
                  model_num=member.index,
                  model_seed=member.model_seed,
                  train_reps=train_reps,
                  val_reps=val_reps,
                  ensemble_size=num_models,
                  )


def train(args, load_v, run_id: str, subset_for_tokens: bool,
          model_num,
          model_seed,
          train_reps,
          val_reps,
          ensemble_size,
          ):
    seed_training_process(model_seed)
    logging.info(f"Loading datasets for model {model_num}...")
    train_loader, val_loader = load_datasets(args, load_v, subset_for_tokens,
                                             model_num=model_num,
                                             data_seed=model_seed,
                                             train_reps=train_reps,
                                             val_reps=val_reps,
                                             )

    # Dataset cache state must not influence weight initialization or training RNG.
    seed_training_process(model_seed)
    logging.info(f"Initializing TAE model {model_num}...")
    model = TransformerAutoEncoder(**MODEL_DEFAULT,
                                   use_latent_layer=True,
                                   decoder_input_mode=args.decoder_input_mode,
                                   decoder_mask_prob=args.decoder_mask_prob,
                                   decoder_mask_granularity=args.decoder_mask_granularity,
                                   )

    logging.info(
        f"Starting training TAE model {model_num}...")
    model_prefix = os.path.join(model_dir, f"protein_tae_{run_id}_{model_num}")
    train_losses, val_losses = train_autoencoder(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=TRAIN_DEFAULT["max_epochs"], lr=TRAIN_DEFAULT["learning_rate"],
        model_prefix=model_prefix,
        reconstruction_loss=args.reconstruction_loss,
        masked_loss_factor=args.masked_loss_factor,
        diagnostic_start_epoch=args.diagnostic_start_epoch,
        diagnostic_interval=args.diagnostic_interval,
        diagnostic_batches=args.diagnostic_batches,
        diagnostic_mask_seed=args.diagnostic_mask_seed,
        checkpoint_metadata={
            "seed": model_seed,
            "model_seed_base": args.model_seed_base,
            "model_index": model_num,
            "ensemble_size": ensemble_size,
            "ensemble_run_id": run_id,
            "split_seed": config.split_seed if train_reps is not None else None,
            "train_replicas": train_reps,
            "validation_replicas": val_reps,
        },
    )

    plot_path = os.path.join(model_dir, f"protein_loss_curve_{run_id}_{model_num}.png")
    plot_loss_curve(train_losses, save_path=plot_path)

    logging.info(f"Final training loss: {train_losses[-1]:.6f}")
    logging.info(f"Training model {model_num} completed.")


def load_datasets(args, load_v,
                  subset_for_tokens: bool,
                  model_num: int = 0,
                  data_seed: int | None = None,
                  train_reps=None,
                  val_reps=None,
                  ):
    if args.use_sorted:
        traj_dir = dynamic_config.traj_dir
    else:
        traj_dir = dynamic_config.unsorted_traj_dir
    pdb_path = dynamic_config.pdb_path
    logging.info(f"Loading protein dataset from: {traj_dir}")
    logging.info(f"Excluding first {config.exclusion} frames")

    settings = dict(
        pdb_path=pdb_path,
        data_dir=traj_dir,
        exclusion=config.exclusion,
        num_residues_subset=config.num_residues,
        subset_for_tokens=subset_for_tokens,
        load_v=load_v,
        cache_dir=None if args.no_residue_cache else args.residue_cache_dir,
        rebuild_cache=args.rebuild_residue_cache,
    )
    # Preserve the original range/list interface and replica order.
    if getattr(args, "trajs", None) is not None and getattr(args, "vtrajs", None) is not None:
        rep_start, rep_end = args.trajs
        val_rep_start, val_rep_end = args.vtrajs
        train_settings = {**settings, "rep_start": rep_start, "rep_end": rep_end}
        val_settings = {**settings, "rep_start": val_rep_start, "rep_end": val_rep_end}
        logging.info(f"Training replicas: [{rep_start}, {rep_end}]")
        logging.info(f"Validation replicas: [{val_rep_start}, {val_rep_end}]")

    else:
        if train_reps is None or val_reps is None:
            raise ValueError("Both train_reps and val_reps must be provided")
        train_settings = {**settings, "rep_list": train_reps}
        val_settings = {**settings, "rep_list": val_reps}

    # Shuffle=True can perform worse for sorted REMD; retain the recorded
    # training choice rather than substituting an inference-loader default.
    return build_residue_training_loaders(
        train_settings, val_settings,
        batch_size=TRAIN_DEFAULT["batch_size"],
        shuffle=TRAIN_DEFAULT["train_shuffle"],
        num_workers=num_workers,
        data_seed=data_seed,
    )


if __name__ == "__main__":
    main()

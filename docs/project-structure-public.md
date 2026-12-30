# ai-arr-public repository layout

```text
ai-arr-public/
├── README.md
├── LICENSE
├── pyproject.toml
├── aiarrenv.yml
├── aiarrenv-linux-64.yml
├── docs/
├── scripts/
├── src/ai_arr/
├── data/
├── analysis/
└── tests/
```

At the root, `README.md` explains installation and the analysis workflow, `pyproject.toml` defines the Python package, and the two Conda files specify the macOS and Linux environments. `LICENSE` contains the GNU GPLv3 terms.

`data/` holds the protein-only topologies. `analysis/` holds the clustering
search grids. `tests/` contains unit and integration checks, including the
three-frame trajectory fixture.

## Workflow guides

Start with [data processing](data-processing.md) and [model training](model-training.md). After training, [attention analysis](attention-analysis.md) and [frame clustering](frame-clustering.md) can run independently.
The [numerical analysis guide](numerical-analysis.md) maps the downstream
trajectory, cluster structure, and baseline commands to their inputs.

```text
docs/
├── attention-analysis.md
├── data-processing.md
├── frame-clustering.md
├── model-training.md
├── numerical-analysis.md
└── project-structure-public.md
```

## Commands

`training/` contains the ensemble trainer and its Slurm launcher. In `residue_token/`, `identify_modules.py` computes attention-based residue modules, `generate_frame_embedding.py` encodes frames, and `cluster_frame_embedding.py` fits UMAP and HDBSCAN and writes frame assignments.

```text
scripts/
├── analysis/                 # Structural readouts and clustering baselines
├── conventional/             # Trajectory dihedrals, RMSF, contacts and seeded clustering
├── lib/
│   └── biowulf_env.sh
├── model_artifacts/
│   ├── organize_model_runs.py
│   └── resolve_run_path.py
├── residue_token/
│   ├── analyze_frame_clusters.py
│   ├── cluster_frame_embedding.py
│   ├── compute_cluster_tail_rmsd_all_pairs.py
│   ├── compute_layer_attention.py
│   ├── compute_polar_core_distances.py
│   ├── evaluate_latent_ablation.py
│   ├── frame_embedding_clustering_biowulf.sh
│   ├── generate_frame_embedding.py
│   ├── identify_modules.py
│   ├── identify_modules_biowulf.sh
│   ├── reprocess_module_bootstrap.py
│   ├── scan_hdbscan_resolution.py
│   └── write_tail_segments.py
└── training/
    ├── residue_v2rpp_sorted_lr5_512_mask_array.sh
    ├── train_tae_residue_tokens.py
    └── verify_training.sh
```

## Python package

The commands call `ai_arr`. The `core/` modules load trajectories, construct residue features and train the model. `residue_modules/` computes attention statistics and tail segments. `clustering/` handles embedding preprocessing, parameter selection and assignment export. `conf_analysis/` contains numerical conformational readouts, and `ctail_clustering/` implements the tail clustering baselines.

```text
src/
└── ai_arr/
    ├── __init__.py
    ├── config.py
    ├── hier_config.py
    ├── model_paths.py
    ├── clustering/
    │   ├── __init__.py
    │   ├── artifacts.py
    │   ├── boundary_expansion.py
    │   ├── diagnostic_archive.py
    │   ├── distributed.py
    │   ├── metrics.py
    │   ├── preprocessing.py
    │   ├── run_results.py
    │   ├── search.py
    │   ├── stability.py
    │   ├── statistics.py
    │   └── timing.py
    ├── core/
    │   ├── __init__.py
    │   ├── model_artifacts.py
    │   ├── residue_token_cache.py
    │   ├── residue_training.py
    │   ├── residue_training_ensemble.py
    │   ├── trajectory_dataset.py
    │   └── transformer_autoencoder_protein.py
    ├── residue_modules/
    │   ├── __init__.py
    │   ├── analysis.py
    │   ├── bootstrap_summary.py
    │   ├── ensemble_modules.py
    │   ├── layer_variability.py
    │   ├── plotting.py
    │   ├── segments.py
    │   └── workflow.py
    └── utils/
        ├── __init__.py
        ├── training_plots.py
        ├── utils_io.py
        ├── utils_logging.py
        └── utils_tae.py
```

## Topologies

The two PDBs define atom order for the basal and phosphopeptide-bound ensembles. See the [data processing guide](data-processing.md#set-up-the-trajectories) for the sorted trajectories and optional exchange histories.

```text
data/
├── basal_arr2_proteinonly.pdb
└── v2rpp_arr2dp_proteinonly.pdb
```

## Clustering parameter grids

These two JSON files supply the initial search grids for the cluster-size and cluster-count selection rules. Running the workflow creates additional files under `analysis/`, including embeddings and assignment CSVs.

```text
analysis/
├── template_umap_hdbscan_full_params.json
└── template_umap_hdbscan_full_params_cluster_cap.json
```

## Tests and sample trajectory

`fixtures/` holds the three-frame DCD used by the installation check. The [input checks](data-processing.md#check-the-input-files) cover the full trajectories alone or together with their exchange histories.

```text
tests/
├── __init__.py
├── sorted_replicas.py
├── torch_devices.py
├── fixtures/
│   └── v2rpp_arr2dp_hmr_rep43_3frames.dcd
├── integration/
│   ├── test_sorted_replica_histories.py
│   └── test_sorted_replica_trajectories.py
└── unit/
    ├── test_biowulf_clustering_wrapper.py
    ├── test_biowulf_training_wrapper.py
    ├── test_clustering_artifact_mapping.py
    ├── test_clustering_boundary_expansion.py
    ├── test_clustering_diagnostic_archive.py
    ├── test_clustering_distributed.py
    ├── test_clustering_metrics.py
    ├── test_clustering_processes.py
    ├── test_clustering_selection_policy.py
    ├── test_clustering_stability.py
    ├── test_clustering_timing.py
    ├── test_core_datasets.py
    ├── test_ensemble_modules.py
    ├── test_frame_embeddings_io.py
    ├── test_generate_frame_embedding.py
    ├── test_identify_modules.py
    ├── test_latent_ablation_evaluation.py
    ├── test_masked_reconstruction.py
    ├── test_model_artifacts.py
    ├── test_model_paths.py
    ├── test_model_serialization.py
    ├── test_protocol_layer_attention.py
    ├── test_residue_module_analysis.py
    ├── test_residue_module_bootstrap_summary.py
    ├── test_residue_module_plotting.py
    ├── test_residue_module_tree_consensus.py
    ├── test_residue_module_workflow.py
    ├── test_residue_token_cache.py
    ├── test_residue_training_ensemble.py
    ├── test_tail_segments.py
    ├── test_training.py
    ├── test_training_plots.py
    ├── test_trajectory_dataset_contract.py
    ├── test_trajectory_fixture.py
    ├── test_transformer_autoencoder.py
    ├── test_utils_io.py
    └── test_utils_tae_losses.py
```

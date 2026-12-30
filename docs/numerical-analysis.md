# Numerical analyses

Run these commands from the repository root in the `aiarrenv` environment.
Each command accepts `--help`. CSV, TSV, NPZ and DCD outputs can serve as inputs
to later calculations.

## Cluster resolution and tail structure

Generate the [frame assignments](frame-clustering.md) and the
[attention-derived segment ranges](attention-analysis.md) for the same run.
The run directory is the folder named after the model prefix.

- [`scan_hdbscan_resolution.py`](../scripts/residue_token/scan_hdbscan_resolution.py)
  scores combinations of HDBSCAN parameters on a fixed UMAP embedding. Use
  `--seed 42` and set `--min-cluster-sizes`, `--min-samples`, and
  `--hdbscan-metrics euclidean` to select the grid.
- [`analyze_frame_clusters.py`](../scripts/residue_token/analyze_frame_clusters.py)
  takes `--target` and `--model_prefix`, writes cluster statistics, and exports
  each HDBSCAN cluster's frames by replica under `dcd/hdbscan/` in the run folder.
- [`compute_cluster_tail_rmsd_all_pairs.py`](../scripts/residue_token/compute_cluster_tail_rmsd_all_pairs.py)
  takes a run directory and `--target`. It calculates per-segment RMSDs over all
  pairs of frames in each cluster, including pairs from different replicas.
- Rank clusters by contrast between ordered segment pairs with
  `rank_decoupled_clusters.py` for the
  [basal](../scripts/analysis/basal_arr2_hmr/rank_decoupled_clusters.py) or
  [active](../scripts/analysis/v2rpp_arr2_hmr/rank_decoupled_clusters.py) state.
  Pass the run directory and `--output` to write the full-precision rankings.
- [`kmeans_hdbscan_agreement.py`](../scripts/analysis/v2rpp_arr2_hmr/kmeans_hdbscan_agreement.py)
  takes the assignment CSV for either state. It reports adjusted Rand indices
  and best-match Jaccard statistics.

## Trajectory and structural analyses

- The conventional TREMD commands calculate
  [tail backbone dihedrals and conformation shares](../scripts/conventional/compute_tail_dihedrals.py),
  [basal tail RMSF](../scripts/conventional/compute_tail_rmsf.py),
  [active tail–body contacts](../scripts/conventional/compute_tail_contact_map.py),
  and [seeded clusters](../scripts/conventional/build_seeded_clusters.py).
  For the seeded clusters, use `replicas` to create per-replica assignments and
  `distributions` to aggregate them. The all-temperature distributions use all
  200 active sorted trajectories.
- For the basal polar core, run
  [`compute_polar_core_distances.py`](../scripts/residue_token/compute_polar_core_distances.py)
  on the run folder with the basal topology and sorted trajectory directory.
  [`polar_core_clusters.py`](../scripts/analysis/basal_arr2_hmr/polar_core_clusters.py)
  combines those distances with the all-pairs middle-segment RMSDs.
  [`summarize_polar_core_states.py`](../scripts/analysis/basal_arr2_hmr/summarize_polar_core_states.py)
  counts the resulting salt-bridge states.
- For active middle-segment engagement, run
  [`compute_crevice_engagement.py`](../scripts/analysis/v2rpp_arr2_hmr/compute_crevice_engagement.py)
  on the active assignments and sorted trajectories. Pass its output as
  `--distances` to [`crevice_contacts.py`](../scripts/analysis/v2rpp_arr2_hmr/crevice_contacts.py),
  along with the run folder containing the cluster statistics, all-pairs
  RMSDs, and cluster DCDs.
  [`check_new_walker_crevice_contacts.py`](../scripts/analysis/v2rpp_arr2_hmr/check_new_walker_crevice_contacts.py)
  uses the selected cluster ranks and assignment walker IDs to locate contact
  events in uninterrupted trajectories. The reported analysis requires the
  eight selected unsorted active-state DCDs and their unsorted exchange histories.

## Clustering baselines

Use the same sorted frames and exclusion windows as for the TAE assignments.
Set `STATE` to `basal` or `active` and use the corresponding TAE run directory
for `RUN`. To compare RMSD K-medoids and Cartesian PCA K-means over cluster
counts and time windows, run `python -m ai_arr.ctail_clustering.raw_workflow
STATE --tae-run RUN --output OUTPUT --scratch SCRATCH`. Use `--check` to
validate input metadata before reading coordinates. Each run uses fresh
output and scratch directories.

For Cartesian PCA fits, run `python -m ai_arr.ctail_clustering.pca_inputs
STATE WORK`, followed by `python -m ai_arr.ctail_clustering.matched_fits
STATE PC WORK FITS --tae-run RUN`. Summarize each fit with `python -m
ai_arr.ctail_clustering.matched_readouts STATE PC WORK FITS/selected_pN.npz
OUTPUT`, where `N` is the chosen PC count. For active 30-PC structural
readouts, add `--structure`.

Run `python -m ai_arr.ctail_clustering.distance_sweep STATE --output OUTPUT
--tae-run RUN --model-config MODEL_JSON` for the distance PCA comparison.
This analysis uses CUDA and the per-replica distance-feature cache. Pass the
selected checkpoint's JSON configuration as `MODEL_JSON`.

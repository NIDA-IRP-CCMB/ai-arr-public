# Frame clustering

For each simulation, encode the selected frames with one trained ensemble member.
UMAP and HDBSCAN operate on these frame embeddings. Attention-based segmentation
uses the ensemble checkpoints separately and can run independently.

## Generate the embeddings

Run from the repository root with `aiarrenv` active. Use the run prefix
created during [model training](model-training.md) and the matching sorted
trajectories and topology.

| Setting | Basal | Active |
| --- | --- | --- |
| Target | `basal_arr2_hmr` | `v2rpp_arr2dp_hmr` |
| Original run prefix | `protein_tae_20261003_002256` | `protein_tae_20260921_150336` |
| Initial frames excluded per replica | 400 | 1,000 |
| Frames in replicas 37–46 after exclusion | 36,210 | 65,860 |

The following commands use the active-state reference run. For the basal
state, set the three variables from the basal column. For a newly trained
ensemble, use its own prefix. Member 35 used replicas 37–46 for training and
35–36 for validation in both original ensembles. The reference embeddings
were generated on a CPU.

```bash
target=v2rpp_arr2dp_hmr
prefix=protein_tae_20260921_150336
exclusion=1000

python scripts/residue_token/generate_frame_embedding.py \
  --target "$target" --model_prefix "$prefix" --embedding_model_index 35 \
  --trajs 37 46 --exclusion "$exclusion"
```

The run directory contains `<prefix>_frame_embeddings.csv.gz`. Each row
retains the sorted replica and original frame index. The command reuses a
nonempty embedding file if one exists. When changing the selected member,
replicas or exclusion for the same run, use `--overwrite_frame_embeddings`
to regenerate that file and run a fresh clustering scan.

## Fit UMAP and HDBSCAN

If you have only the sorted trajectories, run the following command.
To include walker IDs in the assignments, set up the
[exchange histories](data-processing.md#optional-walker-ids) and omit
`--no-exchange-history`. The default export requires a history for every
replica in the embeddings and a row for every selected frame.

```bash
python scripts/residue_token/cluster_frame_embedding.py \
  --target "$target" --model_prefix "$prefix" \
  --clustering-policy floors --clustering_workers 4 --no-exchange-history
```

This command starts a scan for a new run. It normalizes each embedding to
unit length, searches the UMAP and HDBSCAN settings, and selects by DBCV
among configurations that pass the quality criteria. The `floors` policy
sets lower bounds of 30 for HDBSCAN `min_cluster_size` and 25 for
`min_samples`. The initial grid comes from
[`analysis/template_umap_hdbscan_full_params.json`](../analysis/template_umap_hdbscan_full_params.json).
The run keeps its own copy, accumulated scores and selected parameters.
Use a worker count within your CPU allocation. For an existing run,
`--re_scan` requests a fresh scan.

On NIH Biowulf the following command submits **both stages** as a dependency
chain. Run it from the checkout on an interactive node. Omit
`CLUSTER_NO_EXCHANGE_HISTORY=1` to include walker IDs. Set `AIARR_CONDA_SH`
to your Conda initialization script if your installation uses a different path.

```bash
CLUSTER_NO_EXCHANGE_HISTORY=1 bash scripts/residue_token/frame_embedding_clustering_biowulf.sh \
  "$prefix" "$target" 35 37 46 "$exclusion"
```

## Read the assignments

The primary output is `<prefix>_umap_cluster_assignments.csv` in the run
directory. Use `traj` and `frame` together to identify a frame. The file
includes UMAP coordinates, HDBSCAN labels and size ranks, and the companion
K-means partition. HDBSCAN labels noise as `-1`.

With exchange histories, `unsorted_traj` identifies each frame's walker.
With `--no-exchange-history`, this column is empty and the clustering is
unchanged. Use the same setting when resuming a run or analyzing repeated
seeds.

The manuscript used the seed-42 assignment file. Both states selected
Euclidean metrics and UMAP minimum distance 0. The basal run selected four
UMAP dimensions and 20 neighbors, yielding 481 HDBSCAN clusters. The active
run selected five dimensions and 15 neighbors, yielding 835 clusters. Both
selected `min_cluster_size=30` and `min_samples=25`. A repeated-seed
analysis can be run with `CLUSTER_STABILITY=1` on the Biowulf command above
after the broad scan finishes. It writes a separate set of assignments.

## Export cluster coordinates and measure tail RMSDs

Use the frame assignments and the corresponding sorted trajectories. Generate
the segment ranges for the same run as described in
[Attention analysis](attention-analysis.md).

```bash
python scripts/residue_token/analyze_frame_clusters.py \
  --target "$target" --model_prefix "$prefix"
run=$(python scripts/model_artifacts/resolve_run_path.py \
  --target "$target" --model-prefix "$prefix" --existing-only)
python scripts/residue_token/compute_cluster_tail_rmsd_all_pairs.py \
  "$run" --target "$target" --workers 4
```

The first command writes cluster statistics and exports one DCD per HDBSCAN
cluster and replica. The RMSD command checks the DCD frame totals against
the statistics CSV, then writes an all-pairs RMSD CSV per segment under
`rmsd/`. Its frame pairs include frames from different replicas in the same
cluster.

# Attention analysis

This analysis uses a trained residue-token ensemble and the trajectories selected
for inference. It produces per-member attention matrices, consensus modules
and their boundary support. The selected asymmetric partition also supplies
the boundaries used to define tail segments.

## Inputs

Run the commands from the repository root in the activated project
environment. The basal and active ensembles each have 66 checkpoint pairs
(`.pth` weights and matching `.json` configurations). Use all members and
sorted replicas 37 through 46 of the corresponding target.

| State | Target | Model prefix | Initial frames excluded per replica |
| --- | --- | --- | ---: |
| Basal | `basal_arr2_hmr` | `protein_tae_20261003_002256` | 400 |
| Active | `v2rpp_arr2dp_hmr` | `protein_tae_20260921_150336` | 1000 |

The loader reads the target's protein topology and the wrapped DCDs in
`sorted_wrapped`, or reuses matching processed residue-token features. See the
[trajectory setup instructions](data-processing.md#set-up-the-trajectories) for
the directory layout. Keep the topology,
residue order, and feature normalization used for training. The active model
includes phosphopeptide features. The ensemble archive stores the maps for
the 62 arrestin tail residues (357 through 418) in both states.

For a new training run, substitute its model prefix in the commands and paths
below. On the first run, the analysis imports the checkpoint pairs and their
training logs from `models/`. An already organized run must have its
`checkpoints/` directory and matching `training_artifacts.zip`.

## Obtain attention and consensus modules

```bash
python scripts/residue_token/identify_modules.py \
  --target basal_arr2_hmr --model_prefix protein_tae_20261003_002256 \
  --trajs 37 46 --exclusion 400

python scripts/residue_token/identify_modules.py \
  --target v2rpp_arr2dp_hmr --model_prefix protein_tae_20260921_150336 \
  --trajs 37 46 --exclusion 1000
```

For each model, the analysis averages encoder self-attention over frames,
heads and layers. Each model contributes equally. The run's
`<prefix>_ensemble_mean_raw_attn_data.npz` stores the individual matrices
(`attn_stack`), their mean (`avg_attn`), member names and the first residue
number.

The second pass caps each member's attention at 0.06. For each of 1,000
bootstrap samples of ensemble members (seed 42), it divides mean attention
by the expectation at each sequence separation and clusters the residue
profiles. It computes a consensus separately for 5 through 12 modules in
each of two modes. The asymmetric mode retains outgoing and incoming
attention as separate features. The symmetrized mode uses their average.
The selected count maximizes mean adjusted Rand agreement with the bootstrap
partitions. Mean silhouette and then the smaller count break exact ties.

The run's `<prefix>_ensemble_module_bootstrap.json` holds the selected count,
all candidate partitions and the bootstrap support for each boundary in each
mode. The workflow also writes diagnostic heatmaps. With a saved attention
stack, adding `--reprocess` to either command reruns only the consensus
analysis.

## Derive the named segments

These examples use the bootstrap JSON from the preceding commands. Each uses
the selected asymmetric partition and the state's specified hinge. Basal
analysis drops the boundary after residue 379. Following the hinge, modules
shorter than nine residues merge with the shorter neighboring segment.

```bash
python scripts/residue_token/write_tail_segments.py \
  --run-dir analysis/temp_models/basal_arr2_hmr/protein_tae_20261003_002256 \
  --state basal --summary ensemble_module_bootstrap.json \
  --names proximal middle distalI distalII

python scripts/residue_token/write_tail_segments.py \
  --run-dir analysis/temp_models/v2rpp_arr2_hmr/protein_tae_20260921_150336 \
  --state active --summary ensemble_module_bootstrap.json \
  --names proximalI proximalII middle distalI distalII
```

`<prefix>_cres_ranges.json` gives inclusive residue ranges. For a different
ensemble size, give `--members` the expected number of checkpoints. If starting with
the archived manuscript run, use `--summary ensemble_module_bootstrap_observed_expected.json`
for the observed/expected analysis. To regenerate that summary from its raw
attention stack, run the following command with the desired run directory.

```bash
python scripts/residue_token/reprocess_module_bootstrap.py \
  --run-dir analysis/temp_models/v2rpp_arr2_hmr/protein_tae_20260921_150336 \
  --local-correction observed_expected --exponent 1
```

## Examine variability across encoder layers

After the first pass, run layer analysis with the same checkpoints, replica
range, exclusion and inference backend. The published pooled maps were
obtained on CUDA. Each checkpoint's pooled map must reproduce its saved map
before its layer results can be combined.

```bash
python scripts/residue_token/compute_layer_attention.py \
  --target v2rpp_arr2dp_hmr --model_prefix protein_tae_20260921_150336 \
  --trajs 37 46 --exclusion 1000
```

`<prefix>_ensemble_layer_attention.npz` contains `mean_attention`, sample
standard deviation (`sd`) and coefficient of variation (`cv`) across members.
Each array is indexed by layer, query residue and key residue. The first
layer label, `all`, identifies the pooled map. The remaining labels identify
encoder layers in order. The archive records member names, residue numbers
and the per-member attention cap. A zero mean leaves CV undefined.

## Compare partitions across ensembles

To compare runs trained on the same residue sequence, read their asymmetric
consensus labels and calculate their pairwise adjusted Rand indices. This
example uses two active-state ensembles trained for 200 epochs at mask
probabilities 0.1 and 0.2. The labels may use different numerical IDs in
each run.

Replace the model prefixes with those of your runs. For each run,
`protocol_document` looks first for the reprocessed observed/expected
summary, then for the standard summary written by `identify_modules.py`.
It checks that the summary uses observed/expected normalization and
candidate counts from 5 through 12 before comparing the partitions.

```python
from pathlib import Path
from ai_arr.clustering.run_results import Run
from ai_arr.core.model_artifacts import run_id_from_model_prefix
from ai_arr.residue_modules.ensemble_modules import (
    partition_agreement, protocol_document, selected_partition,
)

collection = Path("analysis/temp_models/v2rpp_arr2_hmr")
labels = {}
for mask, prefix in ((0.1, "protein_tae_20260921_150336"), (0.2, "protein_tae_20260921_150339")):
    run = Run(epochs=200, mask=mask, label=str(mask),
              run_id=run_id_from_model_prefix(prefix), collection=collection)
    result = protocol_document(run, "observed/expected, 5-12", members=66)
    labels[mask] = selected_partition(result)["labels"]
print(partition_agreement(labels))
```

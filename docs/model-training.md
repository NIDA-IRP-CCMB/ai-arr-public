# Model training

Train a separate ensemble for each simulation condition. Each model takes one frame
as input. The rows are tail residues and the columns are their normalized Cα
distances to residues in the structure. In the active state the columns also
include the V2R phosphopeptide.

## Inputs and settings

Run from the repository root in the project's Conda environment. The manuscript
training used CUDA. Follow the [trajectory setup instructions](data-processing.md#set-up-the-trajectories)
and supply the sorted, wrapped DCDs for replicas 35 through 46, inclusive,
for each state you plan to train.
The matching protein-only PDBs are in `data/`. The loader caches each
replica's normalized distance features under `$AI_ARR_WORKING_FOLDER/cache/`.

| System | Target | Frames omitted per replica | Tail tokens × features | PMA seeds | Batch | Learning rate | Decoder mask probability | Original run ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Basal β-arrestin 1 | `basal_arr2_hmr` | 400 | 62 × 418 | 3 | 256 | 0.0004 | 0.1 | `20261003_002256` |
| Active β-arrestin 1 | `v2rpp_arr2dp_hmr` | 1,000 | 62 × 447 | 5 | 512 | 0.0005 | 0.1 | `20260921_150336` |

PMA is pooling by multihead attention. Its seeds are learned pooling vectors.
Each model has four encoder layers, four attention heads, an embedding width
of 128 and a 64-dimensional latent vector. The encoder sees the complete
input. The decoder masks individual features, and the reconstruction loss is
evaluated on the masked values. Each ensemble has 66 members, one per
possible pair of validation replicas. Each member trains on the other ten.
The split seed is 42 and the training seed is 42 plus the member index.

## Train an ensemble

In Bash, set the shared options and run the command for the system of
interest. Each command trains all 66 members serially and assigns a new run
ID. On a headless compute node, `MPLBACKEND=Agg` saves the training loss
curves without opening a display.

```bash
conda activate aiarrenv
export MPLBACKEND=Agg
common=(--use_sorted --d_model 128 --num_layers_s 4 --readout pma
        --num_models 66 --train_shuffle --max_epochs 200
        --decoder_input_mode masked_input --decoder_mask_granularity feature
        --reconstruction_loss masked_only)

python scripts/training/train_tae_residue_tokens.py "${common[@]}" \
  --target basal_arr2_hmr --exclusion 400 --num_residues 62 --r 3 \
  --batch_size 256 --lr 0.0004 --decoder_mask_prob 0.1

python scripts/training/train_tae_residue_tokens.py "${common[@]}" \
  --target v2rpp_arr2dp_hmr --exclusion 1000 --num_residues 62 --r 5 \
  --batch_size 512 --lr 0.0005 --decoder_mask_prob 0.1
```

To run members independently on multiple GPUs, give the processes for one
ensemble a common, new `--run_id` and pass each a distinct `--model_index`
from 0 through 65. Keep `--num_models 66` so the saved metadata identifies
the full ensemble. For the Biowulf Slurm array, the corresponding commands
from an allocated compute node are

```bash
RESIDUE_STATE=basal ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 0 65 66 0.1 200
RESIDUE_STATE=active ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 0 65 66 0.1 200
```

For the training comparisons, the fourth array argument sets the mask
probability and the fifth sets the maximum epoch count. A zero mask selects
the unmasked decoder and full reconstruction loss. On the basal data,
`RESIDUE_STATE=basal_batch512` changes only the batch size to 512.
`RESIDUE_STATE=basal_active_model` uses the active model's PMA seeds, batch
size and learning rate with the basal frame exclusion.

## Checkpoints for analysis

In `models/`, each member has a `protein_tae_<run_id>_<index>.pth`
checkpoint and a matching `.json` with the model settings, split and seed.
The training log records the epoch with the lowest validation loss. The
trained ensemble's attention analysis uses all 66 checkpoint pairs. The
manuscript's frame embedding analysis uses member 35, which trained on
replicas 37 through 46 and validated on replicas 35 and 36 with seed 77.
Its lowest validation loss occurred at epoch 199 in the basal run and epoch
200 in the active run.
Use the same target, sorted trajectories and frame exclusion for analysis.

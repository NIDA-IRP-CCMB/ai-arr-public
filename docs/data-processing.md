# Data processing

Training and validation use temperature-sorted replicas 35–46 of each
β-arrestin 1 ensemble. The attention and frame-clustering analyses use
replicas 37–46. Replica 47 was used for the basal tail RMSF analysis
(Fig. S2) and the active-state tail–body contact analysis (Fig. S4).
Each sorted trajectory follows one temperature index. The replica number
and original frame index together identify each frame.

| Target | Condition | Saved frames per replica | Initial frames excluded for training | Tail tokens × distance features per retained frame |
| --- | --- | ---: | ---: | ---: |
| `basal_arr2_hmr` | Basal β-arrestin 1 | 4,021 | 400 | 62 × 418 |
| `v2rpp_arr2dp_hmr` | V2R phosphopeptide-bound β-arrestin 1 | 7,586 | 1,000 | 62 × 447 |

## Set up the trajectories

Activate the `aiarrenv` environment, install the package and run the commands
below from the repository root. This first check reads the three-frame DCD and
matching topology included in the checkout.

```bash
python -m unittest tests.unit.test_trajectory_fixture
```

The authors supply the full-length, sorted and wrapped DCDs for replicas
35–47 of each state upon request. With the topologies in the checkout,
these files are sufficient for training, attention analysis and frame
clustering. Request the matching exchange histories if you also want to
identify the walker that supplied each frame.

Choose a working folder with room for the feature cache. Before starting
Python, set `AI_ARR_WORKING_FOLDER` to its absolute path in the shell or job
that runs the analysis. The working folder is
the **parent of `raw-data/`**. Replace the example path below with yours.

```bash
export AI_ARR_WORKING_FOLDER="/absolute/path/to/your/ai-arr-data"
unset RAW_DATA_DIR
```

Leave `RAW_DATA_DIR` unset so macOS and Linux use the same layout.
The path definitions are in [config.py](../src/ai_arr/config.py).

If the two target folders already sit together on another drive, you can
leave the files there. In a working folder that does not yet contain
`raw-data/`, create a link to their **parent** directory. Replace the path
in the `ln` command with the location on your drive.

```bash
mkdir -p "$AI_ARR_WORKING_FOLDER"
ln -s "/absolute/path/to/received-ensembles" "$AI_ARR_WORKING_FOLDER/raw-data"
```

For each state, place the DCDs in `sorted_wrapped/`. For example, check the
path for basal replica 35.

```bash
ls "$AI_ARR_WORKING_FOLDER/raw-data/basal_arr2_hmr/sorted_wrapped/basal_arr2_hmr_rep35_wrapped.dcd"
```

For the phosphopeptide-bound state, substitute `v2rpp_arr2dp_hmr` for
`basal_arr2_hmr` in the folder and filenames. For other replicas, replace
`35` in the filename with the replica number (35–47 inclusive).
The checkout supplies the matching topologies in `data/basal_arr2_proteinonly.pdb`
and `data/v2rpp_arr2dp_proteinonly.pdb`.

### Optional walker IDs

If you have only the DCDs, use `--no-exchange-history` when
[exporting cluster assignments](frame-clustering.md#fit-umap-and-hdbscan).
Training, attention analysis and embedding generation need no extra options.

To include walker IDs, place the matching histories in `sorted_history/`
beside `sorted_wrapped/`. The file for basal replica 35 should be here.

```bash
ls "$AI_ARR_WORKING_FOLDER/raw-data/basal_arr2_hmr/sorted_history/basal_arr2_hmr_rep35.sort.history"
```

The assignment export reads the walker ID from the second column of each
history row. Keep the rows in trajectory order because timesteps can repeat
at restarts.

## Check the input files

To check the 26 DCDs without histories, run the trajectory tests. They check
that all files are present and nonempty and load the last frame of replica 43
with each state's topology. They check frame counts for all 26 DCDs on Linux
and for replica 43 of each state on macOS.

```bash
python -m unittest tests.integration.test_sorted_replica_trajectories
```

With all 26 matching histories, run the full integration suite. It also
checks history row order, walker IDs and agreement with the DCD frame counts.

```bash
python -m unittest discover -s tests/integration
```

## Construct the model inputs

The residue-token training command constructs the features when it first
loads each replica. After the initial frames are excluded, each of the
62 tail residues (357–418, chain B) contributes one row of Cα distances in
each frame. Columns cover all 418 arrestin residues in both ensembles and
the 29 chain V peptide residues in the active ensemble. Within each replica,
each distance column is standardized over the retained frames and tail rows.
Each sample retains its source replica and original zero-based frame index.

The default training workflow writes one feature cache shard per requested
replica under `$AI_ARR_WORKING_FOLDER/cache`. Later runs with matching
inputs and preprocessing settings can reuse those shards. The three-frame
test above exercises coordinate loading, feature construction and cache reuse
without requiring production DCDs.

# ai-arr

This repository uses a residue-token transformer autoencoder to analyze
β-arrestin 1 trajectories in the basal and V2R phosphopeptide-bound states.
A trained ensemble supports two analyses: identifying tail segments from
attention and assigning simulation frames to conformational clusters.

## Installation

From the checkout, create the Conda environment for your platform. It includes
the VMD Python module used to read trajectories. The Linux environment includes
the CUDA 12.9 runtime. The GPU host must have a compatible NVIDIA driver.

```bash
# Apple-silicon macOS
conda env create -f aiarrenv.yml

# Linux x86-64
conda env create -f aiarrenv-linux-64.yml
```

Choose the command for your platform, then install the package and run the
three-frame trajectory test from the repository root.

```bash
conda activate aiarrenv
python -m pip install --no-deps -e .
python -m unittest tests.unit.test_trajectory_fixture
```

The checkout supplies all inputs for the unit suite, including a three-frame
DCD for the installation check. Run `python -m unittest discover -s tests/unit`
for the full unit suite. The [input checks](docs/data-processing.md#check-the-input-files)
use the full-length trajectories.

## Analysis workflow

See the [repository layout](docs/project-structure-public.md) for the scripts,
Python modules, inputs and tests used in each stage.

The authors provide the full-length, temperature-sorted trajectories for
replicas 35–47 in each state upon request.
Both state-specific topologies are included in the checkout. After receiving
the files, set `AI_ARR_WORKING_FOLDER` to the absolute path of the folder
containing `raw-data/`. See the
[trajectory setup instructions](docs/data-processing.md#set-up-the-trajectories)
for the directory layout and an example using files on another drive.

| Step | What it produces |
| --- | --- |
| 1. [Data processing](docs/data-processing.md) | Frame identities, Cα distance features and reusable replica caches |
| 2. [Model training](docs/model-training.md) | Checkpoints and configurations for individual ensemble members |
| 3a. [Attention analysis](docs/attention-analysis.md) | Ensemble attention, residue partitions and tail-segment boundaries |
| 3b. [Frame clustering](docs/frame-clustering.md) | Embeddings and a CSV of cluster assignments keyed to replica and frame |

Run steps 3a and 3b independently after training. Step 3a uses all ensemble
members. Step 3b uses the member associated with the specified training and
validation replicas.

## Authors

- Margaret Robinson
- Hung Do
- Chutian Weng
- Lei Shi (PI)

## How to cite

If you use this code in your research, please cite our preprint.

Robinson, M. J., Ngo, V., Javitch, J. A., & Shi, L. (2026).
Transformer-based framework uncovers state-dependent modular organization and
conformational landscapes of the β-arrestin 1 C-terminal tail.
*bioRxiv*. [DOI 10.64898/2026.06.06.730629](https://doi.org/10.64898/2026.06.06.730629)

We will update this citation when the manuscript is published.

## License

See the [GNU General Public License, version 3](LICENSE).

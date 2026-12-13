# PATH: Probabilistic Adaptation of Time-Series Histories for Frozen Forecasters

[Methodology](#methodology) · [Results](#results) · [Quick start](#quick-start) · [Installation](#installation) · [Reproduce the experiments](#reproduce-the-experiments) · [Outputs](#outputs)

When a sensor goes offline, several histories can fit the remaining measurements. Choosing a single reconstruction discards that uncertainty, and the most accurate reconstruction may still lead to a poor forecast.

[PATH](path_forecasting/models.py#L76) learns a distribution over missing measurements using **forecast error** as the main training signal. It preserves every observed value, runs a frozen forecaster on each sampled history and combines the predictions into **one point forecast**. This repository includes the implementation, [experiment settings](configs/ett.json) and [results reported in the paper](results/).

Across four ETT datasets with 25% of historical time points masked, PATH reduced mean squared error (MSE) by **1.54%** and mean absolute error (MAE) by **1.02%** relative to a matched adapter that uses a single history. Sampling multiple histories increased both training and inference costs.

## Methodology

[![PATH architecture. Frozen UniTS supplies an initial completion. A Gaussian adapter samples only the missing entries. Frozen Time-MoE forecasts each history, and a residual head adjusts the average.](assets/architecture.png)](assets/architecture.png)

1. **Fill the gaps.** A frozen [UniTS imputer](path_forecasting/vendor/UniTS.py) supplies an initial estimate for each missing measurement.
2. **Sample plausible histories.** For each channel, the [encoder](path_forecasting/channel_encoder.py) uses the observations, initial estimates, mask and gap lengths. The [Gaussian adapter](path_forecasting/probabilistic_imputer.py) corrects the estimated mean and learns temporal covariance with a diagonal term and a rank-four term. Only missing entries vary across samples. PATH draws four histories during training and eight at evaluation.
3. **Forecast and combine.** A frozen [Time-MoE model](path_forecasting/backbone.py) forecasts each history separately. A [residual head](path_forecasting/models.py#L61) adjusts the average forecast using observed values, the mask, gap lengths and a linearly interpolated history.

During adaptation, only the Gaussian adapter and residual head train. The [loss](path_forecasting/models.py) combines forecast MSE with reconstruction MSE, a Gaussian negative log-likelihood for missing measurements and a penalty on the mean correction.

## Results

Each example uses **96 historical steps to forecast the next 96** across seven channels. We simulate outages by masking the same 24 time points in every channel in blocks of up to five steps. Validation and test masks stay fixed across methods and seeds.

The tables report standardized test errors averaged over seeds 2025, 2026 and 2027. Lower values are better. The two experiments trained PATH independently, so compare scores within each table. The headings identify the corresponding `suite` in [all_runs.csv](results/all_runs.csv).

### Probabilistic vs. deterministic adaptation (`deterministic`)

Both methods use the same frozen UniTS and Time-MoE checkpoints and the same encoder and residual head architectures. The deterministic adapter supplies a single corrected mean history. PATH additionally learns a covariance, uses a Gaussian likelihood loss and averages forecasts across samples. This comparison measures their combined effect.

| Dataset | Deterministic MSE | PATH MSE | MSE reduction | Deterministic MAE | PATH MAE | MAE reduction |
|:---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 0.450566 | **0.449621** | 0.210% | 0.478357 | **0.478318** | 0.008% |
| ETTh2 | 0.164759 | **0.158516** | 3.789% | 0.289261 | **0.281459** | 2.697% |
| ETTm1 | 0.453429 | **0.446646** | 1.496% | 0.450018 | **0.445138** | 1.084% |
| ETTm2 | 0.105704 | **0.105007** | 0.659% | 0.227535 | **0.226890** | 0.283% |

PATH reduced both errors in **11 of 12** dataset–seed pairs. The exception was ETTh1 at seed 2027. The MSE reduction ranged from 0.21% on ETTh1 to 3.79% on ETTh2. The headline percentages weight the four datasets equally after computing relative reductions from the three-seed means.

**Computational cost.** Across 12 runs per method, adaptation took 22.48 hours for PATH and 6.90 hours for the deterministic adapter. After warm-up, mean inference throughput was 118 and 767 windows per second, respectively.

### Comparison with SAITS and UniTS (`six`)

The table shows the three systems with a residual head. For each dataset and seed, all three use the same frozen Time-MoE checkpoint. SAITS and UniTS update their imputers during adaptation. PATH keeps UniTS frozen and trains the Gaussian adapter instead.

| Dataset | SAITS MSE | UniTS MSE | PATH MSE | SAITS MAE | UniTS MAE | PATH MAE |
|:---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 0.452727 | 0.458021 | **0.449959** | 0.479394 | 0.482708 | **0.478532** |
| ETTh2 | 0.164729 | 0.164831 | **0.158224** | 0.289639 | 0.289861 | **0.281180** |
| ETTm1 | 0.461400 | 0.453508 | **0.448757** | 0.454305 | 0.450811 | **0.446055** |
| ETTm2 | 0.105216 | 0.103681 | **0.103559** | 0.228662 | 0.226886 | **0.226551** |

PATH had the lowest three-seed mean MSE and MAE on all four datasets. At the individual seed level, it ranked first in 10 of 12 comparisons for each metric. The same suite also evaluates all three systems without the residual head. Adding the head reduced both PATH errors in all 12 pairs.

## Quick start

Run all commands from the repository root. To **verify the paper results** without installing dependencies or downloading ETT, run the following command with Python 3.10.

```bash
python scripts/verify_results.py
```

The script uses only the standard library. It checks [96 runs](results/all_runs.csv) against [854 adaptation epochs](results/training_curves.csv) and recomputes the comparisons from the archived scores. To train the models, follow the installation steps below.

## Installation

### 1. Create a Python 3.10 environment

The bundled Time-MoE implementation requires **Transformers 4.40.1**. Use a fresh environment, for example with Conda.

```bash
conda create -n path-forecasting python=3.10 pip -y
conda activate path-forecasting
```

### 2. Choose one PyTorch build

Run **one** of the following commands for Linux or Windows. The first two use the PyTorch and torchvision versions tested locally. The third matches the versions recorded for the paper runs.

**CPU** for a quick test

```bash
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU with CUDA 12.6**

```bash
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
```

**NVIDIA GPU with CUDA 13.0** for the paper configuration

```bash
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
```

See the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) for other builds. Keep torch and torchvision paired. Use the default package index for the next step.

### 3. Install and check the remaining dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision, transformers; print(torch.__version__, torchvision.__version__, transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For GPU training, check that the last line reports `CUDA available: True`. CPU tests work with either value. The [requirements](requirements.txt) allow both tested version pairs. To match the paper's file locking dependency exactly, add `filelock==3.32.3` to the first command above. Local tests used `filelock==3.29.0`.

### 4. Test the training pipeline

Run both comparisons on synthetic data. These commands default to CPU and use one epoch per stage and one test batch.

```bash
python run.py --suite six --smoke
python run.py --suite deterministic --smoke
```

The runner writes to `outputs/six_smoke/` and `outputs/deterministic_smoke/` and marks the scores as `partial=True`. To test a GPU, use a separate output directory, for example `python run.py --suite deterministic --smoke --device cuda:0 --output-root outputs/gpu_smoke`.

To run both CPU checks in temporary directories and test result aggregation and checksum validation, use `python -m unittest discover -s tests -v`.

## Reproduce the experiments

### 1. Prepare ETT-small

Open [time_moe_test_datasets on Google Drive](https://drive.google.com/drive/folders/1KjnAYr9X3D-jyJpo4yM7Giyq5V1Hga_7) and download the [ETT-small folder](https://drive.google.com/drive/folders/1RCP-yXzl8hMUhpGL5364CiwNsGohN2BY), or use the individual CSV links below. If you download the folder as a ZIP archive, extract it first. Place the four CSV files directly in `dataset/ETT-small/` under the repository root.

| Dataset | Sampling interval | Time steps | Download |
|:---|:---|---:|:---|
| ETTh1 | 1 hour | 17,420 | [ETTh1.csv](https://drive.usercontent.google.com/download?export=download&id=1pUery7DN_oVvR-Xghtu0elopuD0zAFtr) |
| ETTh2 | 1 hour | 17,420 | [ETTh2.csv](https://drive.usercontent.google.com/download?export=download&id=1seQofmebrPOLtFFk6bUNulfo6O1isP8j) |
| ETTm1 | 15 minutes | 69,680 | [ETTm1.csv](https://drive.usercontent.google.com/download?export=download&id=199zgJk__eFSMP3gPaqjEgNasl4b0scmN) |
| ETTm2 | 15 minutes | 69,680 | [ETTm2.csv](https://drive.usercontent.google.com/download?export=download&id=1a8qdrefbklYR_THdN8WFa1IW9BmpYmoj) |

Each file contains a timestamp and seven measurements. A 96-step forecast covers four days on ETTh1 and ETTh2, and one day on ETTm1 and ETTm2. The runner expects complete source files and masks historical observations when constructing windows. It uses the first 70% for training, the next 10% for validation, a 5% reserved interval and the last 15% for testing. Standardization uses training data only.

To check the files before training, run the optional preparation step. It verifies the [SHA-256 checksums](configs/datasets.json) and writes the resolved experiment configurations without training any models.

```bash
python run.py prepare --suite six
```

Training performs the same checks automatically. Preserve the original line endings and avoid re-saving the CSVs in a spreadsheet editor. If the files are already on disk, pass `--data-dir /path/to/ETT-small` to both `prepare` and `run`. The directory must contain the CSVs directly.

### 2. Run the two comparisons

```bash
python run.py run --suite six
python run.py run --suite deterministic
```

Full runs default to `cuda:0`, all four datasets and seeds 2025, 2026 and 2027. Each suite uses the [ETT configuration](configs/ett.json). Within a suite, methods share the forecasting checkpoint and the corresponding imputer initialization for each dataset–seed pair.

| Suite | Methods | Runs | Bash shortcut |
|:---|:---|---:|:---|
| `six` | SAITS, UniTS and PATH, each with and without the residual head | 72 | [run_six.sh](scripts/run_six.sh) |
| `deterministic` | Deterministic adapter and PATH, both with the residual head | 24 | [run_deterministic.sh](scripts/run_deterministic.sh) |
| `main` | Only the three systems with the head | 36 | [run_main.sh](scripts/run_main.sh) |
| `ablation` | Only the three systems without the head | 36 | [run_ablation.sh](scripts/run_ablation.sh) |

Use `six` to compare systems with and without the residual head under shared initializations. The following example requires only `ETTh1.csv` and trains the three systems with a residual head for one seed.

```bash
python run.py run --suite main --datasets etth1 --seeds 2025 --output-root outputs/example
```

Repeat the same command to resume. The runner verifies completed stages by checksum and restarts interrupted stages. Choose a fresh directory when changing code, data, run settings or the selection of methods. Use `--save-predictions` to retain per-window predictions, targets, masks, window starts, channel names and forecasts from linearly filled histories.

## Outputs

A completed run writes three CSV files under `outputs/<suite>/` or the chosen `--output-root`. To rebuild the tables for the single-seed example above, keep its manifest, configurations, checkpoints, logs and completion markers together and run the following command.

```bash
python run.py aggregate --output-root outputs/example
```

| File | Contents |
|:---|:---|
| `all_runs.csv` | One row per method, dataset and seed, including test errors, selected epoch, validation MSE, reconstruction errors and compute costs |
| `main_comparison.csv` | Mean and sample standard deviation of MSE and MAE over seeds for each dataset and method. Standard deviations are blank for a single seed |
| `training_curves.csv` | One row per adaptation epoch with validation MSE, total loss, forecast MSE, reconstruction MSE, Gaussian NLL and mean correction penalty |

Join runs and curves on `suite`, `dataset`, `seed` and `method`. Curves start at epoch one. If validation selects the initialized model, `all_runs.csv` records `selected_epoch=0` and its validation MSE. The [paper results](results/) remain separate from new runs.

## Third-party models

The experiments train the forecasting and imputation models on each ETT dataset. No external pretrained checkpoints are required. The links below point to the code used by PATH.

| Model | Role in the experiments |
|:---|:---|
| [UniTS](path_forecasting/vendor/UniTS.py) | PATH uses only the imputation task. After training on masked historical values, PATH and the deterministic adapter freeze the imputer. The UniTS baseline continues updating it during adaptation. |
| [Time-MoE](path_forecasting/vendor/modeling_time_moe.py) | Each dataset–seed pair uses a four-layer model trained from scratch on complete histories. All methods freeze it during adaptation. The [forecasting wrapper](path_forecasting/backbone.py) applies the same model to each channel separately. |
| [SAITS](path_forecasting/models.py#L29-L59) | The local imputer interface loads `BackboneSAITS` from [PyPOTS 1.5](requirements.txt). The baseline first learns to reconstruct masked values, then updates the imputer using both forecast and reconstruction losses. |

## License

The original PATH code is available under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY.md) for upstream repositories, papers, licenses and ETT-small attribution.

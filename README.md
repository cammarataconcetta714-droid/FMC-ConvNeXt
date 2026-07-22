# FMC-ConvNeXt

FMC-ConvNeXt is a ConvNeXt-based regression framework for underwater RGB image analysis. This repository provides the modular implementation of source-domain pretraining and sampling-point-isolated, supervised target-domain adaptation for two target domains.

## Project structure

```text
FMC-ConvNeXt/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── train.py
├── test.py
├── configs/
│   ├── __init__.py
│   ├── default_config.py
│   └── paths.example.json
├── models/
│   ├── __init__.py
│   ├── modules.py
│   └── fmc_convnext.py
├── data_pipeline/
│   ├── __init__.py
│   ├── dataset.py
│   └── sampling_point_split.py
├── engine/
│   ├── __init__.py
│   ├── trainer.py
│   └── early_stopping.py
├── utils/
│   ├── __init__.py
│   ├── metrics.py
│   ├── deployment.py
│   └── runtime.py
└── tests/
    ├── __init__.py
    └── test_sampling_point_split.py
```

## Model modules

The ConvNeXt backbone is integrated with five task-oriented modules:

1. `SpectralAttentionModule`
2. `PhysicsConstrainedFeaturePyramid`
3. `UncertaintyWeightedFusion`
4. `DynamicKernelSelection`
5. `PhysicsGuidedDistillationLoss`

The implementation retains the original module connections, regression head, uncertainty output, losses, and loss weights.

## Experimental workflow

The training entry point first partitions the source domain by sampling point into mutually exclusive training, validation, and test subsets. Normalization statistics are calculated from training labels only. The source model is optimized on the training subset, selected by validation performance, and evaluated once on the held-out test subset.

The best source-domain weights initialize separate supervised adaptations for Target Domain 1 and Target Domain 2. Each target domain has its own sampling-point-isolated training, validation, and test split. Validation performance controls early stopping and model selection; test results are not used to choose a model, seed, split, or calibration setting.

## Data organization

Image filenames must use either of these patterns:

```text
<sampling_point_id>-<image_id>.<extension>
<sampling_point_id>_<image_id>.<extension>
```

For example, both `1-1.jpg` and `1_1.bmp` are assigned to sampling point `1`. A filename without `-` or `_` raises `ValueError`; the code never falls back to image-level random splitting.

The CSV file must contain at least a `filename` column and a column for the selected water-quality target, such as `turbidity`. The filename values must match files in the associated image directory.

Copy `configs/paths.example.json` to a local configuration file and update its relative paths, or provide all data paths on the command line. Local raw data and path configurations should not be committed.

## Installation

```bash
pip install -r requirements.txt
```

## Training

Using a path configuration:

```bash
python train.py --config configs/paths.example.json --result-dir outputs/experiment --seed 42
```

Or supplying all paths explicitly:

```bash
python train.py \
  --source-csv data/source/source.csv \
  --source-img-dir data/source/images \
  --target1-csv data/target1/target1.csv \
  --target1-img-dir data/target1/images \
  --target2-csv data/target2/target2.csv \
  --target2-img-dir data/target2/images \
  --result-dir outputs/experiment \
  --seed 42
```

The repository does not include raw data, so full training cannot run until the required CSV files and images are supplied.

## Evaluation

`test.py` is evaluation-only and does not train or select a model:

```bash
python test.py \
  --weights outputs/experiment/models/model.pth \
  --csv data/target1/target1.csv \
  --img-dir data/target1/images \
  --target-column turbidity \
  --deployment-metrics
```

It reports image-level and sampling-point-aggregated R², MAE, RMSE, and MAPE. Deployment measurement is optional and includes latency, FPS, parameter memory, FLOPs-related model statistics, and peak CUDA memory where available.

## Data availability

The raw underwater images and corresponding laboratory measurements are not publicly distributed. They may be made available from the corresponding author upon reasonable request.

## Model weights

Trained model weights are not provided in this repository.

## Citation

Citation information will be added after publication.

# FMC-ConvNeXt

Official implementation of FMC-ConvNeXt for underwater RGB-based retrieval of turbidity (Turb) and suspended solids (SS).

## Features

- FMC-ConvNeXt architecture with five task-oriented modules
- Source-domain pretraining
- Supervised target-domain adaptation
- Sampling-point-isolated training, validation, and testing
- R², MAE, RMSE, and MAPE evaluation
- Inference speed, parameter-memory, and peak GPU-memory evaluation

## Repository structure

```text
FMC-ConvNeXt/
├── FMC_ConvNeXt_sampling_point_isolated.py
├── README.md
├── requirements.txt
└── configs/
    └── paths.example.json
```

The repository does not include raw data, experiment outputs, or pretrained model weights.

## Sampling-point identifiers

Image filenames may use either of the following formats:

```text
<sampling_point_id>-<image_id>.<extension>
<sampling_point_id>_<image_id>.<extension>
```

For example, `1-1.jpg` and `1_1.bmp` both have sampling-point ID `1`. The filename prefix defines the sampling point. All images from the same sampling point are assigned exclusively to one of the training, validation, or test subsets; the code does not split images from a sampling point across subsets.

## Data preparation

A typical local data layout is:

```text
data/
├── source/
│   ├── source.csv
│   └── images/
├── target1/
│   ├── target1.csv
│   └── images/
└── target2/
    ├── target2.csv
    └── images/
```

Each CSV file must contain a `filename` column and a column for the water-quality parameter to be retrieved, such as `turbidity`. Filenames in the CSV must correspond to files in the associated image directory.

Copy `configs/paths.example.json` to a local configuration file and edit its values if your data are stored elsewhere. Local data and configuration details should not be committed.

## Installation

Python 3.9 or a compatible later version is recommended.

```bash
pip install -r requirements.txt
```

## Usage

Run with the example relative-path configuration:

```bash
python FMC_ConvNeXt_sampling_point_isolated.py --config configs/paths.example.json --target-column turbidity
```

Alternatively, provide all data paths on the command line:

```bash
python FMC_ConvNeXt_sampling_point_isolated.py \
  --source-csv data/source/source.csv \
  --source-img-dir data/source/images \
  --target1-csv data/target1/target1.csv \
  --target1-img-dir data/target1/images \
  --target2-csv data/target2/target2.csv \
  --target2-img-dir data/target2/images \
  --target-column turbidity \
  --output-dir outputs/fmc_convnext
```

Command-line path values override the corresponding values in the JSON configuration. Use `--help` to view the training, split, early-stopping, and output options.

## Data availability

The raw underwater images and corresponding laboratory measurements are not publicly distributed. They may be made available from the corresponding author upon reasonable request.

## Model weights

Pretrained model weights are not provided in this repository.

## Citation

Citation information will be added after publication.

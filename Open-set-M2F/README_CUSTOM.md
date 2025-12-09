# Open-set-M2F with Uncertainty-based Loss Function

This repository extends the original [Open-set-M2F](https://github.com/facebookresearch/Mask2Former) repository with uncertainty-based loss functions for improved anomaly detection. The implementation adds energy-based, entropy-based, and softmax distance uncertainty losses to enhance out-of-distribution detection performance.

## 🚀 Features

- **Uncertainty-based Loss Functions**: Energy, entropy, based uncertainty losses
- **Binary Mask Support**: Training with binary masks (0=inlier, 255=outlier)
- **Enhanced Evaluation Metrics**: FPR95, AP, AUROC, AuIoU, IoU, and F1 score
- **Synthetic Dataset Support**: Easy integration of synthetic training data

## 📋 Table of Contents

- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Inference/Evaluation](#inferenceevaluation)
- [Custom Modifications](#custom-modifications)
- [Configuration](#configuration)

## 🔧 Installation

Follow the original installation instructions from [INSTALL.md](INSTALL.md). The key requirements are:

```bash
# Install dependencies
pip install -r requirements.txt

# Install Detectron2 (follow official instructions)
# https://detectron2.readthedocs.io/tutorials/install.html

# Compile CUDA kernels
cd mask2former/modeling/pixel_decoder/ops
sh make.sh
```

## 📦 Dataset Preparation

### Training Dataset Structure

Place your training dataset in the following structure:

```
train_set/
├── synthetic_images/     # Training images (*.jpg)
└── synthetic_masks/     # Binary masks (*.png)
                         # 0 = inlier, 255 = outlier
```

**Important**: The masks should be binary:
- `0`: Normal/inlier regions
- `255`: Anomaly/outlier regions

### Validation Dataset Structure

Place validation datasets in the `val/` directory:

```
val/
├── fishyscapes/
│   ├── Static/
│   │   ├── original/     # Images (*.png)
│   │   └── labels/      # Labels (*.png)
│   └── LostAndFound/
│       ├── original/     # Images (*.png)
│       └── labels/       # Labels (*.png)
├── road_anomaly/
│   ├── original/         # Images (*.jpg)
│   └── labels/           # Labels (*.png)
└── segment_me/
    ├── dataset_AnomalyTrack/
    └── dataset_ObstacleTrack/
```

## 🎯 Training

### Quick Start

Train the model with uncertainty-based loss:

```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --num-gpus 3
```

### Training Configuration

The training configuration file is located at:
```
configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml
```

Key configuration parameters:

```yaml
MODEL:
  MASK_FORMER:
    # Loss weights
    CLASS_WEIGHT: 2.0
    MASK_WEIGHT: 5.0
    DICE_WEIGHT: 5.0
    JSD_WEIGHT: 1.0
    # Uncertainty loss weights
    UNCERTAINTY_WEIGHT: 1.0
    UNCERTAINTY_ENERGY_WEIGHT: 0.5
    UNCERTAINTY_ENTROPY_WEIGHT: 0.5
  SEM_SEG_HEAD:
    NUM_CLASSES: 20  # 19 normal classes + 1 anomaly class + no_object

INPUT:
  DATASET_MAPPER_NAME: "mask_former_semantic_binary"

DATASETS:
  TRAIN: ("synthetic_train",)
  TEST: ("fs_static_val", "fs_laf_val", "road_anomaly", ...)
```

### Training Parameters

- `--config-file`: Path to configuration file
- `--num-gpus`: Number of GPUs to use
- `--resume`: Resume training from checkpoint (optional)
- `--eval-only`: Evaluation only mode (optional)

## 🔍 Inference/Evaluation

### Single Dataset Evaluation

Evaluate on a specific validation dataset:

```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --eval-only \
    MODEL.WEIGHTS path/to/your/model.pth \
    DATASETS.TEST fs_static_val
```

### Multiple Dataset Evaluation

Evaluate on multiple datasets:

```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --eval-only \
    MODEL.WEIGHTS path/to/your/model.pth \
    DATASETS.TEST "('fs_static_val', 'fs_laf_val', 'road_anomaly')"
```

### Available Validation Datasets

- `fs_static_val`: Fishyscapes Static
- `fs_laf_val`: Fishyscapes LostAndFound
- `road_anomaly`: Road Anomaly
- `smiyc_anomalytrack_val`: SegmentMe AnomalyTrack
- `smiyc_obstacletrack_val`: SegmentMe ObstacleTrack

### Evaluation Metrics

The evaluation outputs the following metrics:

- **FPR@TPR95**: False Positive Rate at True Positive Rate = 95%
- **AP**: Average Precision
- **AUROC**: Area Under ROC Curve


## 🔨 Custom Modifications

This repository extends the original Open-set-M2F with the following modifications:

### 1. Uncertainty Loss Functions

**File**: `mask2former/modeling/criterion.py`

Added `loss_uncertainty()` method that computes:
- **Energy-based uncertainty**: `-log(sum(exp(logits)))`
- **Entropy-based uncertainty**: `-sum(p * log(p))`
- **Combined uncertainty**: Weighted combination of all above

### 2. Dataset Registration

**File**: `mask2former/data/datasets/register_synthetic.py`

Registers the synthetic training dataset with binary masks:
- Automatically maps binary masks (0, 255) to class labels (0, 19)
- Supports custom dataset paths via environment variable

### 3. Binary Mask Dataset Mapper

**File**: `mask2former/data/dataset_mappers/mask_former_semantic_dataset_mapper_binary.py`

Handles binary mask format:
- Converts 0 → class 0 (inlier)
- Converts 255 → class 19 (outlier)

### 4. Enhanced Evaluation Metrics

**File**: `mask2former/evaluation/ood_detection_evaluation_UNO.py`

Extended evaluation to include:
- FPR@TPR95 calculation
- IoU and AuIoU metrics
- F1 score computation

### 5. Configuration Updates

**File**: `mask2former/config.py`

Added uncertainty loss weight configurations:
- `UNCERTAINTY_WEIGHT`
- `UNCERTAINTY_ENERGY_WEIGHT`
- `UNCERTAINTY_ENTROPY_WEIGHT`

### 6. Model Architecture Updates

**File**: `mask2former/maskformer_model_joint_flow.py`

Integrated uncertainty loss into the training pipeline:
- Added uncertainty loss to weight dictionary
- Included "uncertainty" in losses list

## ⚙️ Configuration

### Adjusting Loss Weights

Modify the configuration file to adjust loss weights:

```yaml
MODEL:
  MASK_FORMER:
    UNCERTAINTY_WEIGHT: 1.0        # Combined uncertainty loss
    UNCERTAINTY_ENERGY_WEIGHT: 0.5  # Energy-based loss
    UNCERTAINTY_ENTROPY_WEIGHT: 0.5 # Entropy-based loss
```

### Custom Dataset Paths

Set environment variable for custom dataset paths:

```bash
export DETECTRON2_DATASETS=/path/to/your/datasets
```

## 📁 File Structure

Key files added/modified:

```
Open-set-M2F/
├── train_uncertainty.py                    # New training script
├── mask2former/
│   ├── modeling/
│   │   └── criterion.py                     # Added uncertainty loss
│   ├── data/
│   │   ├── datasets/
│   │   │   ├── register_synthetic.py       # New dataset registration
│   │   │   ├── register_fs_static.py        # Modified paths
│   │   │   ├── register_fs_laf.py          # Modified paths
│   │   │   └── register_road_anomaly.py    # Modified paths
│   │   └── dataset_mappers/
│   │       └── mask_former_semantic_dataset_mapper_binary.py  # New mapper
│   ├── evaluation/
│   │   └── ood_detection_evaluation_UNO.py  # Enhanced metrics
│   ├── config.py                           # Added uncertainty configs
│   └── maskformer_model_joint_flow.py      # Integrated uncertainty loss
└── configs/
    └── cityscapes/
        └── semantic-segmentation/
            └── swin/
                └── maskformer2_swin_large_uncertainty_loss.yaml  # New config
```

## 🐛 Troubleshooting

### Dataset Not Found

Ensure datasets are properly registered:

```python
from detectron2.data import DatasetCatalog
print(DatasetCatalog.list())  # Should include "synthetic_train"
```

### Loss Function Not Working

Check that the configuration includes:
- `losses = ["labels", "masks", "jsd", "uncertainty"]`
- Corresponding weight configurations

### Class Number Mismatch

Ensure `NUM_CLASSES` is set to 20 (19 normal + 1 anomaly + no_object)

### CUDA Out of Memory

Reduce batch size in configuration:

```yaml
SOLVER:
  IMS_PER_BATCH: 8  # Reduce from 12
```

## 📚 Additional Documentation

- [Uncertainty Loss Training Guide](UNCERTAINTY_LOSS_TRAINING.md): Detailed training guide
- [Loss Functions Documentation](LOSS_FUNCTIONS.md): Loss function details
- [Dataset Path Changes](DATASET_PATH_CHANGES.md): Dataset path modifications

## 📝 Citation

If you use this code, please cite the original papers:

```bibtex
@inproceedings{delic24bmvc,
  title={Outlier detection by ensembling uncertainty with negative objectness},
  author={Anja Delić and Matej Grcic and Siniša Šegvić},
  journal={BMVC 2024 British Machine Vision Conference},
  year={2024}
}
```

## 🙏 Acknowledgments

- Original Open-set-M2F repository: [Mask2Former](https://github.com/facebookresearch/Mask2Former)
- This implementation extends the original work with uncertainty-based loss functions

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


# Improving Road Anomaly Segmentation via Object Placement and Uncertainty Awareness

![Framework of OPUA](DA-OPN/assets/Framework.jpg)  

## Project Overview
This project presents the complete implementation of the **OPUA (Object Placement with Uncertainty-Aware training)** framework, which builds upon open-set semantic segmentation baselines (UNO and EAM) to address road anomaly segmentation challenges in safety-critical scenarios (e.g., autonomous driving). The framework combines realistic out-of-distribution (OoD) synthetic data generation with uncertainty-aware training, significantly enhancing the model's robustness in detecting unknown road hazards (such as fallen cargo, stray animals, and construction debris) and generalizing across complex open-world driving environments.

The framework consists of two interdependent core modules, enabling a full workflow of "high-quality synthetic data generation → uncertainty-aware model training" while supporting independent development and testing.


## 📚 Foundational Baseline Models
The OPUA framework extends the following baseline models for open-set semantic segmentation:

### UNO: Outlier detection by ensembling uncertainty with negative objectness
[Anja Delić](https://github.com/adelic99), [Matej Grcić](https://matejgrcic.github.io/), [Siniša Šegvić](https://www.zemris.fer.hr/~ssegvic/index_en.html)  
Published in BMVC 2024  
[[`arXiv`](https://arxiv.org/abs/2402.15374)]


## Key Innovations & Contributions
1. Proposes the **Distribution-Aligned Object Placement Network (DA-OPN)** to generate spatially and semantically coherent OoD data, resolving the unrealistic object placement issue of naive copy-paste methods.
2. Introduces an **uncertainty-aware learning strategy** that fuses energy and entropy metrics for hard-example mining, guiding the model to focus on ambiguous high-information regions.
3. Achieves strong pixel-level anomaly segmentation performance across four local evaluation splits—Road Anomaly (test, 60 images), Fishyscapes L&F (val, 100 images), SMIYC RA-21 (val, 10 images), and SMIYC RO-21 (val, 30 images)—reaching 94.86±0.41% AP on SMIYC RO-21 (val) and reducing the four-benchmark average FPR₉₅ from 5.39% (synthetic-only UNO re-run) to 3.17% across 3 seeds using the 810-image BDD-Anomaly reference manifest.


### Core Workflow
1. **Data Generation**: DA-OPN generates high-quality synthetic OoD images and binary masks by constraining objects to valid drivable regions and aligning feature distributions with real anomalies.
2. **Model Training**: The segmentation model (based on UNO/EAM) is trained with synthetic data, augmented by the uncertainty-aware loss to bridge the gap between synthetic and real anomaly uncertainty responses.
3. **Inference**: The trained model outputs anomaly score maps that accurately highlight abnormal regions.


## 🔹 Folder 1: DA-OPN (Distribution-Aligned Object Placement Network)
### Core Role
Serves as the **synthetic data generator** for the OPUA framework. It addresses the critical flaw of conventional copy-paste methods (unrealistic object-scene interactions) by generating OoD data that is spatially plausible and feature-aligned with real-world anomalies.

### Key Capabilities
- **Spatially Constrained Placement**: Limits anomaly insertion to valid drivable road regions, avoiding physically implausible positions (e.g., objects floating in the sky or embedded in buildings).
- **Feature Distribution Alignment**: Aligns the statistical properties (mean, variance, covariance) of synthetic anomaly features with real anomalies, minimizing the domain gap between synthetic and real data.
- **High-Quality Output**: Produces synthetic images and corresponding binary masks (0 = inlier, 255 = outlier) for direct use in model training.


### Feature Distribution Alignment Visualization

<table style="width:100%; border-collapse: collapse;">
  <tr>
    <td style="width:50%; padding:0 15px; text-align:center; vertical-align:top;">
      <h4>Before Alignment</h4>
      <p>The feature distribution of naive synthetic data deviates significantly from real anomalies, leading to poor model generalization:</p>
      <img src="DA-OPN/assets/distribution.png" alt="Feature Distribution (Before Alignment)" style="max-width:100%;">
    </td>
    <td style="width:50%; padding:0 15px; text-align:center; vertical-align:top;">
      <h4>Covariance Alignment Effect</h4>
      <p>The covariance alignment loss (proposed in Eq. (1) of the paper) effectively reduces the statistical discrepancy between synthetic and real features during training:</p>
      <img src="DA-OPN/assets/loss.png" alt="Covariance Alignment Loss Curve" style="max-width:100%;">
    </td>
  </tr>
</table>

### Installation
#### Prerequisites
- **System**: Linux (tested exclusively on Linux environments)
- **Hardware**: NVIDIA GPU with ≥8GB memory
- **Software**:
  - Conda (recommended for dependency management)
  - Python 3.6+
  - PyTorch 1.8.0+
  - torchvision 0.9.0+

#### Environment Setup
```bash
# Create and activate conda environment
conda env create --file=OA-OPN.yml
conda activate DA-OPN
```

### Pretrained Models
| Model | Description | Parameters | Download Link |
|-------|-------------|------------|---------------|
| DA-OPN | OoD Object Placement Network | 276M | [Download](https://drive.google.com/file/d/15BgUHj1LrbQmPdOpzyVuBL7gBgX_K0pL/view?usp=drive_link) |

### Data Preparation
#### Required Datasets
| Dataset | Purpose | Format Requirements | Necessity |
|---------|---------|---------------------|-----------|
| Cityscapes | Provide background scene images and semantic segmentation annotations | PNG (RGB images + labelIds annotations) | ✅ Required |
| COCO | Extract Cityscapes-disjoint OoD object images and masks | RGBA object images + single-channel grayscale masks | ✅ Required |
| BDD-Anomaly (local alias: `BDD100K_anomaly_train`) | Independent unlabeled scene-level real anomaly reference (810 anomalous test-split images, disjoint from all evaluation benchmarks) | PNG/JPG (RGB images) | ⚠️ Optional (recommended for better alignment) |

#### Dataset Structure
```
data/
├── city_scape/
│   ├── images/
│   │   └── city_gt_fine/
│   │       ├── train/          # Training background images
│   │       ├── val/            # Validation images (optional)
│   │       └── test/           # Test images (optional)
│   └── annotation/
│       └── city_gt_fine/
│           ├── train/          # Training semantic annotations
│           ├── val/            # Validation annotations (optional)
│           └── test/           # Test annotations (optional)
├── coco/                       # Strictly Cityscapes-disjoint OOD categories
│   ├── 17_dog/
│   │   ├── objects/            # Object images (RGBA)
│   │   └── masks/              # Corresponding grayscale masks
│   ├── 28_umbrella/
│   │   ├── objects/
│   │   └── masks/
│   └── ... (other non-Cityscapes COCO categories)
└── real_anomaly_ref/ (optional, independent from evaluation benchmarks)
    └── BDD100K_anomaly_train/
        └── images/             # Real anomaly reference images
```


### Usage
#### Training DA-OPN
```bash
python main.py \
    --train_discriminator \
    --discriminator_epochs 50 \
    --discriminator_lr 1e-4 \
    --data_path /path/to/your/data \
    --output_dir ./outputs \
    --num_samples_per_image 10 \
    --device cuda
```

#### Generating Synthetic Data (Inference)
After training, use DA-OPN to generate high-quality synthetic OoD data:
```bash
python inference.py \
    --discriminator_checkpoint ./outputs/discriminator_final.pth \
    --data_path /path/to/your/data \
    --output_dir ./inference_results \
    --top_k 3 \
    --save_images \
    --device cuda
```


## 🔹 Folder 2: Uncertainty-Aware Segmentation Trainer
### Core Role
Serves as the **anomaly segmentation model trainer** for the OPUA framework. It leverages synthetic data from DA-OPN and integrates uncertainty-aware loss functions to enhance out-of-distribution detection performance, building upon the original UNO and EAM baselines.

### Features
- **Uncertainty-based Loss Functions**: Energy-based, entropy-based, and softmax distance uncertainty losses
- **Binary Mask Support**: Training with binary masks (0=inlier, 255=outlier) generated by DA-OPN
- **Enhanced Evaluation Metrics**: FPR95, AP, AUROC, AuIoU, IoU, and F1 score
- **Synthetic Dataset Support**: Seamless integration with synthetic training data from DA-OPN

### Installation
Follow the original installation instructions from [INSTALL.md](INSTALL.md) with these additional steps:

```bash
# Install dependencies
pip install -r requirements.txt

# Install Detectron2 (follow official instructions)
# https://detectron2.readthedocs.io/tutorials/install.html

# Compile CUDA kernels
cd mask2former/modeling/pixel_decoder/ops
sh make.sh
```

### Dataset Preparation
#### Training Dataset Structure (Using DA-OPN Output)
To save you the time of running DA-OPN yourself, we have already packed the results into a ready-to-use bundle for the second-stage uncertainty-aware training.  
You can download it from [here](https://drive.google.com/file/d/1ixqJT9NtzYGNNnAQKwDtRhYQ__jC57EK/view?usp=drive_link). The file structures are:

```
train_set/
├── synthetic_images/     # Training images generated by DA-OPN (*.jpg)
└── synthetic_masks/     # Binary masks generated by DA-OPN (*.png)
                         # 0 = inlier, 255 = outlier
```

**Important**: Masks are binary:
- `0`: Normal/inlier regions
- `255`: Anomaly/outlier regions

#### Validation Dataset Structure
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

### Training (Extended Version with Uncertainty Loss)
#### Quick Start
```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --num-gpus 3
```

#### Training Configuration
Key configuration file:
```
configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml
```

Key settings:
```yaml
INPUT:
  DATASET_MAPPER_NAME: "mask_former_semantic_binary"

DATASETS:
  TRAIN: ("synthetic_train",)  # Uses DA-OPN generated data
  TEST: ("fs_static_val", "fs_laf_val", "road_anomaly", ...)
```

#### Training Parameters
- `--config-file`: Path to configuration file
- `--num-gpus`: Number of GPUs to use
- `--resume`: Resume training from checkpoint (optional)
- `--eval-only`: Evaluation only mode (optional)

### Inference/Evaluation
Because `DenseOODDetectionEvaluatorUNO` uses `distributed=False`, run evaluation with `--num-gpus 1` so all images in each split are evaluated in a single process.

#### Single Dataset Evaluation
```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --num-gpus 1 \
    --eval-only \
    MODEL.WEIGHTS path/to/your/model.pth \
    DATASETS.TEST "('fs_static_val',)"
```

#### Multiple Dataset Evaluation
```bash
python train_uncertainty.py \
    --config-file configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_uncertainty_loss.yaml \
    --num-gpus 1 \
    --eval-only \
    MODEL.WEIGHTS path/to/your/model.pth \
    DATASETS.TEST "('road_anomaly', 'fs_laf_val', 'smiyc_anomalytrack_val', 'smiyc_obstacletrack_val')"
```

#### Available Validation Datasets
- `fs_static_val`: Fishyscapes Static
- `fs_laf_val`: Fishyscapes LostAndFound
- `road_anomaly`: Road Anomaly
- `smiyc_anomalytrack_val`: SegmentMe AnomalyTrack (10 validation images)
- `smiyc_obstacletrack_val`: SegmentMe ObstacleTrack (30 validation images; 100 GT obstacle instances)

#### Evaluation Metrics
- **FPR@TPR95**: False Positive Rate at True Positive Rate = 95%
- **AP**: Average Precision
- **AUROC**: Area Under ROC Curve
- **AuIoU**: Area Under IoU Curve
- **IoU**: Intersection over Union
- **F1 score**: Harmonic mean of precision and recall

### Checkpoints (Baseline Models)
#### UNO
- Mask2Former with SWIN-L backbone (CS&MV) with K+2 classes fine-tuned with ADE20k negatives: [weights](https://drive.google.com/file/d/1ablD-t34MXcP-oSSzSq0-TNz0AxKtp_m/view?usp=sharing)
- Mask2Former with SWIN-L backbone (CS&MV) with K+2 classes fine-tuned with synthetic negatives: [weights](https://drive.google.com/file/d/108CHRZFWTnDBonQv2yRjRL3JNj4_y47E/view?usp=sharing)
- DenseFlow pretrained on CS&MV: [weights](https://drive.google.com/file/d/1vS7K2irT2Gxh_8UQ9Aw1X5t5l6tG0Eol/view?usp=sharing)


### Custom Modifications in Extended Version
The uncertainty-aware segmentation trainer includes these key modifications:

1. **Uncertainty Loss Functions & Stage-1 Alignment Notes** (`mask2former/modeling/criterion.py`, `DA-OPN/models/discriminator.py`)
   - Energy-based uncertainty: `sigmoid(-logsumexp(logits))` (higher value = higher uncertainty)
   - Entropy-based uncertainty: `-sum(p * log(p)) / log(C)`
   - Combined uncertainty: `0.5 * (energy_norm + entropy_norm)` jointly optimized with individual energy and entropy branches on matched queries (weights: 1.0, 0.5, 0.5)
   - Test-time inference uses the standard UNO anomaly score (`ood_detection_evaluation_UNO.py`) with zero extra inference overhead
   - In Stage-1 (`DA-OPN/models/discriminator.py`), when `temperature == teacher_temperature == 0.07`, `loss_contrast` evaluates to zero and contributes zero gradient; Stage-1 feature alignment and ranking are driven by `loss_kl`, `loss_l2`, `loss_cov`, `loss_rank`, and `loss_sparse`.

2. **Dataset Registration** (`mask2former/data/datasets/register_synthetic.py`)
   - Registers synthetic training dataset with binary masks from DA-OPN
   - Maps binary masks (0, 255) to class labels (0, 19)

3. **Binary Mask Dataset Mapper** (`mask2former/data/dataset_mappers/mask_former_semantic_dataset_mapper_binary.py`)
   - Converts 0 → class 0 (inlier)
   - Converts 255 → class 19 (outlier)

4. **Enhanced Evaluation Metrics** (`mask2former/evaluation/ood_detection_evaluation_UNO.py`)
   - FPR@TPR95 calculation
   - IoU and AuIoU metrics
   - F1 score computation

5. **Configuration Updates** (`mask2former/config.py`)
   - Added uncertainty loss weight configurations

6. **Model Architecture Updates** (`mask2former/maskformer_model_joint_flow.py`)
   - Integrated uncertainty loss into training pipeline


## 📄 License

Shield: [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

The majority of this project is licensed under a [MIT License](LICENSE).

Portions of the project are available under separate license terms:
- Swin-Transformer-Semantic-Segmentation: [MIT license](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation/blob/main/LICENSE)
- Deformable-DETR: [Apache-2.0 License](https://github.com/fundamentalvision/Deformable-DETR/blob/main/LICENSE)


## 📝 Citation

If you use this code, please cite the relevant papers:

```BibTeX
@inproceedings{delic24bmvc,
  title={Outlier detection by ensembling uncertainty with negative objectness},
  author={Anja Delić and Matej Grcic and Siniša Šegvić},
  journal={BMVC 2024 British Machine Vision Conference},
  year={2024}
}

@inproceedings{grcic23cvprw,
  title={On Advantages of Mask-level Recognition for Outlier-aware Segmentation},
  author={Matej Grcic and Josip Šarić and Siniša Šegvić},
  journal={CVPR 2023 Workshop Visual Anomaly and Novelty Detection (VAND)},
  year={2023}
}

@inproceedings{cheng2021mask2former,
  title={Masked-attention Mask Transformer for Universal Image Segmentation},
  author={Bowen Cheng and Ishan Misra and Alexander G. Schwing and Alexander Kirillov and Rohit Girdhar},
  journal={CVPR},
  year={2022}
}
```


## 🙏 Acknowledgements
- This code extends [Mask2Former](https://github.com/facebookresearch/Mask2Former)
- The original baseline models are from the Open-set-M2F repository
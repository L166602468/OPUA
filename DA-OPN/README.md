# DA-OPN: Distribution-Aligned Object Placement Network
This repository provides a complete implementation of training and inference for the **Distribution-Aligned Object Placement Network (DA-OPN)**. It focuses on training a network capable of judging the authenticity of synthetic scene graphs and rapidly performing inference based on the trained model to output high-quality synthetic images.

DA-OPN is a network for evaluating the authenticity of synthetic scene graphs. It determines the rationality of synthetic results by comparing the feature distributions of synthetic graphs with an independent real-anomaly reference set (the 810-image anomalous test split of BDD-Anomaly, stored under the local directory alias `BDD100K_anomaly_train` and strictly disjoint from all evaluation benchmarks). Combining a feature extraction backbone with a distribution discriminator, this model effectively distinguishes between reasonable and unreasonable object placements in natural scenes. Under the default equal-temperature configuration (`temperature = teacher_temperature = 0.07`), `loss_contrast` evaluates to zero and contributes zero gradient, so Stage-1 alignment and candidate ranking are driven by the remaining five active losses (`loss_kl`, `loss_l2`, `loss_cov`, `loss_rank`, and `loss_sparse`).

## 📦 Installation
### Prerequisites
- **System**: Code is only tested on Linux
- **Hardware**: NVIDIA GPU with at least 8GB memory
- **Software**:
  - Conda recommended for dependency management
  - Python 3.6 or higher
  - PyTorch 1.8.0 or higher
  - torchvision 0.9.0 or higher

### Create Environment and Install Dependencies
```bash
conda env create --file=OA-OPN.yml
```

## 🤖 Pretrained Models
We provide the following pretrained models:

| Model | Description | Params | Download |
| --- | --- | --- | --- |
| OA-OPN | OoD Placement Network | 276M | [Download](https://drive.google.com/file/d/15BgUHj1LrbQmPdOpzyVuBL7gBgX_K0pL/view?usp=drive_link) |

## 📚 Data Preparation
### Required Datasets
| Dataset      | Purpose                                  | Format Requirements                          | Necessity |
|--------------|------------------------------------------|----------------------------------------------|-----------|
| Cityscapes   | Provide scene images and segmentation annotations | PNG (RGB images + labelIds annotations)      | ✅ Required |
| COCO         | Extract Cityscapes-disjoint OOD object images and masks | RGBA object images + single-channel grayscale masks | ✅ Required |
| BDD-Anomaly (local alias: `BDD100K_anomaly_train`) | Independent real anomaly reference (810 anomalous test-split images, disjoint from evaluation benchmarks) | PNG/JPG (RGB images) | ⚠️ Optional |

### Dataset Structure
```
data/
├── city_scape/
│   ├── images/
│   │   └── city_gt_fine/
│   │       ├── train/          # Training images
│   │       ├── val/            # Validation images (optional)
│   │       └── test/           # Test images (optional)
│   └── annotation/
│       └── city_gt_fine/
│           ├── train/          # Training annotations
│           ├── val/            # Validation annotations (optional)
│           └── test/           # Test annotations (optional)
├── coco/                       # Strictly Cityscapes-disjoint OOD categories
│   ├── 17_dog/
│   │   ├── objects/            # Object images (RGBA)
│   │   └── masks/              # Corresponding masks (grayscale)
│   ├── 28_umbrella/
│   │   ├── objects/
│   │   └── masks/
│   └── ... (other non-Cityscapes categories)
└── real_anomaly_ref/ (optional)
    └── BDD100K_anomaly_train/
        └── images/             # Independent real scene reference images
```

## 📚 Usage
### 🔧 Training Pipeline


#### Core Training Command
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

#### Key Parameter Explanations
| Parameter               | Description                                                                 | Default Value |
|-------------------------|-----------------------------------------------------------------------------|---------------|
| --train_discriminator   | Enable discriminator training (core single-stage parameter)                 | -             |
| --discriminator_epochs  | Number of training epochs                                                   | 50            |
| --discriminator_lr      | Learning rate                                                               | 1e-4          |
| --data_path             | Root directory of data (contains the three dataset folders above)           | Required      |
| --output_dir            | Directory to save model checkpoints and visualization results               | Required      |
| --batch_size            | Batch size (set to 1 if GPU memory is insufficient)                         | 16            |
| --num_samples_per_image | Number of candidate boxes sampled per background image                      | 10            |
| --device                | Training device (cuda or cpu)                                               | cuda          |
| --save_vis_freq         | Frequency of saving visualizations (per N batches)                          | 50            |

### 🚀 Inference Pipeline
#### Pre-Inference Preparation
- Ensure the discriminator model is trained
- Inference data must follow the same format as training data

#### Core Inference Command
```bash
python inference.py \
    --discriminator_checkpoint ./outputs/discriminator_final.pth \
    --data_path /path/to/your/data \
    --output_dir ./inference_results \
    --top_k 3 \
    --save_images \
    --device cuda
```

#### Inference Parameter Explanations
| Parameter               | Description                                                                 | Default Value |
|-------------------------|-----------------------------------------------------------------------------|---------------|
| --discriminator_checkpoint | Path to the trained discriminator model                                   | Required      |
| --data_path             | Root directory of data                                                      | Required      |
| --output_dir            | Directory to save inference results                                        | Required      |
| --split                 | Dataset split (train/val/test)                                              | val           |
| --num_samples_per_image | Number of candidate boxes per background image                              | 10            |
| --top_k                 | Output top K synthetic images with the highest scores                       | 3             |
| --save_images           | Whether to save synthetic images locally                                    | False         |
| --max_images            | Maximum number of images to process (-1 for all)                            | -1            |
| --device                | Inference device (cuda or cpu)                                              | cpu           |
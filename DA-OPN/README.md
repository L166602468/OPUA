# DA-OPN: Distribution-Aligned Object Placement Network
This repository provides a complete implementation of training and inference for the **Distribution-Aligned Object Placement Network (DA-OPN)**. It focuses on training a network capable of judging the authenticity of synthetic scene graphs and rapidly performing inference based on the trained model to output high-quality synthetic images.

DA-OPN is a network for evaluating the authenticity of synthetic scene graphs. It determines the rationality of synthetic results by comparing the feature distributions of synthetic graphs with real scene graphs (e.g., the Fishyscape dataset). Combining a feature extraction backbone with a distribution discriminator, this model effectively distinguishes between reasonable and unreasonable object placements in natural scenes.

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

| Model | Description | #Params | Download |
| --- | --- | --- | --- |
| OA-OPN | OoD Placement Network | 276M | [Download](https://drive.google.com/file/d/15BgUHj1LrbQmPdOpzyVuBL7gBgX_K0pL/view?usp=drive_link) |

## 📚 Data Preparation
### Required Datasets
| Dataset      | Purpose                                  | Format Requirements                          | Necessity |
|--------------|------------------------------------------|----------------------------------------------|-----------|
| Cityscapes   | Provide scene images and segmentation annotations | PNG (RGB images + labelIds annotations)      | ✅ Required |
| COCO         | Extract object images and masks          | RGBA object images + single-channel grayscale masks | ✅ Required |
| Fishyscapes  | Real scene reference (optimize discriminator training) | PNG/JPG (RGB images)                         | ⚠️ Optional |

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
├── coco/
│   ├── 1_person/
│   │   ├── objects/            # Person images (RGBA)
│   │   └── masks/              # Corresponding masks (grayscale)
│   ├── 2_bicycle/
│   │   ├── objects/
│   │   └── masks/
│   └── ... (other categories)
└── fishyscapes/ (optional)
    └── LostAndFound/
        └── original/           # Real scene images
```

## 🤖 Model Architecture
### Core Components
1. **ResNet50Backbone**
   - Feature extraction based on pretrained ResNet50
   - Includes convolutional layers, pooling layers, and projection layers
2. **DistributionDiscriminator**
   - Analyzes feature statistical properties (mean, variance, etc.)
   - Predicts authenticity scores via a multi-layer perceptron (MLP)
   - Outputs authenticity scores between 0 and 1
3. **RealismDiscriminator**
   - Combines ResNet50Backbone and DistributionDiscriminator
   - Supports dual functions of feature extraction and authenticity scoring

## 🔍 Loss Function
The DiscriminatorCriterion combines multiple loss components:
1. **Contrastive Loss (InfoNCE)**: Cross-entropy loss regulated by temperature parameter to enhance feature discriminability
2. **Distribution Alignment Loss**: Includes KL divergence and L2 loss to align synthetic feature distribution with real features
3. **Covariance Loss**: Matches the covariance structure of synthetic and real features
4. **Ranking Loss**: Listwise ranking supervision based on pseudo-quality scores
5. **Score Sparsity Loss**: Encourages more dispersed score distribution to improve discrimination

### Total Loss Function
```
loss_total = (
    contrast_weight * loss_contrast
    + kl_weight * loss_kl
    + l2_weight * loss_l2
    + cov_weight * loss_cov
    + rank_weight * loss_rank
    + score_sparsity_weight * loss_sparsity
)
```

## 📚 Usage
### 🔧 Training Pipeline
#### Pre-Training Configuration
- **Environment Requirements**: Python 3.x, PyTorch, torchvision, numpy, PIL, etc.
- **Install Dependencies**: `pip install -r requirements.txt` (supplement based on actual dependencies)

#### Core Training Command
```bash
python main.py \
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
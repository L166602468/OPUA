"""
Main training script
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
import util.misc as utils

# Import discriminator configurations
try:
    from configs.discriminator_improved import (
        get_discriminator_config,
        get_aggressive_config,
        get_conservative_config
    )
except ImportError:
    def get_discriminator_config():
        return {}
    def get_aggressive_config():
        return {}
    def get_conservative_config():
        return {}
from datasets.multi_dataset_loader import (
    build_cityscapes_dataset,
    build_real_anomaly_dataset,
    build_coco_object_dataset
)
from engine import (
    train_discriminator_one_epoch,
)
from models import build_discriminator_model
from util.synthetic_generator import SyntheticDataGenerator


def get_args_parser():
    parser = argparse.ArgumentParser('BOOTPLACE Two-Stage Training Script', add_help=False)

    # Stage 1: Discriminator training
    parser.add_argument('--train_discriminator', action='store_true', help='Train discriminator in stage 1')
    parser.add_argument('--discriminator_epochs', default=50, type=int, help='Epochs for discriminator training')
    parser.add_argument('--discriminator_lr', default=1e-4, type=float, help='Learning rate for discriminator')
    parser.add_argument('--discriminator_feature_dim', default=256, type=int, help='Feature dimension after projection')
    parser.add_argument('--discriminator_hidden_dim', default=128, type=int, help='Hidden dimension in discriminator head')
    parser.add_argument('--discriminator_temperature', default=0.07, type=float, help='Temperature for contrastive loss')
    parser.add_argument('--discriminator_teacher_temperature', default=0.07, type=float, help='Teacher temperature for soft targets')
    parser.add_argument('--discriminator_rank_temperature', default=0.05, type=float, help='Temperature for ranking loss (lower = more discriminative)')
    parser.add_argument('--discriminator_contrast_weight', default=2.0, type=float, help='Weight for contrastive loss')
    parser.add_argument('--discriminator_rank_weight', default=2.0, type=float, help='Weight for ranking loss')
    parser.add_argument('--discriminator_score_sparsity_weight', default=0.1, type=float, help='Weight for score sparsity loss')
    parser.add_argument('--discriminator_config', choices=['default', 'aggressive', 'conservative'], default='default', help='Preset configuration for discriminator')
    
        
    # Synthetic data generation
    parser.add_argument('--num_samples_per_image', default=10, type=int, help='Number of synthetic boxes per image')
    parser.add_argument('--min_box_size', default=32, type=int)
    parser.add_argument('--max_box_size', default=256, type=int)
    parser.add_argument('--save_vis_freq', default=10, type=int, help='Frequency to save visualizations (every N batches)')
    
    # Optimization parameters
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--lr_drop', default=200, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float)

    # Model parameters
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'))
    parser.add_argument('--enc_layers', default=6, type=int)
    parser.add_argument('--dec_layers', default=6, type=int)
    parser.add_argument('--dim_feedforward', default=2048, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num_queries', default=200, type=int)
    parser.add_argument('--pre_norm', action='store_true')

    # Loss parameters
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false')
    parser.add_argument('--set_cost_class', default=0, type=float)
    parser.add_argument('--set_cost_bbox', default=5, type=float)
    parser.add_argument('--set_cost_giou', default=2, type=float)
    parser.add_argument('--ce_loss_coef', default=0, type=float)
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--clip_loss_coef', default=1, type=float)
    parser.add_argument('--eos_coef', default=0.1, type=float)

    # Dataset parameters
    parser.add_argument('--dataset_file', default='Cityscapes', type=str)
    parser.add_argument('--data_path', required=True, type=str, help='Root path containing city_scape, coco, real_anomaly_ref folders')
    parser.add_argument('--cityscapes_root', type=str, help='Path to city_scape folder (default: data_path/city_scape)')
    parser.add_argument('--coco_root', type=str, help='Path to coco folder (default: data_path/coco)')
    parser.add_argument('--real_anomaly_root', type=str, help='Path to independent real anomaly reference folder (default: data_path/real_anomaly_ref)')
    parser.add_argument('--real_anomaly_subset', default='BDD100K_anomaly_train', type=str, help='Independent alignment reference subset (disjoint from evaluation benchmarks)')
    parser.add_argument('--reference_file_list', default=None, type=str, help='Optional file list of approved alignment reference images')
    parser.add_argument('--allow_cityscapes_overlap', action='store_true', help='Disable filtering of COCO categories overlapping with Cityscapes 19 classes (not recommended)')
    parser.add_argument('--device', default='cpu', type=str)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', type=str)
    parser.add_argument('--resume_discriminator', default='', type=str, help='Resume discriminator checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--output_dir', default='', type=str)
    parser.add_argument('--is_mask', action='store_true')
    parser.add_argument('--save_freq', default=20, type=int)

    return parser


def main(args):
    # Load discriminator configuration
    if hasattr(args, 'discriminator_config'):
        if args.discriminator_config == 'aggressive':
            config = get_aggressive_config()
        elif args.discriminator_config == 'conservative':
            config = get_conservative_config()
        else:
            config = get_discriminator_config()

        # Apply configuration to args
        for key, value in config.items():
            if not hasattr(args, key):
                setattr(args, key, value)

    device = torch.device(args.device)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration to file
    config_to_save = {k: v for k, v in vars(args).items() if k.startswith('discriminator_')}
    with open(output_dir / 'discriminator_config.json', 'w') as f:
        json.dump(config_to_save, f, indent=2)

    print("=== Discriminator Configuration ===")
    for key, value in config_to_save.items():
        print(f"{key}: {value}")
    print("=" * 35)

    # ==========Train Discriminator ==========
    if args.train_discriminator:
        print("=" * 50)
        print("Stage 1: Training Discriminator")
        print("=" * 50)
        
        # Build discriminator
        discriminator, discriminator_criterion = build_discriminator_model(args)
        discriminator.to(device)
        
        # Optimizer for discriminator
        discriminator_optimizer = torch.optim.AdamW(
            discriminator.parameters(),
            lr=args.discriminator_lr,
            weight_decay=args.weight_decay
        )
        discriminator_lr_scheduler = torch.optim.lr_scheduler.StepLR(
            discriminator_optimizer, args.lr_drop
        )
        
        # Dataset - Using Cityscapes dataset
        dataset_train = build_cityscapes_dataset('train', args)
        
        # Custom collate function to handle images and targets
        def cityscapes_collate_fn(batch):
            images = [item[0] for item in batch]
            targets = [item[1] for item in batch]
            # If image sizes are inconsistent, pad to the same size
            if len(images) > 0:
                max_h = max(img.shape[-2] if isinstance(img, torch.Tensor) else img.size[1] for img in images)
                max_w = max(img.shape[-1] if isinstance(img, torch.Tensor) else img.size[0] for img in images)
                padded_images = []
                for img in images:
                    if isinstance(img, torch.Tensor):
                        h, w = img.shape[-2:]
                        if h != max_h or w != max_w:
                            pad_h = max_h - h
                            pad_w = max_w - w
                            img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h))
                        padded_images.append(img)
                    else:
                        # PIL Image, need to convert to tensor first
                        from torchvision.transforms.functional import to_tensor
                        img = to_tensor(img)
                        h, w = img.shape[-2:]
                        if h != max_h or w != max_w:
                            pad_h = max_h - h
                            pad_w = max_w - w
                            img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h))
                        padded_images.append(img)
                return torch.stack(padded_images), targets
            return images, targets
        
        data_loader_train = DataLoader(
            dataset_train,
            batch_sampler=torch.utils.data.BatchSampler(
                torch.utils.data.RandomSampler(dataset_train),
                args.batch_size,
                drop_last=True
            ),
            collate_fn=cityscapes_collate_fn,
            num_workers=args.num_workers
        )
        
        # Independent real anomaly reference loader (for distribution alignment in discriminator training)
        fishyscape_loader = None
        try:
            real_anomaly_dataset = build_real_anomaly_dataset(args)
            # Use custom collate function to handle different image sizes
            def simple_collate_fn(batch):
                images = [item[0] for item in batch]
                targets = [item[1] for item in batch]
                # If image sizes are inconsistent, pad to the same size
                max_h = max(img.shape[-2] for img in images)
                max_w = max(img.shape[-1] for img in images)
                padded_images = []
                for img in images:
                    if img.shape[-2] != max_h or img.shape[-1] != max_w:
                        pad_h = max_h - img.shape[-2]
                        pad_w = max_w - img.shape[-1]
                        img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h))
                    padded_images.append(img)
                return torch.stack(padded_images), targets
            fishyscape_loader = DataLoader(
                real_anomaly_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=0,
                collate_fn=simple_collate_fn
            )
            print(f"Loaded independent real anomaly reference dataset with {len(real_anomaly_dataset)} images")
        except Exception as e:
            print(f"Warning: Failed to load real anomaly reference dataset: {e}")
        
        # COCO object dataset (for synthetic data generation)
        coco_object_dataset = None
        try:
            coco_object_dataset = build_coco_object_dataset(args)
            print("Loaded COCO object dataset")
        except Exception as e:
            print(f"Warning: Failed to load COCO object dataset: {e}")
            print("Synthetic data generator will use placeholder objects.")
        
        # Synthetic data generator
        synthetic_generator = SyntheticDataGenerator(
            coco_dataset=None,  
            num_samples_per_image=args.num_samples_per_image,
            min_box_size=args.min_box_size,
            max_box_size=args.max_box_size
        )
        
        # Train discriminator
        start_time = time.time()
        for epoch in range(args.discriminator_epochs):
            train_stats = train_discriminator_one_epoch(
                discriminator, discriminator_criterion, data_loader_train,
                discriminator_optimizer, device, epoch, synthetic_generator,
                coco_object_dataset=coco_object_dataset,
                fishyscape_loader=fishyscape_loader,
                max_norm=args.clip_max_norm,
                output_dir=args.output_dir,
                save_vis_freq=getattr(args, 'save_vis_freq', 50),
                top_k=getattr(args, 'discriminator_top_k', 5),
                bottom_k=getattr(args, 'discriminator_bottom_k', 5)
            )
            discriminator_lr_scheduler.step()
            
            # Save checkpoint
            if args.output_dir:
                checkpoint_path = output_dir / f'discriminator_checkpoint_epoch{epoch:04}.pth'
                utils.save_on_master({
                    'discriminator': discriminator.state_dict(),
                    'optimizer': discriminator_optimizer.state_dict(),
                    'lr_scheduler': discriminator_lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }, checkpoint_path)
        
        # Save final discriminator
        final_discriminator_path = output_dir / 'discriminator_final.pth'
        utils.save_on_master({
            'discriminator': discriminator.state_dict(),
            'args': args,
        }, final_discriminator_path)
        
        print(f"Discriminator training completed. Saved to {final_discriminator_path}")
  

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Discriminator Training', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
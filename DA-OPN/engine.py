"""
Training Engine
"""

import math
import random
import json
from typing import Iterable, Optional, Tuple, Dict, Any, List
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
import torch.nn.functional as F
import cv2
from tqdm import tqdm

import util.misc as utils
from util.synthetic_generator import SyntheticDataGenerator
from datasets.multi_dataset_loader import build_coco_object_dataset
from util.visualize_training import (
    save_synthetic_images,
    save_synthetic_images_with_boxes,
    save_synthetic_generation_process,
    save_discriminator_features,
    save_discriminator_features_with_filenames,
    save_best_worst_feature_maps
)
from util.saving_utils import save_synthetic_data_improved


def train_discriminator_one_epoch(
    discriminator: nn.Module,
    discriminator_criterion: nn.Module,
    data_loader: Iterable,
    optimizer: Optimizer,
    device: torch.device,
    epoch: int,
    synthetic_generator: SyntheticDataGenerator,
    coco_object_dataset=None,
    fishyscape_loader: Optional[Iterable] = None,
    max_norm: float = 0.0,
    output_dir: Optional[str] = None,
    save_vis_freq: int = 50,
    top_k: int = 5,
    bottom_k: int = 5,
) -> Dict[str, float]:
    """
    Training for the Placement Realism Scorer

    Core Logic:
        1. Randomly sample multiple candidate boxes for each background image
        2. For each box, randomly extract an object from COCO and paste it to get multiple synthetic images
        3. Discriminator scores each synthetic image individually
        4. Loss = feature comparison + distribution alignment (KL+L2) + listwise ranking loss
        5. Record scores for each background and its candidate boxes, output as JSON
    """
    discriminator.train()
    discriminator_criterion.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))

    header = f'Epoch {epoch}: Discriminator Training'
    batch_idx = 0
    
    # Ensure output_dir is a Path object
    if output_dir:
        from pathlib import Path
        output_dir = Path(output_dir)
    
    # Collect all synthetic image scores and box-object pairs (for outputting top-k and bottom-k)
    all_synthetic_pairs = []  # Collect all global candidates (for top/bottom statistics)
    placement_logs = []       # Save all candidate box scores for each background
    
    # Prepare Fishyscape real image features (if provided)
    real_features_list = []
    if fishyscape_loader is not None:
        discriminator.eval()
        with torch.no_grad():
            for batch in fishyscape_loader:
                if isinstance(batch, (list, tuple)):
                    real_images = batch[0]
                else:
                    real_images = batch
                
                if hasattr(real_images, 'tensors'):
                    real_images = real_images.tensors
                real_images = real_images.to(device)
                
                real_features, _ = discriminator(real_images)
                real_features_list.append(real_features)
        discriminator.train()
        if len(real_features_list) > 0:
            real_features_pool = torch.cat(real_features_list, dim=0)
        else:
            real_features_pool = None
    else:
        real_features_pool = None

    # Create progress bar
    data_loader_with_progress = tqdm(data_loader, desc=header, leave=False)

    for batch in data_loader_with_progress:
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            samples, targets = batch
        else:
            samples = batch
            targets = []
            if isinstance(samples, (list, tuple)) and len(samples) == 2:
                # If the return is (image, patches), only take the image
                samples = samples[0]
            
        if hasattr(samples, 'tensors'):
            samples_tensor = samples.tensors
        else:
            samples_tensor = samples
        
        samples_tensor = samples_tensor.to(device)
        B = samples_tensor.size(0)
        
        scene_images_uint8 = []
        background_ids = []
        per_image_candidate_indices: List[List[int]] = []
        candidate_entries: List[Dict[str, Any]] = []
        
        for i in range(B):
            # Extract image from samples (need to unnormalize)
            if hasattr(samples, 'tensors'):
                scene_img_tensor = samples.tensors[i]
                scene_img = scene_img_tensor.cpu().numpy()
            else:
                scene_img_tensor = samples[i]
                scene_img = scene_img_tensor.cpu().numpy()
            
            # Check if the image is normalized (normalization parameters: mean=[0.440, 0.440, 0.440], std=[0.320, 0.319, 0.318])
            # Normalized values may be negative or exceed the [0,1] range
            is_normalized = scene_img.min() < -0.5 or (scene_img.max() > 2.0 and scene_img.min() < 0)
            
            if is_normalized:
                # Unnormalize (in CHW format)
                mean = np.array([0.440, 0.440, 0.440]).reshape(3, 1, 1)
                std = np.array([0.320, 0.319, 0.318]).reshape(3, 1, 1)
                scene_img = scene_img * std + mean
            
            if len(scene_img.shape) == 3 and scene_img.shape[0] == 3:
                scene_img = scene_img.transpose(1, 2, 0)
            
            # Ensure image values are in [0, 255] range and convert to uint8
            scene_img = np.clip(scene_img, 0, 1)
            scene_img = (scene_img * 255.0).astype(np.uint8)
            
            scene_images_uint8.append(scene_img)
            if isinstance(targets, list) and i < len(targets):
                colormap = targets[i].get('colormap', None)
                if isinstance(colormap, torch.Tensor):
                    colormap = colormap.cpu().numpy()
            else:
                colormap = None
            
            background_id = str(targets[i].get('image_id', f'{batch_idx}_{i}')) if isinstance(targets, list) and i < len(targets) else f'{batch_idx}_{i}'
            background_ids.append(background_id)
            
            try:
                boxes = synthetic_generator.sample_boxes_from_colormap(scene_img, colormap)
            except Exception as e:
                print(f"Warning: Failed to sample boxes for sample {i}: {e}")
                boxes = []

            if len(boxes) > 0:
                # First select an object, then place this object in all boxes
                try:
                    # Select an object (randomly)
                    from datasets.multi_dataset_loader import COCOObjectDataset
                    if coco_object_dataset is not None and len(coco_object_dataset.category_ids) > 0:
                        # Randomly select a category
                        category_id = random.choice(coco_object_dataset.category_ids)
                        # Get object image and mask
                        object_img, object_mask, obj_meta = synthetic_generator.extract_object_from_coco_dataset(
                            coco_object_dataset, category_id, return_info=True
                        )

                        # Synthesize the same object for each box
                        image_start_idx = len(candidate_entries)
                        for box_idx, box in enumerate(boxes):
                            try:
                                # Place the same object in different boxes
                                synthetic_data = synthetic_generator.generate_single_object_synthetic_image_with_provided_object(
                                    scene_img, box, object_img, object_mask, category_id, obj_meta
                                )
                                composite_img = synthetic_data['composite_image']
                                composite_tensor = torch.from_numpy(composite_img).permute(2, 0, 1).float() / 255.0

                                # Get object filename
                                object_filename = Path(obj_meta['object_path']).name if obj_meta and 'object_path' in obj_meta else f'obj_cat{category_id}'

                                candidate_entries.append({
                                    'tensor': composite_tensor,
                                    'composite_image': composite_img,
                                    'composite_mask': synthetic_data.get('composite_mask'),
                                    'box': synthetic_data['box'],
                                    'background_index': i,
                                    'category_id': category_id,
                                    'object_filename': object_filename,
                                    'object_path': obj_meta.get('object_path', '') if obj_meta else ''
                                })
                            except Exception as e:
                                print(f"Warning: Failed to generate synthetic image for box {box_idx}: {e}")
                                import traceback
                                traceback.print_exc()
                                continue

                        image_end_idx = len(candidate_entries)
                        per_image_candidate_indices.append(list(range(image_start_idx, image_end_idx)))

                    else:
                        print(f"Warning: No COCO objects available for sample {i}")
                        per_image_candidate_indices.append([])

                except Exception as e:
                    print(f"Warning: Failed to process object for sample {i}: {e}")
                    per_image_candidate_indices.append([])
            else:
                per_image_candidate_indices.append([])
        
        total_candidates = len(candidate_entries)
        if total_candidates == 0:
            for img_idx, bg_id in enumerate(background_ids):
                placement_logs.append({
                    'background_image_id': bg_id,
                    'batch_idx': int(batch_idx),
                    'scene_index': int(img_idx),
                    'placements': []
                })
            batch_idx += 1
            continue
        
        synthetic_tensor = torch.stack([entry['tensor'] for entry in candidate_entries]).to(device)
        synthetic_features, synthetic_scores = discriminator(synthetic_tensor)
        synthetic_scores = synthetic_scores.view(-1)
        
        if real_features_pool is not None and real_features_pool.size(0) > 0:
            real_pool = real_features_pool
        else:
            with torch.no_grad():
                real_pool, _ = discriminator(samples_tensor)
        real_pool = real_pool.detach()
        
        pool_size = real_pool.size(0)
        if pool_size >= total_candidates:
            if pool_size == total_candidates:
                real_features_batch = real_pool
            else:
                indices = torch.randperm(pool_size, device=device)[:total_candidates]
                real_features_batch = real_pool[indices]
        else:
            indices = torch.randint(0, pool_size, (total_candidates,), device=device)
            real_features_batch = real_pool[indices]
        
        loss_dict = discriminator_criterion(
            synthetic_features,
            real_features_batch,
            synthetic_scores,
            group_indices=per_image_candidate_indices,
        )
        
        with torch.no_grad():
            per_image_scores_tensor = torch.zeros(B, device=device)
            synthetic_images_primary = []
            all_sampled_boxes_list = []
            
            for img_idx, idx_list in enumerate(per_image_candidate_indices):
                boxes = []
                box_scores = []
                object_filenames = []
                for global_idx in idx_list:
                    entry = candidate_entries[global_idx]
                    boxes.append(tuple(int(x) for x in entry['box']))
                    score_value = float(synthetic_scores[global_idx].item())
                    box_scores.append(score_value)
                    object_filenames.append(entry.get('object_filename'))
                if len(box_scores) > 0:
                    best_local_idx = int(np.argmax(box_scores))
                    best_global_idx = idx_list[best_local_idx]
                    per_image_scores_tensor[img_idx] = synthetic_scores[best_global_idx]
                    synthetic_images_primary.append(candidate_entries[best_global_idx]['composite_image'])
                    sorted_indices = list(np.argsort(box_scores)[::-1])
                    top_indices = sorted_indices[:min(top_k, len(sorted_indices))]
                    bottom_indices = sorted_indices[-min(bottom_k, len(sorted_indices)):]
                    selected_box = boxes[best_local_idx]
                    selected_score = box_scores[best_local_idx]
                else:
                    best_local_idx = -1
                    selected_box = None
                    selected_score = 0.0
                    top_indices = []
                    bottom_indices = []
                    synthetic_images_primary.append(scene_images_uint8[img_idx])
                    per_image_scores_tensor[img_idx] = 0.0
                
                all_sampled_boxes_list.append({
                    'all_boxes': boxes,
                    'box_scores': box_scores,
                    'selected_box': selected_box,
                    'selected_box_idx': best_local_idx,
                    'selected_box_score': selected_score,
                    'top_k_indices': top_indices,
                    'bottom_k_indices': bottom_indices,
                    'object_filenames': object_filenames
                })
            
            discriminator_scores_vis = per_image_scores_tensor.detach()
            
            for global_idx, entry in enumerate(candidate_entries):
                bg_idx = entry['background_index']
                all_synthetic_pairs.append({
                    'score': float(synthetic_scores[global_idx].item()),
                    'box': tuple(int(x) for x in entry['box']),
                    'category_id': int(entry.get('category_id', -1)),
                    'background_image_id': background_ids[bg_idx],
                    'object_filename': entry.get('object_filename'),
                    'object_path': entry.get('object_path'),
                    'batch_idx': int(batch_idx),
                    'sample_idx': int(bg_idx)
                })
            
            for img_idx, idx_list in enumerate(per_image_candidate_indices):
                placements = []
                for global_idx in idx_list:
                    entry = candidate_entries[global_idx]
                    placements.append({
                        'box': [int(x) for x in entry['box']],
                        'score': float(synthetic_scores[global_idx].item()),
                        'category_id': int(entry.get('category_id', -1)),
                        'object_filename': entry.get('object_filename'),
                        'object_path': entry.get('object_path')
                    })
                placement_logs.append({
                    'background_image_id': background_ids[img_idx],
                    'batch_idx': int(batch_idx),
                    'scene_index': int(img_idx),
                    'placements': placements
                })

        # ===== Save detailed synthetic data information =====
        if output_dir and len(candidate_entries) > 0:
            saved_count = save_synthetic_data_improved(
                candidate_entries=candidate_entries,
                background_ids=background_ids,
                synthetic_scores=synthetic_scores,
                output_dir=output_dir,
                batch_idx=batch_idx,
                epoch=epoch
            )
            print(f"[DEBUG] Batch {batch_idx}: Saved {saved_count} synthetic data entries")

        loss = loss_dict['loss_total']

        # ===== Add score distribution monitoring =====
        if len(synthetic_scores) > 0:
            score_stats = {
                'score_mean': float(synthetic_scores.mean().item()),
                'score_std': float(synthetic_scores.std().item()),
                'score_min': float(synthetic_scores.min().item()),
                'score_max': float(synthetic_scores.max().item()),
                'score_range': float(synthetic_scores.max().item() - synthetic_scores.min().item()),
                'total_candidates': len(synthetic_scores)
            }

            # Calculate variance of scores within each background image
            group_score_vars = []
            for idx_list in per_image_candidate_indices:
                if len(idx_list) > 1:
                    group_scores = synthetic_scores[idx_list]
                    group_var = float(group_scores.var().item())
                    group_score_vars.append(group_var)

            if group_score_vars:
                score_stats.update({
                    'avg_group_variance': float(np.mean(group_score_vars)),
                    'max_group_variance': float(np.max(group_score_vars)),
                    'min_group_variance': float(np.min(group_score_vars))
                })

            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx}: Score μ={score_stats['score_mean']:.3f}±{score_stats['score_std']:.3f}, "
                      f"Range=[{score_stats['score_min']:.3f}, {score_stats['score_max']:.3f}]")
        else:
            score_stats = {}

        if not math.isfinite(loss.item()):
            raise ValueError(f"Loss is {loss.item()}, stopping training")
        
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if max_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm)

        optimizer.step()

        # Update progress bar postfix
        if batch_idx % 10 == 0:  # Update progress bar info every 10 batches
            data_loader_with_progress.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
            })

        # ===== Visualization saving (only executed every save_vis_freq batches) =====
        if output_dir and batch_idx % save_vis_freq == 0:
            try:
                real_images_list = []
                for i in range(min(B, 4)):
                    if hasattr(samples, 'tensors'):
                        real_img = samples.tensors[i].cpu().numpy()
                    else:
                        real_img = samples[i].cpu().numpy()
                    # If the tensor is normalized, unnormalize it
                    real_images_list.append(real_img)

                discriminator_scores_vis_np = discriminator_scores_vis[:min(B, 4)].cpu().numpy()

                save_synthetic_images(
                    [img for img in synthetic_images_primary[:min(B, 4)]],
                    real_images_list,
                    discriminator_scores_vis_np,
                    output_dir,
                    epoch,
                    batch_idx,
                    max_images=4
                )

                save_synthetic_images_with_boxes(
                    [img for img in synthetic_images_primary[:min(B, 4)]],
                    real_images_list,
                    discriminator_scores_vis_np,
                    output_dir,
                    epoch,
                    batch_idx,
                    all_sampled_boxes=all_sampled_boxes_list[:min(B, 4)] if len(all_sampled_boxes_list) > 0 else None,
                    max_images=4,
                    show_all_boxes=True
                )

                if len(synthetic_features) > 0 and len(real_features_batch) > 0:
                    save_discriminator_features(
                        synthetic_features[:4],
                        real_features_batch[:4],
                        output_dir,
                        epoch,
                        batch_idx
                    )

                if len(candidate_entries) > 0:
                    try:
                        first_scene_img = None
                        if hasattr(samples, 'tensors'):
                            first_scene_img = samples.tensors[0].cpu().numpy().transpose(1, 2, 0)
                        else:
                            first_scene_img = samples[0].cpu().numpy().transpose(1, 2, 0)

                        if first_scene_img.max() <= 1.0:
                            first_scene_img = (first_scene_img * 255).astype(np.uint8)
                        else:
                            first_scene_img = first_scene_img.astype(np.uint8)

                        object_images_list = []
                        first_indices = per_image_candidate_indices[0] if len(per_image_candidate_indices) > 0 else []
                        if len(first_indices) > 0:
                            best_idx = first_indices[0]
                            object_images_list.append(candidate_entries[best_idx]['composite_image'])

                        save_synthetic_generation_process(
                            first_scene_img,
                            [candidate_entries[idx]['box'] for idx in first_indices],
                            object_images_list,
                            synthetic_images_primary[0] if len(synthetic_images_primary) > 0 else first_scene_img,
                            output_dir,
                            epoch,
                            batch_idx,
                            0
                        )
                    except Exception as e:
                        print(f"Warning: Failed to save synthetic generation process: {e}")
                        import traceback
                        traceback.print_exc()

            except Exception as e:
                print(f"Error during visualization: {e}")
                import traceback
                traceback.print_exc()

        # ===== Save feature maps of Fishyscape and synthetic images (saved every batch) =====
        if output_dir and len(candidate_entries) > 0:
            try:
                print(f"[DEBUG] Batch {batch_idx}: Starting feature map saving...")

                # Prepare image lists - reprocess to ensure correct format
                real_images_for_features = []
                synthetic_images_for_features = []

                # Process real images (extracted from samples)
                for i in range(min(B, 4)):
                    if hasattr(samples, 'tensors'):
                        img_tensor = samples.tensors[i]
                    else:
                        img_tensor = samples[i]

                    # Convert to correct format [H, W, 3]
                    if isinstance(img_tensor, torch.Tensor):
                        img_np = img_tensor.cpu().numpy()
                        if img_np.ndim == 3 and img_np.shape[0] == 3:  # [3, H, W]
                            img_np = img_np.transpose(1, 2, 0)  # [H, W, 3]
                        elif img_np.ndim == 4:  # [1, 3, H, W]
                            img_np = img_np[0].transpose(1, 2, 0)  # [H, W, 3]
                    else:
                        img_np = img_tensor

                    # Ensure 3-channel image
                    if img_np.ndim == 2:  # Convert grayscale to RGB
                        img_np = np.stack([img_np] * 3, axis=2)
                    elif img_np.shape[2] == 4:  # Convert RGBA to RGB
                        img_np = img_np[:, :, :3]

                    real_images_for_features.append(img_np)

                # Process synthetic images
                for i in range(min(len(synthetic_images_primary), 4)):
                    img = synthetic_images_primary[i]
                    if isinstance(img, torch.Tensor):
                        img_np = img.cpu().numpy()
                        if img_np.ndim == 3 and img_np.shape[0] == 3:  # [3, H, W]
                            img_np = img_np.transpose(1, 2, 0)  # [H, W, 3]
                        elif img_np.ndim == 4:  # [1, 3, H, W]
                            img_np = img_np[0].transpose(1, 2, 0)  # [H, W, 3]
                    else:
                        img_np = img

                    # Ensure 3-channel image
                    if img_np.ndim == 2:  # Convert grayscale to RGB
                        img_np = np.stack([img_np] * 3, axis=2)
                    elif img_np.shape[2] == 4:  # Convert RGBA to RGB
                        img_np = img_np[:, :, :3]

                    synthetic_images_for_features.append(img_np)

                # Prepare filename lists
                real_filenames = []
                if fishyscape_loader is not None and hasattr(fishyscape_loader.dataset, 'image_ids'):
                    # Get filenames from Fishyscape dataset
                    for i in range(min(len(fishyscape_loader.dataset.image_ids), 4)):
                        image_id = fishyscape_loader.dataset.image_ids[i]
                        if hasattr(fishyscape_loader.dataset, 'get_image_filename'):
                            filename = fishyscape_loader.dataset.get_image_filename(image_id)
                            real_filenames.append(filename if filename else f"fishyscape_{image_id}")
                        else:
                            real_filenames.append(f"fishyscape_{image_id}")
                else:
                    # If filenames cannot be obtained, use default names
                    real_filenames = [f"fishyscape_{i}" for i in range(len(real_images_for_features))]

                synthetic_filenames = []
                if len(candidate_entries) > 0:
                    for i in range(min(len(candidate_entries), 4)):
                        entry = candidate_entries[i]
                        # Get filenames from synthetic data
                        filename = entry.get('object_filename', f'synthetic_{i}')
                        if filename:
                            # Construct filename for synthetic image
                            bg_id = entry.get('background_index', 0)
                            synthetic_filenames.append(f"synthetic_bg{bg_id}_obj{filename}")
                        else:
                            synthetic_filenames.append(f"synthetic_{i}")
                else:
                    synthetic_filenames = [f"synthetic_{i}" for i in range(len(synthetic_images_for_features))]

                # Save feature maps of all real and synthetic images
                if len(real_images_for_features) > 0 and len(synthetic_images_for_features) > 0:
                    save_discriminator_features_with_filenames(
                        discriminator,
                        real_images_for_features,
                        synthetic_images_for_features,
                        real_filenames,
                        synthetic_filenames,
                        output_dir,
                        epoch,
                        batch_idx,
                        feature_layer='layer4'
                    )
                    print(f"[DEBUG] Saved all features for {len(real_images_for_features)} real and {len(synthetic_images_for_features)} synthetic images")

                # Save best and worst synthetic image feature maps
                if len(synthetic_images_for_features) > 0 and len(synthetic_scores) > 0:
                    # Get scores of synthetic images
                    synthetic_scores_list = []
                    for i in range(min(len(synthetic_images_for_features), len(candidate_entries))):
                        # Find corresponding synthetic image
                        best_idx_idx = -1
                        for j, idx_list in enumerate(per_image_candidate_indices):
                            if len(idx_list) > 0 and i < len(idx_list):
                                best_idx_idx = j
                                break

                        if best_idx_idx >= 0 and best_idx_idx < len(synthetic_scores):
                            synthetic_scores_list.append(synthetic_scores[best_idx_idx])
                        else:
                            synthetic_scores_list.append(torch.tensor(0.0))

                    if len(synthetic_scores_list) > 0:
                        synthetic_scores_tensor = torch.stack(synthetic_scores_list)
                        save_best_worst_feature_maps(
                            discriminator,
                            real_images_for_features,
                            synthetic_images_for_features,
                            synthetic_scores_tensor,
                            synthetic_filenames,
                            output_dir,
                            epoch,
                            batch_idx,
                            feature_layer='layer4',
                            num_to_save=2
                        )
                        print(f"[DEBUG] Saved best/worst features with scores: {synthetic_scores_tensor[:4].detach().cpu().numpy()}")

            except Exception as e:
                print(f"Error during feature map saving: {e}")
                import traceback
                traceback.print_exc()
        
        batch_idx += 1
        
        # Update metric logger
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        metric_logger.update(loss=loss.item(), **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    
    if len(all_synthetic_pairs) > 0:
        sorted_pairs = sorted(all_synthetic_pairs, key=lambda x: x['score'], reverse=True)
        k = 10
        top_k_pairs = sorted_pairs[:k]
        bottom_k_pairs = sorted_pairs[-k:] if len(sorted_pairs) >= k else sorted_pairs

        # Simplify statistics
        if len(top_k_pairs) > 0:
            top_score_avg = np.mean([pair['score'] for pair in top_k_pairs])
            bottom_score_avg = np.mean([pair['score'] for pair in bottom_k_pairs])
            print(f"Epoch {epoch}: Top-{k} avg_score={top_score_avg:.4f}, Bottom-{k} avg_score={bottom_score_avg:.4f}")

        if output_dir:
            results_dir = output_dir / 'discriminator_results' / f'epoch_{epoch:04d}'
            results_dir.mkdir(parents=True, exist_ok=True)
            
            results = {
                'top_k': [
                    {
                        'score': float(pair['score']),
                        'box': tuple(int(x) for x in pair['box']) if isinstance(pair['box'], (tuple, list)) else pair['box'],
                        'category_id': int(pair['category_id']) if pair['category_id'] is not None else -1,
                        'background_image_id': pair.get('background_image_id'),
                        'object_filename': pair.get('object_filename'),
                        'object_path': pair.get('object_path'),
                        'batch_idx': int(pair['batch_idx']),
                        'sample_idx': int(pair['sample_idx'])
                    }
                    for pair in top_k_pairs
                ],
                'bottom_k': [
                    {
                        'score': float(pair['score']),
                        'box': tuple(int(x) for x in pair['box']) if isinstance(pair['box'], (tuple, list)) else pair['box'],
                        'category_id': int(pair['category_id']) if pair['category_id'] is not None else -1,
                        'background_image_id': pair.get('background_image_id'),
                        'object_filename': pair.get('object_filename'),
                        'object_path': pair.get('object_path'),
                        'batch_idx': int(pair['batch_idx']),
                        'sample_idx': int(pair['sample_idx'])
                    }
                    for pair in bottom_k_pairs
                ],
                'all_scores': [float(pair['score']) for pair in sorted_pairs]
            }
            
            with open(results_dir / 'top_bottom_k_pairs.json', 'w') as f:
                json.dump(results, f, indent=2)

    if output_dir and len(placement_logs) > 0:
        results_dir = output_dir / 'discriminator_results' / f'epoch_{epoch:04d}'
        results_dir.mkdir(parents=True, exist_ok=True)
        placements_path = results_dir / 'placements.json'
        with open(placements_path, 'w') as f:
            json.dump({
                'epoch': int(epoch),
                'placements': placement_logs
            }, f, indent=2)
    
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
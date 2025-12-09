"""
Saving utility functions
Used to save synthesized images, masks, and JSON data
Organizes data by "object-background pairs"
"""

import json
import numpy as np
import torch
import cv2
from pathlib import Path
from typing import List, Dict, Any, Optional


def save_synthetic_data_improved(
    candidate_entries: List[Dict[str, Any]],
    background_ids: List[str],
    synthetic_scores: torch.Tensor,
    output_dir: str,
    batch_idx: int,
    epoch: int
) -> int:
    """
    Synthetic data saving function
    Organizes data by "object-background pairs", each pair saves a JSON file containing all sampled box positions and scores

    Args:
        candidate_entries: List of candidate entries
        background_ids: List of background image IDs
        synthetic_scores: Tensor of synthetic scores
        output_dir: Output directory
        batch_idx: Batch index
        epoch: Epoch index
    Returns:
        saved_count: Number of saved entries
    """
    if len(candidate_entries) == 0:
        return 0

    try:
        # Create save directories
        output_path = Path(output_dir)
        synthetic_images_dir = output_path / 'synthetic_images'
        synthetic_masks_dir = output_path / 'synthetic_masks'
        synthetic_json_dir = output_path / 'synthetic_json'

        synthetic_images_dir.mkdir(parents=True, exist_ok=True)
        synthetic_masks_dir.mkdir(parents=True, exist_ok=True)
        synthetic_json_dir.mkdir(parents=True, exist_ok=True)

        # Organize data by "object-background pairs"
        object_background_pairs = {}
        saved_count = 0

        # Collect all sampled box data for each object-background pair
        for global_idx, entry in enumerate(candidate_entries):
            bg_idx = entry['background_index']
            bg_filename = background_ids[bg_idx] if bg_idx < len(background_ids) else f"bg_{bg_idx}"
            object_filename = entry.get('object_filename', f'obj_{global_idx}')

            # Create a unique object-background pair identifier
            pair_key = f"{bg_filename}_{object_filename}"

            if pair_key not in object_background_pairs:
                object_background_pairs[pair_key] = {
                    'background_filename': str(bg_filename),
                    'object_filename': str(object_filename),
                    'object_path': entry.get('object_path', ''),
                    'category_id': int(entry.get('category_id', -1)),
                    'background_index': int(bg_idx),
                    'batch_idx': int(batch_idx),
                    'epoch': int(epoch),
                    'sampled_boxes': [],
                    'total_score': 0.0,
                    'num_candidates': 0,
                    'best_score': -1.0,
                    'best_box_idx': -1
                }

            # Add current box and score information
            box_info = {
                'global_index': int(global_idx),
                'box': [int(x) for x in entry['box']],
                'score': float(synthetic_scores[global_idx].item()),
                'has_image': 'composite_image' in entry,
                'has_mask': 'composite_mask' in entry
            }

            # Update statistics
            pair_data = object_background_pairs[pair_key]
            pair_data['sampled_boxes'].append(box_info)
            pair_data['total_score'] += box_info['score']
            pair_data['num_candidates'] += 1

            # Record best score and corresponding box
            if box_info['score'] > pair_data['best_score']:
                pair_data['best_score'] = box_info['score']
                pair_data['best_box_idx'] = len(pair_data['sampled_boxes']) - 1

        # Save JSON files and corresponding images for each object-background pair
        for pair_key, pair_data in object_background_pairs.items():
            try:
                # Calculate statistics
                if len(pair_data['sampled_boxes']) > 0:
                    scores = [box['score'] for box in pair_data['sampled_boxes']]
                    pair_data['average_score'] = float(np.mean(scores))
                    pair_data['score_std'] = float(np.std(scores))
                    pair_data['score_min'] = float(np.min(scores))
                    pair_data['score_max'] = float(np.max(scores))

                    # Sort by score
                    sorted_boxes = sorted(pair_data['sampled_boxes'], key=lambda x: x['score'], reverse=True)
                    pair_data['top_3_boxes'] = sorted_boxes[:3]
                    pair_data['bottom_3_boxes'] = sorted_boxes[-3:]

                    # Add best box information
                    pair_data['best_box'] = pair_data['sampled_boxes'][pair_data['best_box_idx']]['box']
                    pair_data['best_score'] = pair_data['sampled_boxes'][pair_data['best_box_idx']]['score']
                else:
                    pair_data['average_score'] = 0.0
                    pair_data['score_std'] = 0.0
                    pair_data['score_min'] = 0.0
                    pair_data['score_max'] = 0.0
                    pair_data['top_3_boxes'] = []
                    pair_data['bottom_3_boxes'] = []
                    pair_data['best_box'] = []
                    pair_data['best_score'] = 0.0

                # Clean filenames and create JSON filename
                bg_name = Path(pair_data['background_filename']).stem
                obj_name = Path(pair_data['object_filename']).stem
                json_filename = f"{bg_name}_{obj_name}_batch{batch_idx:04d}_epoch{epoch:04d}.json"

                # Save JSON file
                json_path = synthetic_json_dir / json_filename
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(pair_data, f, indent=2, ensure_ascii=False)

                # Only save the best and worst composite images and masks
                if len(pair_data['sampled_boxes']) > 0:
                    # Find the indices of the best and worst
                    scores = [box_info['score'] for box_info in pair_data['sampled_boxes']]
                    best_idx = int(np.argmax(scores))
                    worst_idx = int(np.argmin(scores))

                    # Save the best and worst images
                    for rank, box_idx in enumerate([best_idx, worst_idx]):
                        box_info = pair_data['sampled_boxes'][box_idx]
                        global_idx = box_info['global_index']
                        entry = candidate_entries[global_idx]

                        rank_name = "best" if rank == 0 else "worst"
                        pair_id = f"{bg_name}_{obj_name}_{rank_name}_{global_idx:04d}"

                        # Save composite image
                        if 'composite_image' in entry and box_info['has_image']:
                            try:
                                composite_img = entry['composite_image']

                                if isinstance(composite_img, torch.Tensor):
                                    composite_img = composite_img.cpu().numpy()

                                if len(composite_img.shape) == 3 and composite_img.shape[0] == 3:
                                    # CHW -> HWC
                                    composite_img = composite_img.transpose(1, 2, 0)

                                if composite_img.dtype != np.uint8:
                                    if composite_img.max() <= 1.0:
                                        composite_img = (composite_img * 255).astype(np.uint8)
                                    else:
                                        composite_img = np.clip(composite_img, 0, 255).astype(np.uint8)

                                if len(composite_img.shape) == 2:
                                    composite_img = np.stack([composite_img] * 3, axis=-1)
                                elif len(composite_img.shape) == 3 and composite_img.shape[2] > 3:
                                    composite_img = composite_img[:, :, :3]

                                # Save composite image
                                img_path = synthetic_images_dir / f"{pair_id}.jpg"
                                cv2.imwrite(str(img_path), cv2.cvtColor(composite_img, cv2.COLOR_RGB2BGR))

                            except Exception as e:
                                print(f"Warning: Failed to save {rank_name} image {pair_id}: {e}")

                        # Save composite mask
                        if 'composite_mask' in entry and box_info['has_mask']:
                            try:
                                composite_mask = entry['composite_mask']

                                if isinstance(composite_mask, torch.Tensor):
                                    composite_mask = composite_mask.cpu().numpy()

                                # Ensure the mask is binary: object white (255), background black (0)
                                if composite_mask.max() <= 1.0:
                                    composite_mask = (composite_mask > 0.5).astype(np.uint8) * 255
                                else:
                                    composite_mask = (composite_mask > 128).astype(np.uint8) * 255

                                # Ensure the mask is 2D
                                if len(composite_mask.shape) == 3:
                                    composite_mask = composite_mask[:, :, 0]

                                # Save mask
                                mask_path = synthetic_masks_dir / f"{pair_id}.png"
                                cv2.imwrite(str(mask_path), composite_mask)

                            except Exception as e:
                                print(f"Warning: Failed to save {rank_name} mask {pair_id}: {e}")

                    saved_count += 2

            except Exception as e:
                print(f"Warning: Failed to save object-background pair {pair_key}: {e}")
                continue

        # Only print warning if an error occurred, not on success
        if saved_count == 0 and len(object_background_pairs) > 0:
            print(f"Warning: No synthetic placements were saved from {len(object_background_pairs)} object-background pairs")

        return saved_count

    except Exception as e:
        print(f"Error saving detailed synthetic data: {e}")
        import traceback
        traceback.print_exc()
        return 0
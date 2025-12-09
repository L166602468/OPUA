"""
Inference script
"""


import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image


# Import necessary modules
from datasets.multi_dataset_loader import (
    build_cityscapes_dataset,
    build_coco_object_dataset
)
from models import build_discriminator_model
from util.synthetic_generator import SyntheticDataGenerator
import util.misc as utils


def get_args_parser():
    parser = argparse.ArgumentParser('BOOTPLACE Top-3 Inference Script', add_help=False)

    # Discriminator model parameters
    parser.add_argument('--discriminator_checkpoint', required=True, type=str,
                       help='Path to trained discriminator checkpoint')
    parser.add_argument('--discriminator_feature_dim', default=256, type=int)
    parser.add_argument('--discriminator_hidden_dim', default=128, type=int)

    # Synthetic data generation parameters
    parser.add_argument('--num_samples_per_image', default=10, type=int,
                       help='Number of candidate boxes per background image')
    parser.add_argument('--min_box_size', default=32, type=int)
    parser.add_argument('--max_box_size', default=256, type=int)
    parser.add_argument('--top_k', default=3, type=int,
                       help='Number of top synthetic images to output per background')

    # Dataset parameters
    parser.add_argument('--data_path', required=True, type=str,
                       help='Root path containing city_scape, coco, fishyscapes folders')
    parser.add_argument('--cityscapes_root', type=str,
                       help='Path to city_scape folder (default: data_path/city_scape)')
    parser.add_argument('--coco_root', type=str,
                       help='Path to coco folder (default: data_path/coco)')
    parser.add_argument('--device', default='cpu', type=str)
    parser.add_argument('--split', default='val', type=str, choices=['train', 'val', 'test'],
                       help='Dataset split to use for inference')
    parser.add_argument('--num_workers', default=0, type=int)

    # Output parameters
    parser.add_argument('--output_dir', required=True, type=str,
                       help='Output directory for results')
    parser.add_argument('--save_images', action='store_true',
                       help='Save the top synthetic images to disk')
    parser.add_argument('--max_images', type=int, default=-1,
                       help='Maximum number of images to process (-1 for all)')

    return parser


class InferenceEngine:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load models and data
        self.discriminator = None
        self.coco_object_dataset = None
        self.synthetic_generator = None

        self._load_models()
        self._load_datasets()

    def _load_models(self):
        """Load trained discriminator model"""
        print(f"Loading discriminator from {self.args.discriminator_checkpoint}")

        # checkpoint = torch.load(self.args.discriminator_checkpoint, map_location='cpu')

        import argparse
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(self.args.discriminator_checkpoint, map_location='cpu')

        # Build discriminator model
        self.discriminator, _ = build_discriminator_model(self.args)
        self.discriminator.to(self.device)

        # Load model weights
        if 'discriminator' in checkpoint:
            self.discriminator.load_state_dict(checkpoint['discriminator'])
        else:
            self.discriminator.load_state_dict(checkpoint)

        self.discriminator.eval()
        print("Discriminator loaded successfully")

    def _load_datasets(self):
        """Load required datasets"""
        # Build Cityscapes dataset
        print(f"Loading {self.args.split} dataset...")
        self.cityscapes_dataset = build_cityscapes_dataset(self.args.split, self.args)
        print(f"Loaded {len(self.cityscapes_dataset)} images")

        # Build COCO object dataset
        print("Loading COCO object dataset...")
        try:
            self.coco_object_dataset = build_coco_object_dataset(self.args)
            print(f"Loaded COCO dataset with {len(self.coco_object_dataset.category_ids)} categories")
        except Exception as e:
            print(f"Warning: Failed to load COCO object dataset: {e}")
            self.coco_object_dataset = None

        # Build synthetic data generator
        self.synthetic_generator = SyntheticDataGenerator(
            coco_dataset=None,
            num_samples_per_image=self.args.num_samples_per_image,
            min_box_size=self.args.min_box_size,
            max_box_size=self.args.max_box_size
        )

    def process_single_background(self, scene_img: np.ndarray,
                                 colormap: Optional[np.ndarray],
                                 background_id: str,
                                 background_filename: str = None) -> Tuple[List[Dict], List[Dict]]:
        """
        Process a single background image, generate candidate synthetic images and score them,
        return top 3 and all candidate boxes

        Args:
            scene_img: Background image [H, W, 3]
            colormap: Optional color map
            background_id: Background image ID
            background_filename: Background image filename

        Returns:
            Tuple: (top 3 synthetic images list, all candidate boxes list)
        """
        start_time = time.time()

        # Sample candidate boxes from background image
        boxes = self.synthetic_generator.sample_boxes_from_colormap(
            scene_img, colormap
        )

        if len(boxes) == 0:
            print(f"Warning: No valid boxes sampled for background {background_id}")
            return []

        # Generate synthetic images for each candidate box
        candidate_entries = []
        all_candidates = []

        # Randomly select an object category
        if self.coco_object_dataset and len(self.coco_object_dataset.category_ids) > 0:
            category_id = random.choice(self.coco_object_dataset.category_ids)
        else:
            print(f"Warning: No COCO objects available for background {background_id}, using placeholder")
            category_id = 1  # Default to person category

        try:
            # Extract object
            object_img, object_mask, obj_meta = self.synthetic_generator.extract_object_from_coco_dataset(
                self.coco_object_dataset, category_id, return_info=True
            )

            # Generate synthetic images for each candidate box and score them
            for i, box in enumerate(boxes):
                synthetic_data = self.synthetic_generator.generate_single_object_synthetic_image_with_provided_object(
                    scene_img, box, object_img, object_mask, category_id, obj_meta
                )

                composite_img = synthetic_data['composite_image']
                composite_tensor = torch.from_numpy(composite_img).permute(2, 0, 1).float() / 255.0
                composite_tensor = composite_tensor.unsqueeze(0).to(self.device)

                # Use discriminator to score
                with torch.no_grad():
                    _, realness_scores = self.discriminator(composite_tensor)
                    score = realness_scores.item()

                candidate_entry = {
                    'composite_image': composite_img,
                    'score': score,
                    'box': box,
                    'category_id': category_id,
                    'object_filename': Path(obj_meta['object_path']).name,
                    'candidate_index': i,
                    'processing_time': time.time() - start_time,
                    'background_filename': background_filename
                }

                candidate_entries.append(candidate_entry)

                # Create entry without image data for JSON saving
                all_candidate_entry = {
                    'score': float(score),
                    'box': [int(x) for x in box],  # numpy int32 -> Python int
                    'category_id': int(category_id),
                    'object_filename': Path(obj_meta['object_path']).name,
                    'candidate_index': int(i),
                    'background_filename': background_filename,
                    'object_metadata': {
                        'category_id': obj_meta.get('category_id'),
                        'object_path': obj_meta.get('object_path'),
                        'mask_path': obj_meta.get('mask_path')
                    }
                }
                all_candidates.append(all_candidate_entry)

        except Exception as e:
            print(f"Error generating synthetic images for background {background_id}: {e}")
            return [], []

        # Sort by score in descending order
        candidate_entries.sort(key=lambda x: x['score'], reverse=True)
        all_candidates.sort(key=lambda x: x['score'], reverse=True)

        return candidate_entries[:self.args.top_k], all_candidates

    def save_top_synthetic_images(self, top_entries: List[Dict], background_id: str):
        """Save top synthetic images to disk"""
        output_bg_dir = self.output_dir / f'background_{background_id}'
        output_bg_dir.mkdir(parents=True, exist_ok=True)

        for i, entry in enumerate(top_entries):
            # Save synthetic image
            img_path = output_bg_dir / f'top_{i+1}_score_{entry["score"]:.4f}.png'
            Image.fromarray(entry['composite_image']).save(img_path)

            # Save metadata - fix numpy serialization issues
            info_data = {
                'rank': i + 1,
                'score': float(entry['score']),
                'box': [int(x) for x in entry['box']],  # numpy int32 -> Python int
                'category_id': int(entry['category_id']),
                'object_filename': entry['object_filename'],
                'candidate_index': int(entry['candidate_index']),
                'background_filename': entry.get('background_filename', f'background_{background_id}.jpg')
            }
            info_path = output_bg_dir / f'top_{i+1}_info.json'
            with open(info_path, 'w') as f:
                json.dump(info_data, f, indent=2)

    def run_inference(self):
        """运行推理流程"""
        print(f"Starting inference on {len(self.cityscapes_dataset)} images...")
        print(f"Output directory: {self.output_dir}")
        print(f"Processing up to {self.args.max_images} images" if self.args.max_images > 0 else "Processing all images")

        all_results = []
        total_time = 0
        processed_count = 0

        for idx in range(len(self.cityscapes_dataset)):
            if self.args.max_images > 0 and processed_count >= self.args.max_images:
                break

            start_time = time.time()

            try:
                # Load single image and annotation
                scene_img, target = self.cityscapes_dataset[idx]

                # Process image format
                scene_img_np = scene_img.cpu().numpy()

                # Denormalize (same as training)
                if scene_img_np.min() < -0.5 or (scene_img_np.max() > 2.0 and scene_img_np.min() < 0):
                    mean = np.array([0.440, 0.440, 0.440]).reshape(3, 1, 1)
                    std = np.array([0.320, 0.319, 0.318]).reshape(3, 1, 1)
                    scene_img_np = scene_img_np * std + mean

                # Convert to HWC format and ensure values are in [0, 255] range
                if len(scene_img_np.shape) == 3 and scene_img_np.shape[0] == 3:
                    scene_img_np = scene_img_np.transpose(1, 2, 0)
                scene_img_np = np.clip(scene_img_np, 0, 1)
                scene_img_np = (scene_img_np * 255.0).astype(np.uint8)

                # Get colormap, background ID, and background filename
                colormap = target.get('colormap', None)
                background_id = str(target.get('image_id', f'img_{idx}'))

                # Try to get background filename if fields like 'img_path' or 'image_path' exist in target
                background_filename = target.get('img_path', target.get('image_path', target.get('filename', None)))
                if background_filename is None:
                    # If no explicit filename, construct a default filename
                    background_filename = f"background_{background_id}.jpg"

                # Process single background
                top_entries, all_candidates = self.process_single_background(
                    scene_img_np, colormap, background_id, background_filename
                )

                # Record results
                background_result = {
                    'background_id': background_id,
                    'background_filename': background_filename,
                    'background_shape': list(scene_img_np.shape),  # numpy tuple -> Python list
                    'total_candidates_processed': len(all_candidates),
                    'top_synthetic_images': [],
                    'all_candidates': all_candidates  # Save all candidate box information
                }

                for i, entry in enumerate(top_entries):
                    background_result['top_synthetic_images'].append({
                        'rank': i + 1,
                        'score': float(entry['score']),
                        'box': [int(x) for x in entry['box']],  # numpy int32 -> Python int
                        'category_id': int(entry['category_id']),
                        'object_filename': entry['object_filename'],
                        'candidate_index': int(entry['candidate_index']),
                        'background_filename': entry['background_filename']
                    })

                    # Save images (only save top 3)
                    if self.args.save_images:
                        self.save_top_synthetic_images([entry], background_id)

                all_results.append(background_result)

                # Print progress
                batch_time = time.time() - start_time
                total_time += batch_time
                avg_time = total_time / (processed_count + 1)

                top_scores = [entry['score'] for entry in top_entries]
                print(f"Processed {processed_count + 1}/{len(self.cityscapes_dataset)} - "
                      f"ID: {background_id} - Time: {batch_time:.2f}s - "
                      f"Avg: {avg_time:.2f}s - Top scores: {top_scores[:3]}")

                processed_count += 1

            except Exception as e:
                print(f"Error processing image {idx}: {e}")
                continue

        # Save final results
        results_path = self.output_dir / 'inference_results.json'

        # Prepare data to save
        save_data = {
            'args': vars(self.args),
            'total_images_processed': processed_count,
            'average_time_per_image': total_time / processed_count if processed_count > 0 else 0,
            'results': all_results
        }

        # Try to save JSON file
        try:
            with open(results_path, 'w') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            print(f"Successfully saved results to {results_path}")
        except Exception as e:
            print(f"Error saving main JSON file: {e}")
            # Try to save simplified version of the data
            try:
                simplified_data = {
                    'total_images_processed': processed_count,
                    'average_time_per_image': total_time / processed_count if processed_count > 0 else 0,
                    'results': all_results
                }
                with open(results_path, 'w') as f:
                    json.dump(simplified_data, f, indent=2, ensure_ascii=False)
                print(f"Saved simplified version to {results_path}")
            except Exception as e2:
                print(f"Failed to save even simplified version: {e2}")
                # Finally, try to save individual files for each background
                for i, result in enumerate(all_results):
                    background_path = self.output_dir / f'background_{i}_all_candidates.json'
                    try:
                        with open(background_path, 'w') as f:
                            json.dump({
                                'background_id': result['background_id'],
                                'background_filename': result['background_filename'],
                                'background_shape': result['background_shape'],
                                'total_candidates_processed': result['total_candidates_processed'],
                                'all_candidates': result['all_candidates']
                            }, f, indent=2, ensure_ascii=False)
                        print(f"Saved individual background data to {background_path}")
                    except Exception as e3:
                        print(f"Failed to save background {i}: {e3}")

        print(f"\nInference completed!")
        print(f"Total images processed: {processed_count}")
        print(f"Average time per image: {total_time / processed_count:.2f}s")


def main(args):
    """主函数"""
    inference_engine = InferenceEngine(args)
    inference_engine.run_inference()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Inference', parents=[get_args_parser()])
    args = parser.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args)
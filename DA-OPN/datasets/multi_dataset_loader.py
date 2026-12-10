"""
Multi-dataset loader
Supports Cityscapes, COCO, and Fishyscapes datasets
"""

import os
import random
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.utils.data
from typing import Any, Dict, List, Tuple, Optional, Union
import cv2


class CityscapesDataset(torch.utils.data.Dataset):
    """
    Cityscapes dataset loader
    Loads scene images and segmentation annotations from the city_scape folder
    """
    def __init__(
        self,
        cityscapes_root: str,
        split: str = 'train',
        transforms=None
    ):
        """
        Args:
            cityscapes_root: Path to the city_scape folder
            split: 'train', 'val', or 'test'
            transforms: Data augmentation transforms
        """
        self.cityscapes_root = Path(cityscapes_root)
        self.split = split
        self.transforms = transforms
        
        # Paths for images and annotations
        self.img_dir = self.cityscapes_root / 'images' / 'city_gt_fine' / split
        self.ann_dir = self.cityscapes_root / 'annotation' / 'city_gt_fine' / split
        
        ## Get all image files
        self.img_files = sorted(list(self.img_dir.glob('*.png')))
        if len(self.img_files) == 0:
            # Try to find in subdirectories
            for subdir in self.img_dir.iterdir():
                if subdir.is_dir():
                    self.img_files.extend(sorted(list(subdir.glob('*.png'))))
        
        print(f"Found {len(self.img_files)} images in {split} split")
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Load segmentation annotation (for colormap generation)
        # Prefer labelIds format (more accurate), try color format if unavailable
        img_name = img_path.stem
        #  Process Cityscapes filename format: remove _leftImg8bit suffix
        # Example: aachen_000000_000019_leftImg8bit -> aachen_000000_000019
        if '_leftImg8bit' in img_name:
            base_name = img_name.replace('_leftImg8bit', '')
        else:
            base_name = img_name
        
        colormap = None
        
        # First try to load labelIds format
        ann_path = self.ann_dir / f"{base_name}_gtFine_labelIds.png"
        if not ann_path.exists():
            # Try to find in subdirectories
            for subdir in self.ann_dir.iterdir():
                if subdir.is_dir():
                    ann_path = subdir / f"{img_name}_gtFine_labelIds.png"
                    if ann_path.exists():
                        break
        
        if ann_path.exists():
            colormap = np.array(Image.open(ann_path))
        else:
            # If labelIds unavailable, try color format
            color_path = self.ann_dir / f"{base_name}_gtFine_color.png"
            if not color_path.exists():
                # Try to find in subdirectories
                for subdir in self.ann_dir.iterdir():
                    if subdir.is_dir():
                        color_path = subdir / f"{img_name}_gtFine_color.png"
                        if color_path.exists():
                            break
            
            if color_path.exists():
                color_img = np.array(Image.open(color_path))
                # Color format is RGBA, take only RGB part
                if color_img.ndim == 3 and color_img.shape[2] == 4:
                    colormap = color_img[:, :, :3]
                else:
                    colormap = color_img
        
        # Create target dictionary
        target = {
            'image_id': img_name,
            'size': torch.tensor([image.height, image.width]),
            'colormap': colormap,  # For synthetic data generation
        }
        
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        
        return image, target


class COCOObjectDataset:
    """
    COCO object dataset
    Loads OOD object images and masks from the coco folder while strictly excluding
    categories overlapping with Cityscapes' 19 closed-set in-distribution classes.
    """
    # Categories overlapping with Cityscapes 19 training classes (must be excluded from OOD pool)
    EXCLUDED_CITYSCAPES_OVERLAP_CATEGORIES = {
        'person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck',
        'traffic_light', 'traffic light', 'stop_sign', 'stop sign'
    }

    def __init__(self, coco_root: str, exclude_cityscapes_overlap: bool = True):
        """
        Args:
            coco_root: Path to the coco folder, containing subfolders organized by category
                      Example: 17_dog/objects/, 28_umbrella/objects/, etc.
            exclude_cityscapes_overlap: Whether to exclude categories overlapping with Cityscapes 19 classes
        """
        self.coco_root = Path(coco_root)
        self.objects = {}  # {category_id: [object_paths]}
        self.masks = {}    # {category_id: [mask_paths]}
        
        # Scan all category folders
        for item in self.coco_root.iterdir():
            if item.is_dir() and not item.name.endswith('.zip'):
                # Try to parse category ID and name (e.g., 17_dog, 28_umbrella)
                parts = item.name.split('_')
                if len(parts) >= 2 and parts[0].isdigit():
                    category_id = int(parts[0])
                    category_name = '_'.join(parts[1:]).lower()

                    if exclude_cityscapes_overlap and category_name in self.EXCLUDED_CITYSCAPES_OVERLAP_CATEGORIES:
                        print(f"Excluded Cityscapes-overlapping category {category_id} ({category_name}) from OOD pool")
                        continue
                    
                    objects_dir = item / 'objects'
                    masks_dir = item / 'masks'
                    
                    if objects_dir.exists() and masks_dir.exists():
                        object_files = sorted(list(objects_dir.glob('*.png')))
                        mask_files = sorted(list(masks_dir.glob('*.png')))
                        
                        # Match objects and masks
                        matched_objects = []
                        matched_masks = []
                        for obj_file in object_files:
                            mask_file = masks_dir / obj_file.name
                            if mask_file.exists():
                                matched_objects.append(obj_file)
                                matched_masks.append(mask_file)
                        
                        if len(matched_objects) > 0:
                            self.objects[category_id] = matched_objects
                            self.masks[category_id] = matched_masks
                            print(f"Loaded {len(matched_objects)} objects for category {category_id} ({category_name})")
        
        self.category_ids = list(self.objects.keys())
        print(f"Total categories: {len(self.category_ids)}")
    
    def get_object(
        self,
        category_id: Optional[int] = None,
        return_info: bool = False
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
        """
        Randomly get an object and its mask
        
        Args:
            category_id: Category ID, randomly selected if None
            
        Returns:
            object_image: [H, W, 4] RGBA image
            object_mask: [H, W] mask
        """
        if len(self.category_ids) == 0:
            # Return placeholder
            placeholder = np.random.randint(0, 255, (64, 64, 4), dtype=np.uint8)
            mask = np.ones((64, 64), dtype=np.uint8) * 255
            return placeholder, mask
        
        if category_id is None:
            category_id = random.choice(self.category_ids)
        elif category_id not in self.objects:
            category_id = random.choice(self.category_ids)
        
        # Randomly select an object
        idx = random.randint(0, len(self.objects[category_id]) - 1)
        obj_path = self.objects[category_id][idx]
        mask_path = self.masks[category_id][idx]
        
        # Load image and mask
        obj_img = np.array(Image.open(obj_path).convert('RGBA'))
        mask = np.array(Image.open(mask_path).convert('L'))
        
        if return_info:
            return obj_img, mask, {
                'object_path': str(obj_path),
                'mask_path': str(mask_path),
                'category_id': int(category_id)
            }
        
        return obj_img, mask


class RealAnomalyReferenceDataset(torch.utils.data.Dataset):
    """
    Independent real-scene anomaly reference dataset for discriminator distribution alignment.
    Defaults to BDD100K_anomaly_train (strictly disjoint from all evaluation benchmarks).
    """
    def __init__(
        self,
        reference_root: str,
        subset: str = 'BDD100K_anomaly_train',
        file_list_path: Optional[str] = None,
        transforms=None
    ):
        """
        Args:
            reference_root: Path to the real anomaly reference root folder
            subset: Dataset subset name (default: 'BDD100K_anomaly_train')
            file_list_path: Optional path to a text file listing approved reference image filenames
            transforms: Data augmentation transforms
        """
        if 'lostandfound' in subset.lower() or 'fishyscapes' in str(reference_root).lower():
            raise ValueError(
                f"Evaluation dataset '{subset}' cannot be used as alignment reference to prevent data leakage."
            )

        self.reference_root = Path(reference_root)
        self.subset = subset
        self.transforms = transforms
        
        # Image directory (supports <root>/<subset>/images or <root>/<subset>/original or <root>/<subset>)
        candidate_dirs = [
            self.reference_root / subset / 'images',
            self.reference_root / subset / 'original',
            self.reference_root / subset,
        ]
        self.img_dir = next((d for d in candidate_dirs if d.exists()), candidate_dirs[0])
        
        # Get all image files
        all_files = sorted(list(self.img_dir.glob('*.png'))) + sorted(list(self.img_dir.glob('*.jpg')))
        if file_list_path is not None and Path(file_list_path).exists():
            with open(file_list_path, 'r', encoding='utf-8') as f:
                allowed_names = {line.strip() for line in f if line.strip()}
            self.img_files = [p for p in all_files if p.name in allowed_names or p.stem in allowed_names]
        else:
            self.img_files = all_files
        
        print(f"Found {len(self.img_files)} independent reference images in {subset}")
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        target = {
            'image_id': img_path.stem,
            'size': torch.tensor([image.height, image.width]),
        }
        
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        
        return image, target


def make_transforms(split):
    import torchvision.transforms.functional as F
    from torchvision import transforms as T
    
    class ToTensor:
        def __call__(self, img, target):
            if not isinstance(img, torch.Tensor):
                img = F.to_tensor(img)
            return img, target
    
    class Normalize:
        def __init__(self, mean, std):
            self.mean = mean
            self.std = std
        
        def __call__(self, img, target):
            if isinstance(img, torch.Tensor):
                img = F.normalize(img, mean=self.mean, std=self.std)
            return img, target
    
    class RandomHorizontalFlip:
        def __init__(self, p=0.5):
            self.p = p
        
        def __call__(self, img, target):
            if random.random() < self.p:
                if isinstance(img, torch.Tensor):
                    img = F.hflip(img)
                else:
                    img = F.hflip(img)
                
                # Also flip colormap if it exists
                if target is not None and isinstance(target, dict) and 'colormap' in target:
                    colormap = target['colormap']
                    if colormap is not None:
                        import numpy as np
                        if isinstance(colormap, torch.Tensor):
                            colormap = colormap.cpu().numpy()
                        # Horizontal flip
                        colormap = np.fliplr(colormap)
                        target = dict(target)  # Create a copy
                        target['colormap'] = colormap
            return img, target
    
    class RandomResize:
        def __init__(self, sizes, max_size=None):
            self.sizes = sizes
            self.max_size = max_size
        
        def __call__(self, img, target):
            size = random.choice(self.sizes) if isinstance(self.sizes, list) else self.sizes
            
            if isinstance(img, torch.Tensor):
                h, w = img.shape[-2:]
            else:
                w, h = img.size
            
            if self.max_size is not None:
                min_original, max_original = min(h, w), max(h, w)
                if max_original / min_original * size > self.max_size:
                    size = int(round(self.max_size * min_original / max_original))
            
            if h < w:
                new_h, new_w = int(size * h / w), size
            else:
                new_h, new_w = size, int(size * w / h)
            
            img = F.resize(img, (new_h, new_w))
            
            if target is not None and isinstance(target, dict) and 'size' in target:
                target = dict(target) 
                target['size'] = torch.tensor([new_h, new_w])
            
            return img, target
    
    class Compose:
        def __init__(self, transforms):
            self.transforms = transforms
        
        def __call__(self, img, target):
            for t in self.transforms:
                img, target = t(img, target)
            return img, target
    
    normalize = Compose([
        ToTensor(),
        Normalize([0.440, 0.440, 0.440], [0.320, 0.319, 0.318])
    ])
    
    class FixedSizeResize:
        def __init__(self, size, max_size=None):
            self.size = size if isinstance(size, (list, tuple)) else [size]
            self.max_size = max_size
        
        def __call__(self, img, target):
            if isinstance(self.size, list):
                size = self.size[0] 
            else:
                size = self.size
            
            if isinstance(img, torch.Tensor):
                h, w = img.shape[-2:]
            else:
                w, h = img.size
            
            if self.max_size is not None:
                min_original, max_original = min(h, w), max(h, w)
                if max_original / min_original * size > self.max_size:
                    size = int(round(self.max_size * min_original / max_original))
            
            if h < w:
                new_h, new_w = int(size * h / w), size
            else:
                new_h, new_w = size, int(size * w / h)
            
            img = F.resize(img, (new_h, new_w))
            
            if target is not None and isinstance(target, dict):
                target = dict(target) 
                target['size'] = torch.tensor([new_h, new_w])
                
                if 'colormap' in target and target['colormap'] is not None:
                    colormap = target['colormap']
                    if isinstance(colormap, torch.Tensor):
                        colormap = colormap.cpu().numpy()
                    
                    if colormap.ndim == 2:
                        colormap = cv2.resize(colormap, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                    elif colormap.ndim == 3:
                        colormap = cv2.resize(colormap, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    
                    target['colormap'] = colormap
            
            return img, target
    
    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
    
    if split == 'train':
        return Compose([
            RandomHorizontalFlip(),
            FixedSizeResize(640, max_size=1333), 
            normalize,
        ])
    else:
        return Compose([
            FixedSizeResize(800, max_size=960), 
            normalize,
        ])


def build_cityscapes_dataset(split, args):
    """Build Cityscapes dataset"""
    cityscapes_root = getattr(args, 'cityscapes_root', None)
    if cityscapes_root is None:
        cityscapes_root = Path(args.data_path) / 'city_scape'
    
    dataset = CityscapesDataset(
        cityscapes_root=str(cityscapes_root),
        split=split,
        transforms=make_transforms(split)
    )
    return dataset


def build_real_anomaly_dataset(args):
    """Build independent real anomaly reference dataset (strictly disjoint from evaluation sets)"""
    reference_root = getattr(args, 'real_anomaly_root', None)
    if reference_root is None:
        reference_root = Path(args.data_path) / 'real_anomaly_ref'
    
    dataset = RealAnomalyReferenceDataset(
        reference_root=str(reference_root),
        subset=getattr(args, 'real_anomaly_subset', 'BDD100K_anomaly_train'),
        file_list_path=getattr(args, 'reference_file_list', None),
        transforms=make_transforms('train')
    )
    return dataset


def build_coco_object_dataset(args):
    """Build COCO object dataset with Cityscapes closed-set overlap filtering"""
    coco_root = getattr(args, 'coco_root', None)
    if coco_root is None:
        coco_root = Path(args.data_path) / 'coco'
    
    dataset = COCOObjectDataset(
        coco_root=str(coco_root),
        exclude_cityscapes_overlap=not getattr(args, 'allow_cityscapes_overlap', False)
    )
    return dataset
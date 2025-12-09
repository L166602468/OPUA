"""
Synthetic Data Generator
Samples boxes using color map on road scenes, then cuts out objects from COCO and pastes them in
"""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from typing import Any, List, Dict, Tuple, Optional, Union
import random
from pathlib import Path


class SyntheticDataGenerator:
    """
    Synthetic Data Generator
    1. Samples box positions using color map on road scenes
    2. Cuts out objects from COCO dataset
    3. Pastes objects to sampled positions
    4. Returns synthetic images and corresponding box-object pair information
    """
    
    def __init__(
        self,
        coco_dataset,
        num_samples_per_image=10,
        min_box_size=32,
        max_box_size=256,
        iou_threshold=0.3
    ):
        """
        Args:
            coco_dataset: COCO dataset object for obtaining object images
            num_samples_per_image: Number of boxes to sample per image
            min_box_size: Minimum box dimension
            max_box_size: Maximum box dimension
            iou_threshold: Minimum IoU threshold between boxes (to avoid overlap)
        """
        self.coco_dataset = coco_dataset
        self.num_samples = num_samples_per_image
        self.min_box_size = min_box_size
        self.max_box_size = max_box_size
        self.iou_threshold = iou_threshold
        
    def sample_boxes_from_colormap(
        self,
        image: np.ndarray,
        colormap: Optional[np.ndarray],
        road_label_id: int = 7  # Cityscapes道路labelId (road = 7)
    ) -> List[Tuple[int, int, int, int]]:
        """
        Samples box positions from color map (within road areas)
        
        Args:
            image: [H, W, 3] Original image
            colormap: [H, W] labelIds format segmentation annotation, or [H, W, 3] RGB colormap
            road_label_id: Road label ID (if labelIds format)
            
        Returns:
            boxes: List of (x, y, w, h) box坐标
        """
        H, W = image.shape[:2]
        
        # Process colormap: ensure size matches image
        if colormap is not None:
            # If colormap is a tensor, convert to numpy
            if isinstance(colormap, torch.Tensor):
                colormap = colormap.cpu().numpy()
            
            # Check if colormap size matches image
            if colormap.ndim == 2:
                colormap_h, colormap_w = colormap.shape
            elif colormap.ndim == 3:
                colormap_h, colormap_w = colormap.shape[:2]
            else:
                colormap_h, colormap_w = H, W
            
            # If size does not match, resize colormap
            if colormap_h != H or colormap_w != W:
                if colormap.ndim == 2:
                    # labelIds format, use nearest neighbor interpolation to preserve category IDs
                    colormap = cv2.resize(colormap.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                elif colormap.ndim == 3:
                    # RGB colormap, use linear interpolation
                    colormap = cv2.resize(colormap.astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
            
            # Ensure colormap is uint8 type
            if colormap.dtype != np.uint8:
                colormap = colormap.astype(np.uint8)
        
        # Find road area (mask)
        # Automatically identify based on colormap format: labelIds format (2D) or color format (3D)
        road_mask = None
        if colormap is None:
            # If no colormap, sample from entire image
            road_pixels = (np.arange(H), np.arange(W))
            road_mask = None
        elif colormap.ndim == 1:
            # 1D array, cannot use, sample from entire image
            road_pixels = (np.arange(H), np.arange(W))
            road_mask = None
        elif colormap.ndim == 2:
            # labelIds format [H, W] - use ID 7 to identify road
            # Ensure colormap is integer type
            if colormap.dtype != np.uint8:
                colormap = colormap.astype(np.uint8)
            
            # Validate colormap value range
            unique_values = np.unique(colormap)
            if road_label_id not in unique_values:
                print(f"Warning: Road label ID {road_label_id} not found in colormap. Available IDs: {unique_values[:20]}")
                road_pixels = (np.arange(H), np.arange(W))
                road_mask = None
            else:
                road_mask = (colormap == road_label_id).astype(bool)
                road_pixels = np.where(road_mask)
                if len(road_pixels[0]) == 0:
                    # If no road area, sample from entire image
                    print(f"Warning: No road pixels found with label ID {road_label_id}, sampling from entire image")
                    road_pixels = (np.arange(H), np.arange(W))
                    road_mask = None
                else:
                    # Validate road_mask correctness
                    road_pixel_count = len(road_pixels[0])
                    total_pixels = H * W
                    road_percentage = road_pixel_count / total_pixels * 100
                    if road_percentage < 1.0:  # If road area is less than 1%, there may be issues
                        print(f"Warning: Road area is very small ({road_percentage:.2f}%), may have detection issues")
        elif colormap.ndim == 3:
            if colormap.shape[2] == 4:
                colormap_rgb = colormap[:, :, :3]
            else:
                colormap_rgb = colormap
            
            if colormap_rgb.dtype != np.uint8:
                colormap_rgb = colormap_rgb.astype(np.uint8)
            
            road_color = np.array([128, 64, 128], dtype=np.uint8)  # Cityscapes road color
            # Use exact match
            road_mask = np.all(colormap_rgb == road_color, axis=2).astype(bool)
            road_pixels = np.where(road_mask)
            if len(road_pixels[0]) == 0:
                # If no road area, sample from entire image
                print(f"Warning: No road pixels found with color {road_color}, sampling from entire image")
                road_pixels = (np.arange(H), np.arange(W))
                road_mask = None
            else:
                # Validate road_mask correctness
                road_pixel_count = len(road_pixels[0])
                total_pixels = H * W
                road_percentage = road_pixel_count / total_pixels * 100
                if road_percentage < 1.0:  # If road area is less than 1%, there may be issues
                    print(f"Warning: Road area is very small ({road_percentage:.2f}%), may have detection issues")
        else:
            # Unknown format, sample from entire image
            road_pixels = (np.arange(H), np.arange(W))
            road_mask = None
        
        if len(road_pixels[0]) == 0:
            # If no road area, sample from entire image
            road_pixels = (np.arange(H), np.arange(W))
            road_mask = None
        
        boxes = []
        attempts = 0
        max_attempts = self.num_samples * 50  # Increase number of attempts
        
        while len(boxes) < self.num_samples and attempts < max_attempts:
            attempts += 1
            
            # Randomly sample a road pixel as the center
            if len(road_pixels[0]) > 0:
                idx = np.random.randint(len(road_pixels[0]))
                center_y, center_x = road_pixels[0][idx], road_pixels[1][idx]
                
                # Double check: ensure the sampled point is indeed on the road (if road_mask is available)
                if road_mask is not None:
                    # Ensure indices are within valid range
                    center_y_check = min(H - 1, max(0, center_y))
                    center_x_check = min(W - 1, max(0, center_x))
                    if not road_mask[center_y_check, center_x_check]:
                        continue
            else:
                if road_mask is None:
                    center_y = np.random.randint(0, H)
                    center_x = np.random.randint(0, W)
                else:
                    continue
            】
            max_w_left = center_x
            max_w_right = W - center_x
            max_h_top = center_y
            max_h_bottom = H - center_y
            
            # Calculate the maximum available width and height
            max_w = min(self.max_box_size, max_w_left + max_w_right)
            max_h = min(self.max_box_size, max_h_top + max_h_bottom)
            
            if max_w <= self.min_box_size or max_h <= self.min_box_size:
                # If available space is too small, skip this box
                continue
            
            box_w = np.random.randint(self.min_box_size, max_w + 1)
            box_h = np.random.randint(self.min_box_size, max_h + 1)
            
            # Ensure the box is within image boundaries
            x1 = max(0, center_x - box_w // 2)
            y1 = max(0, center_y - box_h // 2)
            x2 = min(W, x1 + box_w)
            y2 = min(H, y1 + box_h)
            
            # Recalculate actual size (may be smaller due to boundary clipping)
            actual_w = x2 - x1
            actual_h = y2 - y1
            
            # Ensure the box is valid and meets minimum size requirements
            if actual_w < self.min_box_size or actual_h < self.min_box_size:
                continue
            
            box = (x1, y1, actual_w, actual_h)
            
            # Verify if the box is within the road area (if road_mask is available)
            # Require at least 80% of the box area to be road, and the center point must be on the road
            if road_mask is not None:
                # Ensure road_mask dimensions match the image
                road_mask_h, road_mask_w = road_mask.shape[:2]
                if road_mask_h != H or road_mask_w != W:
                    # If dimensions do not match, resize road_mask (use nearest neighbor interpolation to preserve boolean values)
                    road_mask_uint8 = road_mask.astype(np.uint8) * 255
                    road_mask_resized = cv2.resize(road_mask_uint8, (W, H), interpolation=cv2.INTER_NEAREST)
                    road_mask = (road_mask_resized > 127).astype(bool)
                
                # Ensure indices are within valid range
                y1_safe = max(0, min(y1, H - 1))
                y2_safe = max(y1_safe + 1, min(y2, H))
                x1_safe = max(0, min(x1, W - 1))
                x2_safe = max(x1_safe + 1, min(x2, W))
                
                # Extract the road mask for the box area
                box_road_mask = road_mask[y1_safe:y2_safe, x1_safe:x2_safe]
                road_pixels_in_box = np.sum(box_road_mask)
                total_pixels_in_box = (y2_safe - y1_safe) * (x2_safe - x1_safe)
                road_ratio = road_pixels_in_box / total_pixels_in_box if total_pixels_in_box > 0 else 0
                
                # Check if the center point is on the road
                center_y_check = min(H - 1, max(0, center_y))
                center_x_check = min(W - 1, max(0, center_x))
                center_on_road = road_mask[center_y_check, center_x_check]
                
                # Check if at least 3 corners of the box are on the road
                corners_on_road = [
                    road_mask[min(H-1, max(0, y1_safe)), min(W-1, max(0, x1_safe))],  # Top-left
                    road_mask[min(H-1, max(0, y1_safe)), min(W-1, max(0, x2_safe-1))],  # Top-right
                    road_mask[min(H-1, max(0, y2_safe-1)), min(W-1, max(0, x1_safe))],  # Bottom-left
                    road_mask[min(H-1, max(0, y2_safe-1)), min(W-1, max(0, x2_safe-1))]  # Bottom-right
                ]
                corners_on_road_count = sum(corners_on_road)
                
                if not center_on_road or road_ratio < 0.8 or corners_on_road_count < 3:
                    # If validation fails, skip this box
                    continue
            
            # Check IoU with existing boxes
            if self._check_iou(box, boxes):
                boxes.append(box)
        
        return boxes
    
    def _check_iou(self, new_box: Tuple[int, int, int, int], existing_boxes: List[Tuple[int, int, int, int]]) -> bool:
        """Check if the IoU of the new box with existing boxes is below the threshold"""
        if len(existing_boxes) == 0:
            return True
        
        x1, y1, w1, h1 = new_box
        box1 = [x1, y1, x1 + w1, y1 + h1]
        
        for x2, y2, w2, h2 in existing_boxes:
            box2 = [x2, y2, x2 + w2, y2 + h2]
            iou = self._compute_iou(box1, box2)
            if iou > self.iou_threshold:
                return False
        return True
    
    def _compute_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate the IoU of two boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def extract_object_from_coco_dataset(
        self,
        coco_object_dataset,
        category_id: Optional[int] = None,
        return_info: bool = False
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, Dict[str, Any]]
    ]:
        """
        Extract object from COCOObjectDataset
        
        Args:
            coco_object_dataset: COCOObjectDataset instance
            category_id: Specific category ID, random if None
            
        Returns:
            object_image: [H_obj, W_obj, 4] Object image (RGBA)
            object_mask: [H_obj, W_obj] Object mask
        """
        if coco_object_dataset is None:
            placeholder = np.random.randint(0, 255, (64, 64, 4), dtype=np.uint8)
            mask = np.ones((64, 64), dtype=np.uint8) * 255
            if return_info:
                return placeholder, mask, {
                    'object_path': None,
                    'mask_path': None,
                    'category_id': -1
                }
            return placeholder, mask
        
        if return_info:
            result = coco_object_dataset.get_object(category_id, return_info=True)
        else:
            result = coco_object_dataset.get_object(category_id, return_info=False)
        return result
    
    def extract_object_from_coco(
        self,
        category_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Randomly extract an object from COCO dataset (old version, kept for compatibility)
        
        Args:
            category_id: Specific category ID, random if None
            
        Returns:
            object_image: [H_obj, W_obj, 3] Object image
            object_mask: [H_obj, W_obj] Object mask
        """
        if self.coco_dataset is None:
            # 如果没有COCO数据集，返回一个占位图像
            placeholder = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            mask = np.ones((64, 64), dtype=np.uint8)
            return placeholder, mask
        
        try:
            # Randomly select an image containing the specified category from the COCO dataset
            if category_id is None:
                # Randomly select a category
                category_ids = list(self.coco_dataset.getCatIds())
                if len(category_ids) > 0:
                    category_id = random.choice(category_ids)
                else:
                    category_id = None
            
            # Get image IDs containing the specified category
            if category_id is not None:
                img_ids = self.coco_dataset.getImgIds(catIds=[category_id])
            else:
                img_ids = []
            
            if len(img_ids) == 0:
                # If none found, randomly select
                img_ids = self.coco_dataset.getImgIds()
            
            if len(img_ids) == 0:
                # If dataset is empty, return a placeholder image
                placeholder = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                mask = np.ones((64, 64), dtype=np.uint8)
                return placeholder, mask
            
            img_id = random.choice(img_ids)
            
            if category_id is not None:
                ann_ids = self.coco_dataset.getAnnIds(imgIds=img_id, catIds=[category_id])
            else:
                ann_ids = self.coco_dataset.getAnnIds(imgIds=img_id)
            
            if len(ann_ids) == 0:
                # If no annotations, randomly select other images
                img_ids = self.coco_dataset.getImgIds()
                if len(img_ids) > 0:
                    img_id = random.choice(img_ids)
                    ann_ids = self.coco_dataset.getAnnIds(imgIds=img_id)
            
            if len(ann_ids) == 0:
                # If still no annotations, return a placeholder image
                placeholder = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                mask = np.ones((64, 64), dtype=np.uint8)
                return placeholder, mask
            
            ann_id = random.choice(ann_ids)
            ann = self.coco_dataset.loadAnns([ann_id])[0]
            
            # Load image
            img_info = self.coco_dataset.loadImgs([img_id])[0]
            # Handle different COCO dataset path formats
            if hasattr(self.coco_dataset, 'data_dir'):
                img_path = Path(self.coco_dataset.data_dir) / img_info['file_name']
            elif hasattr(self.coco_dataset, 'root'):
                img_path = Path(self.coco_dataset.root) / img_info['file_name']
            else:
                # Assume file_name is a full path or relative path
                img_path = Path(img_info['file_name'])
            
            if not img_path.exists():
                # If path does not exist, try other possible locations
                img_path = Path(img_info['file_name'])
            
            image = np.array(Image.open(img_path).convert('RGB'))
            
            # Extract mask
            if 'segmentation' in ann and ann['segmentation']:
                try:
                    from pycocotools import mask as mask_util
                    if isinstance(ann['segmentation'], list):
                        rle = mask_util.frPyObjects(ann['segmentation'], image.shape[0], image.shape[1])
                        mask = mask_util.decode(rle)
                        if mask.ndim == 3:
                            mask = mask.sum(axis=2) > 0
                    else:
                        mask = self.coco_dataset.annToMask(ann)
                except:
                    # If extracting mask fails, use bbox
                    bbox = ann['bbox']  # [x, y, w, h]
                    mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
                    x, y, w, h = map(int, bbox)
                    mask[y:y+h, x:x+w] = 1
            else:
                # If no segmentation mask, use bbox
                bbox = ann['bbox']  # [x, y, w, h]
                mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
                x, y, w, h = map(int, bbox)
                mask[y:y+h, x:x+w] = 1
            
            # Extract object region
            mask_3d = mask[:, :, np.newaxis] if mask.ndim == 2 else mask
            if mask_3d.shape[2] > 1:
                mask_3d = (mask_3d.sum(axis=2) > 0)[:, :, np.newaxis]
            object_image = image * mask_3d
            
            # Crop to bounding box
            y_indices, x_indices = np.where(mask > 0)
            if len(y_indices) == 0:
                # If mask is empty, return the entire image
                return image, mask.astype(np.uint8)
            
            y_min, y_max = y_indices.min(), y_indices.max()
            x_min, x_max = x_indices.min(), x_indices.max()
            
            object_image = object_image[y_min:y_max+1, x_min:x_max+1]
            object_mask = mask[y_min:y_max+1, x_min:x_max+1]
            
            return object_image.astype(np.uint8), object_mask.astype(np.uint8)
        except Exception as e:
            # If any error occurs, return a placeholder image
            print(f"Warning: Error extracting object from COCO: {e}")
            placeholder = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            mask = np.ones((64, 64), dtype=np.uint8)
            return placeholder, mask
    
    def paste_object(
        self,
        scene_image: np.ndarray,
        object_image: np.ndarray,
        object_mask: np.ndarray,
        box: Tuple[int, int, int, int],
        blend_alpha: float = 0.8
    ) -> np.ndarray:
        """
        Paste object to specified position in scene image
        
        Args:
            scene_image: [H, W, 3] Scene image (RGB)
            object_image: [H_obj, W_obj, 3 or 4] Object image (RGB or RGBA)
            object_mask: [H_obj, W_obj] Object mask
            box: (x, y, w, h) Paste position
            blend_alpha: Blending transparency
            
        Returns:
            composite_image: [H, W, 3] Composite image
        """
        x, y, w, h = box
        H, W = scene_image.shape[:2]
        
        # Ensure scene image is in RGB format
        if scene_image.shape[2] != 3:
            if scene_image.shape[2] == 4:
                scene_image = scene_image[:, :, :3]
            else:
                raise ValueError(f"Unsupported scene image channels: {scene_image.shape[2]}")
        
        # Process object image: if RGBA, extract RGB and alpha
        if object_image.shape[2] == 4:
            # RGBA format, extract RGB and alpha channels
            object_rgb = object_image[:, :, :3]
            object_alpha = object_image[:, :, 3:4] / 255.0  # Normalize to [0,1]
            # If there is a mask, combine it
            if object_mask is not None:
                mask_2d = object_mask.astype(np.float32) / 255.0
                if mask_2d.ndim == 2:
                    mask_2d = mask_2d[:, :, np.newaxis]
                # Combine alpha channel and mask
                combined_mask = (object_alpha * mask_2d)
            else:
                combined_mask = object_alpha
        elif object_image.shape[2] == 3:
            # RGB format, use the provided mask
            object_rgb = object_image
            if object_mask is not None:
                mask_2d = object_mask.astype(np.float32) / 255.0
                if mask_2d.ndim == 2:
                    mask_2d = mask_2d[:, :, np.newaxis]
                combined_mask = mask_2d
            else:
                combined_mask = np.ones((object_image.shape[0], object_image.shape[1], 1), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported object image channels: {object_image.shape[2]}")
        
        # Resize object to match the box
        if w > 0 and h > 0:
            object_resized = cv2.resize(object_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_resized = cv2.resize(combined_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            return scene_image
        
        # Ensure mask has 3 channels (to match RGB)
        if mask_resized.ndim == 2:
            mask_resized = mask_resized[:, :, np.newaxis]
        if mask_resized.shape[2] == 1:
            mask_resized = np.repeat(mask_resized, 3, axis=2)
        
        # Ensure coordinates are within image bounds
        x_end = min(x + w, W)
        y_end = min(y + h, H)
        obj_w = x_end - x
        obj_h = y_end - y
        
        if obj_w <= 0 or obj_h <= 0:
            return scene_image
        
        object_crop = object_resized[:obj_h, :obj_w]
        mask_crop = mask_resized[:obj_h, :obj_w]
        
        if mask_crop.shape[2] != 3:
            if mask_crop.shape[2] == 1:
                mask_crop = np.repeat(mask_crop, 3, axis=2)
        
        composite = scene_image.copy().astype(np.float32)
        
        region = composite[y:y_end, x:x_end].astype(np.float32)
        object_float = object_crop.astype(np.float32)
        
        mask_weight = mask_crop * blend_alpha
        
        if mask_weight.shape[2] == 1:
            mask_weight = np.repeat(mask_weight, 3, axis=2)
        elif mask_weight.shape[2] != 3:
            mask_weight = mask_weight[:, :, :3]
        
        blended_region = region * (1 - mask_weight) + object_float * mask_weight
        composite[y:y_end, x:x_end] = blended_region
        
        # Ensure values are within [0, 255] range, maintain original image colors
        composite = np.clip(composite, 0, 255).astype(np.uint8)

        return composite

    def create_composite_mask(
        self,
        scene_shape: Tuple[int, int, int],
        box: Tuple[int, int, int, int],
        object_mask: np.ndarray
    ) -> np.ndarray:
        """
        Create composite mask: object position is white (255), background is black (0)

        Args:
            scene_shape: Scene image shape (H, W, 3)
            box: (x, y, w, h) Object box
            object_mask: Object mask

        Returns:
            composite_mask: [H, W] Composite mask with white object and black background
        """
        H, W = scene_shape[:2]
        composite_mask = np.zeros((H, W), dtype=np.uint8)

        x, y, w, h = box

        # Ensure coordinates are within valid range
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)

        if x2 <= x1 or y2 <= y1:
            return composite_mask

        # Resize object_mask to fit the box
        obj_h, obj_w = object_mask.shape[:2]
        if obj_h != h or obj_w != w:
            object_mask_resized = cv2.resize(object_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            object_mask_resized = object_mask

        # Adjust mask size to fit the actual placement area
        placed_w, placed_h = x2 - x1, y2 - y1
        if placed_w != w or placed_h != h:
            object_mask_resized = object_mask_resized[:placed_h, :placed_w]

        # Place object mask onto composite mask (255 for object, 0 for background)
        # Ensure object_mask is binary
        if object_mask_resized.max() <= 1.0:
            object_mask_binary = (object_mask_resized > 0.5).astype(np.uint8) * 255
        else:
            object_mask_binary = (object_mask_resized > 128).astype(np.uint8) * 255

        composite_mask[y1:y2, x1:x2] = object_mask_binary

        return composite_mask

    def generate_single_object_synthetic_image_with_provided_object(
        self,
        scene_image: np.ndarray,
        box: Tuple[int, int, int, int],
        object_image: np.ndarray,
        object_mask: np.ndarray,
        category_id: int,
        object_meta: Optional[Dict] = None
    ) -> Dict:
        """
        Generate synthetic image with single object using provided object image

        Args:
            scene_image: [H, W, 3] Scene image
            box: (x, y, w, h) Box coordinates
            object_image: [H, W, 4] Object image (RGBA)
            object_mask: [H, W] Object mask
            category_id: Category ID
            object_meta: Object metadata

        Returns:
            dict containing:
                - composite_image: Composite image
                - composite_mask: Composite mask
                - box: Box coordinates
                - category_id: Category ID
                - object_meta: Object metadata
        """
        composite_image = scene_image.copy()

        # Resize object to fit the box
        x, y, w, h = box
        obj_h, obj_w = object_image.shape[:2]

        # Maintain aspect ratio scaling
        scale = min(w / obj_w, h / obj_h) if obj_w > 0 and obj_h > 0 else 1.0
        new_w = int(obj_w * scale)
        new_h = int(obj_h * scale)

        if new_w > 0 and new_h > 0:
            obj_image_resized = cv2.resize(object_image, (new_w, new_h))
            obj_mask_resized = cv2.resize(object_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            # Update box to fit the actual object size
            box_updated = (x, y, new_w, new_h)

            composite_image = self.paste_object(
                composite_image, obj_image_resized, obj_mask_resized, box_updated
            )

            composite_mask = self.create_composite_mask(
                composite_image.shape, box_updated, obj_mask_resized
            )

            return {
                'composite_image': composite_image,
                'composite_mask': composite_mask,
                'box': box_updated,
                'object_image': obj_image_resized,
                'object_mask': obj_mask_resized,
                'category_id': category_id,
                'object_meta': object_meta if object_meta else {}
            }
        else:
            composite_mask = np.zeros(scene_image.shape[:2], dtype=np.uint8)
            return {
                'composite_image': scene_image.copy(),
                'composite_mask': composite_mask,
                'box': box,
                'object_image': None,
                'object_mask': None,
                'category_id': category_id,
                'object_meta': object_meta if object_meta else {}
            }

    def generate_single_object_synthetic_image(
        self,
        scene_image: np.ndarray,
        box: Tuple[int, int, int, int],
        coco_object_dataset=None,
        category_id: Optional[int] = None
    ) -> Dict:
        """
        Generate synthetic image with a single object
        
        Args:
            scene_image: [H, W, 3] Scene image
            box: (x, y, w, h) Box coordinates
            coco_object_dataset: COCO object dataset
            category_id: Category ID, random if None
            
        Returns:
            dict containing:
                - composite_image: Composite image
                - box: Box coordinates
                - object_image: Object image
                - object_mask: Object mask
                - category_id: Category ID
        """
        composite_image = scene_image.copy()
        
        # Extract object
        obj_meta = {}
        if coco_object_dataset is not None:
            extract_result = self.extract_object_from_coco_dataset(
                coco_object_dataset,
                category_id,
                return_info=True
            )
            if len(extract_result) == 3:
                obj_image, obj_mask, obj_meta = extract_result
            else:
                obj_image, obj_mask = extract_result
        else:
            obj_image, obj_mask = self.extract_object_from_coco(category_id)
        
        # Resize object to fit the box
        x, y, w, h = box
        obj_h, obj_w = obj_image.shape[:2]
        
        # Maintain aspect ratio scaling
        scale = min(w / obj_w, h / obj_h) if obj_w > 0 and obj_h > 0 else 1.0
        new_w = int(obj_w * scale)
        new_h = int(obj_h * scale)
        
        if new_w > 0 and new_h > 0:
            obj_image_resized = cv2.resize(obj_image, (new_w, new_h))
            obj_mask_resized = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            
            # Update box to fit the actual object size
            box_updated = (x, y, new_w, new_h)
            
            # Paste object
            composite_image = self.paste_object(
                composite_image, obj_image_resized, obj_mask_resized, box_updated
            )

            # Create composite mask
            composite_mask = self.create_composite_mask(
                composite_image.shape, box_updated, obj_mask_resized
            )

            return {
                'composite_image': composite_image,
                'composite_mask': composite_mask,
                'box': box_updated,
                'object_image': obj_image_resized,
                'object_mask': obj_mask_resized,
                'category_id': category_id if category_id else -1,
                'object_path': obj_meta.get('object_path') if obj_meta else None,
                'object_filename': Path(obj_meta['object_path']).name if obj_meta and obj_meta.get('object_path') else None
            }
        else:
            # If resizing fails, return the original image
            composite_mask = np.zeros(scene_image.shape[:2], dtype=np.uint8)
            return {
                'composite_image': scene_image.copy(),
                'composite_mask': composite_mask,
                'box': box,
                'object_image': None,
                'object_mask': None,
                'category_id': category_id if category_id else -1,
                'object_path': obj_meta.get('object_path') if obj_meta else None,
                'object_filename': Path(obj_meta['object_path']).name if obj_meta and obj_meta.get('object_path') else None
            }
    
    def generate_synthetic_image(
        self,
        scene_image: np.ndarray,
        colormap: np.ndarray,
        coco_object_dataset=None,
        category_ids: Optional[List[int]] = None
    ) -> Dict:
        """
        Generate synthetic image
        
        Args:
            scene_image: [H, W, 3] Scene image
            colormap: [H, W, 3] Segmentation color map
            coco_object_dataset: COCO object dataset
            category_ids: Optional list of category IDs, random if None
            
        Returns:
            dict containing:
                - composite_image: Composite image
                - boxes: List of (x, y, w, h) box coordinates
                - object_images: List of object images
                - object_masks: List of object masks
                - category_ids: List of category IDs
        """
        # Sample box positions
        boxes = self.sample_boxes_from_colormap(scene_image, colormap)
        
        composite_image = scene_image.copy()
        object_images = []
        object_masks = []
        used_category_ids = []
        
        for box in boxes:
            # Randomly select category
            category_id = random.choice(category_ids) if category_ids else None
            
            # Extract object
            if coco_object_dataset is not None:
                obj_image, obj_mask = self.extract_object_from_coco_dataset(coco_object_dataset, category_id)
            else:
                obj_image, obj_mask = self.extract_object_from_coco(category_id)
            used_category_ids.append(category_id if category_id else -1)
            
            # Resize object to fit the box
            x, y, w, h = box
            obj_h, obj_w = obj_image.shape[:2]
            
            # Maintain aspect ratio scaling
            scale = min(w / obj_w, h / obj_h)
            new_w = int(obj_w * scale)
            new_h = int(obj_h * scale)
            
            if new_w > 0 and new_h > 0:
                obj_image_resized = cv2.resize(obj_image, (new_w, new_h))
                obj_mask_resized = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                
                # Update box to fit the actual object size
                box_updated = (x, y, new_w, new_h)
                
                # Paste object
                composite_image = self.paste_object(
                    composite_image, obj_image_resized, obj_mask_resized, box_updated
                )
                
                object_images.append(obj_image_resized)
                object_masks.append(obj_mask_resized)
            else:
                object_images.append(None)
                object_masks.append(None)
        
        return {
            'composite_image': composite_image,
            'boxes': boxes,
            'object_images': object_images,
            'object_masks': object_masks,
            'category_ids': used_category_ids
        }
"""
训练过程可视化工具
用于保存和可视化训练过程中的图像
"""

import os
import numpy as np
import torch
import cv2
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Optional, Tuple
import torchvision.utils as vutils


def save_synthetic_images(
    synthetic_images: List[np.ndarray],
    real_images: List[np.ndarray],
    discriminator_scores: Optional[torch.Tensor],
    output_dir: Path,
    epoch: int,
    batch_idx: int,
    max_images: int = 4
):
    """
    保存合成图像和真实图像的对比
    
    Args:
        synthetic_images: List of [H, W, 3] 合成图像
        real_images: List of [H, W, 3] 真实图像
        discriminator_scores: [B] 判别器分数
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
        max_images: 最多保存的图像数量
    """
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations' / f'epoch_{epoch:04d}'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    num_images = min(len(synthetic_images), len(real_images), max_images)
    
    fig, axes = plt.subplots(num_images, 2, figsize=(10, 5 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_images):
        # 合成图像
        synth_img = synthetic_images[i]
        if isinstance(synth_img, torch.Tensor):
            synth_img = synth_img.cpu().numpy()
        
        # 检查格式并转换
        is_chw = len(synth_img.shape) == 3 and synth_img.shape[0] == 3
        
        # 如果是CHW格式，先转换为HWC
        if is_chw:
            synth_img = synth_img.transpose(1, 2, 0)
        
        # 处理数据类型和值范围
        # 合成图像通常已经是uint8格式的HWC数组，但需要确保
        if synth_img.dtype != np.uint8:
            # 如果是浮点数，检查范围
            if synth_img.max() <= 1.0 and synth_img.min() >= 0:
                # [0, 1] 范围，转换为 [0, 255]
                synth_img = (synth_img * 255.0).astype(np.uint8)
            elif synth_img.max() > 1.0:
                # 可能已经是 [0, 255] 范围，直接转换
                synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
            else:
                # 有负值或其他情况，先裁剪到合理范围
                synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
        else:
            # 已经是uint8，确保值在范围内
            synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
        
        # 确保是3通道RGB图像
        if len(synth_img.shape) == 2:
            synth_img = np.stack([synth_img] * 3, axis=-1)
        elif len(synth_img.shape) == 3 and synth_img.shape[2] > 3:
            synth_img = synth_img[:, :, :3]
        
        axes[i, 0].imshow(synth_img)
        axes[i, 0].set_title(f'Synthetic Image {i}')
        axes[i, 0].axis('off')
        
        if discriminator_scores is not None and i < len(discriminator_scores):
            score = discriminator_scores[i].item() if isinstance(discriminator_scores[i], torch.Tensor) else discriminator_scores[i]
            axes[i, 0].text(0.02, 0.98, f'Score: {score:.4f}', 
                           transform=axes[i, 0].transAxes,
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 真实图像
        real_img = real_images[i]
        if isinstance(real_img, torch.Tensor):
            real_img = real_img.cpu().numpy()
        
        # 检查是否是归一化的图像（有负值或值不在[0,1]范围）
        # 归一化参数：mean=[0.440, 0.440, 0.440], std=[0.320, 0.319, 0.318]
        # 先检查格式，通常是CHW格式
        is_chw = len(real_img.shape) == 3 and real_img.shape[0] == 3
        
        # 检查是否归一化（归一化后的值可能有负数）
        is_normalized = real_img.min() < -0.5 or (real_img.max() > 2.0 and real_img.min() < 0)
        
        if is_normalized:
            # 反归一化（在CHW格式下）
            mean = np.array([0.440, 0.440, 0.440]).reshape(3, 1, 1)
            std = np.array([0.320, 0.319, 0.318]).reshape(3, 1, 1)
            real_img = real_img * std + mean
        
        # 确保是HWC格式
        if is_chw:
            real_img = real_img.transpose(1, 2, 0)
        
        # 转换为uint8并确保在[0, 255]范围内
        if real_img.dtype != np.uint8:
            # 确保值在[0, 1]范围内，然后转换为[0, 255]
            real_img = np.clip(real_img, 0, 1)
            real_img = (real_img * 255.0).astype(np.uint8)
        else:
            real_img = np.clip(real_img, 0, 255).astype(np.uint8)
        
        axes[i, 1].imshow(real_img)
        axes[i, 1].set_title(f'Real Image {i}')
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(vis_dir / f'batch_{batch_idx:04d}_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_synthetic_images_with_boxes(
    synthetic_images: List[np.ndarray],
    real_images: List[np.ndarray],
    discriminator_scores: Optional[torch.Tensor],
    output_dir: Path,
    epoch: int,
    batch_idx: int,
    all_sampled_boxes: Optional[List[Dict]] = None,
    max_images: int = 4,
    show_all_boxes: bool = True
):
    """
    保存合成图像和真实图像的对比（带采样框可视化）
    这是save_synthetic_images的增强版本，会显示所有采样的框和选中的框
    
    Args:
        synthetic_images: List of [H, W, 3] 合成图像
        real_images: List of [H, W, 3] 真实图像
        discriminator_scores: [B] 判别器分数
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
        all_sampled_boxes: List of dict, 每个dict包含 'all_boxes', 'selected_box', 'selected_box_idx'
        max_images: 最多保存的图像数量
    """
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations' / f'epoch_{epoch:04d}'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    num_images = min(len(synthetic_images), len(real_images), max_images)
    
    fig, axes = plt.subplots(num_images, 2, figsize=(10, 5 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_images):
        # 合成图像
        synth_img = synthetic_images[i]
        if isinstance(synth_img, torch.Tensor):
            synth_img = synth_img.cpu().numpy()
        
        # 检查格式并转换
        is_chw = len(synth_img.shape) == 3 and synth_img.shape[0] == 3
        
        # 如果是CHW格式，先转换为HWC
        if is_chw:
            synth_img = synth_img.transpose(1, 2, 0)
        
        # 处理数据类型和值范围
        if synth_img.dtype != np.uint8:
            if synth_img.max() <= 1.0 and synth_img.min() >= 0:
                synth_img = (synth_img * 255.0).astype(np.uint8)
            elif synth_img.max() > 1.0:
                synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
            else:
                synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
        else:
            synth_img = np.clip(synth_img, 0, 255).astype(np.uint8)
        
        # 确保是3通道RGB图像
        if len(synth_img.shape) == 2:
            synth_img = np.stack([synth_img] * 3, axis=-1)
        elif len(synth_img.shape) == 3 and synth_img.shape[2] > 3:
            synth_img = synth_img[:, :, :3]
        
        # 先绘制图像
        axes[i, 0].imshow(synth_img)
        
        # 然后在图像上绘制采样的框
        if all_sampled_boxes is not None and i < len(all_sampled_boxes):
            box_info = all_sampled_boxes[i]
            all_boxes = box_info.get('all_boxes', [])
            box_scores = box_info.get('box_scores', [])
            selected_box = box_info.get('selected_box', None)
            top_k_indices = box_info.get('top_k_indices', [])
            bottom_k_indices = box_info.get('bottom_k_indices', [])

            if show_all_boxes and len(all_boxes) > 0:
                # 显示所有框的模式
                if len(box_scores) > 0 and len(box_scores) == len(all_boxes):
                    # 计算全局得分范围用于归一化颜色深浅
                    global_min, global_max = min(box_scores), max(box_scores)
                    global_range = global_max - global_min if global_max > global_min else 1.0

                    # 为每个框绘制基于得分的颜色
                    for idx, (box, score) in enumerate(zip(all_boxes, box_scores)):
                        if box is not None:
                            x, y, w, h = box
                            # 在全局范围内归一化得分到[0, 1]
                            normalized_score = (score - global_min) / global_range if global_range > 0 else 0.5
                            normalized_score = max(0.0, min(1.0, normalized_score))

                            # 根据得分选择颜色：高分为蓝色系，低分为红色系
                            if normalized_score >= 0.5:
                                # 高分用蓝色
                                alpha = 0.4 + 0.4 * (normalized_score - 0.5) * 2  # 0.4到1.0
                                blue_intensity = 100 + int(155 * (normalized_score - 0.5) * 2)
                                color = (0.0, 0.0, blue_intensity / 255.0)
                                linewidth = 1 + int(normalized_score * 2)  # 1-3
                            else:
                                # 低分用红色
                                alpha = 0.4 + 0.4 * normalized_score * 2  # 0.4到1.0
                                red_intensity = 100 + int(155 * normalized_score * 2)
                                color = (red_intensity / 255.0, 0.0, 0.0)
                                linewidth = 1 + int(normalized_score * 2)  # 1-3

                            rect = patches.Rectangle((x, y), w, h, linewidth=linewidth,
                                                    edgecolor=color, facecolor='none',
                                                    linestyle='-', alpha=alpha)
                            axes[i, 0].add_patch(rect)

                            # 添加得分标签（只显示分数到小数点后3位以节省空间）
                            fontsize = 6 if len(all_boxes) > 15 else 7
                            axes[i, 0].text(x, y-5, f'{score:.3f}', color=color, fontsize=fontsize,
                                           weight='bold', bbox=dict(boxstyle='round,pad=0.1',
                                           facecolor='white', alpha=0.6))
                else:
                    # 如果没有分数信息，显示所有框为灰色
                    for box in all_boxes:
                        if box is not None:
                            x, y, w, h = box
                            rect = patches.Rectangle((x, y), w, h, linewidth=1,
                                                    edgecolor='gray', facecolor='none',
                                                    linestyle='-', alpha=0.6)
                            axes[i, 0].add_patch(rect)
            else:
                # 原有的显示top-k和bottom-k框的模式
                # 计算得分范围用于归一化颜色深浅
                if len(box_scores) > 0 and len(box_scores) == len(all_boxes):
                    # 分别计算top-k和bottom-k的得分范围
                    top_k_scores = [box_scores[idx] for idx in top_k_indices if idx < len(box_scores)]
                    bottom_k_scores = [box_scores[idx] for idx in bottom_k_indices if idx < len(box_scores)]

                    if len(top_k_scores) > 0:
                        top_min, top_max = min(top_k_scores), max(top_k_scores)
                        top_range = top_max - top_min if top_max > top_min else 1.0
                    else:
                        top_min, top_max, top_range = 0.0, 1.0, 1.0

                    if len(bottom_k_scores) > 0:
                        bottom_min, bottom_max = min(bottom_k_scores), max(bottom_k_scores)
                        bottom_range = bottom_max - bottom_min if bottom_max > bottom_min else 1.0
                    else:
                        bottom_min, bottom_max, bottom_range = 0.0, 1.0, 1.0
                else:
                    top_min, top_max, top_range = 0.0, 1.0, 1.0
                    bottom_min, bottom_max, bottom_range = 0.0, 1.0, 1.0
  
                # 绘制top-k框（用蓝色，深浅表示得分高低，得分越高颜色越深）
                for idx in top_k_indices:
                    if idx < len(all_boxes) and all_boxes[idx] is not None:
                        box = all_boxes[idx]
                        x, y, w, h = box
                        score = box_scores[idx] if idx < len(box_scores) else 0.0
                        # 在top-k范围内归一化得分到[0, 1]
                        normalized_score = (score - top_min) / top_range if top_range > 0 else 0.5
                        normalized_score = max(0.0, min(1.0, normalized_score))  # 限制在[0,1]
                        # 蓝色，alpha和颜色深浅随得分增加而增加（0.6到1.0），得分越高颜色越深
                        alpha = 0.6 + 0.4 * normalized_score
                        # 使用RGB颜色，蓝色深浅变化（从浅蓝到深蓝）
                        blue_intensity = 100 + int(155 * normalized_score)  # 100-255
                        color = (0.0, 0.0, blue_intensity / 255.0)
                        rect = patches.Rectangle((x, y), w, h, linewidth=2,
                                                edgecolor=color, facecolor='none',
                                                linestyle='-', alpha=alpha)
                        axes[i, 0].add_patch(rect)
                        # 添加得分标签
                        axes[i, 0].text(x, y-5, f'{score:.4f}', color='blue', fontsize=7,
                                       weight='bold', bbox=dict(boxstyle='round',
                                       facecolor='white', alpha=0.7))
                  # 绘制bottom-k框（用红色，深浅表示得分高低，得分越高颜色越深）
                for idx in bottom_k_indices:
                    if idx < len(all_boxes) and all_boxes[idx] is not None:
                        box = all_boxes[idx]
                        x, y, w, h = box
                        score = box_scores[idx] if idx < len(box_scores) else 0.0
                        # 在bottom-k范围内归一化得分到[0, 1]
                        normalized_score = (score - bottom_min) / bottom_range if bottom_range > 0 else 0.5
                        normalized_score = max(0.0, min(1.0, normalized_score))  # 限制在[0,1]
                        # 红色，alpha和颜色深浅随得分增加而增加（0.6到1.0），得分越高颜色越深
                        alpha = 0.6 + 0.4 * normalized_score
                        # 使用RGB颜色，红色深浅变化（从浅红到深红）
                        red_intensity = 100 + int(155 * normalized_score)  # 100-255
                        color = (red_intensity / 255.0, 0.0, 0.0)
                        rect = patches.Rectangle((x, y), w, h, linewidth=2,
                                                edgecolor=color, facecolor='none',
                                                linestyle='--', alpha=alpha)
                        axes[i, 0].add_patch(rect)
                        # 添加得分标签
                        axes[i, 0].text(x, y-5, f'{score:.4f}', color='red', fontsize=7,
                                       weight='bold', bbox=dict(boxstyle='round',
                                       facecolor='white', alpha=0.7))

                # 绘制选中的框（得分最高的，用绿色，实线，更粗）
                if selected_box is not None:
                    x, y, w, h = selected_box
                    rect = patches.Rectangle((x, y), w, h, linewidth=3,
                                            edgecolor='green', facecolor='none',
                                            linestyle='-', alpha=1.0)
                    axes[i, 0].add_patch(rect)
                    # 添加标签
                    selected_score = box_info.get('selected_box_score', 0.0)
                    axes[i, 0].text(x, y-5, f'Best: {selected_score:.4f}', color='green', fontsize=8,
                                   weight='bold', bbox=dict(boxstyle='round',
                                   facecolor='white', alpha=0.8))
        
            if show_all_boxes and len(all_boxes) > 0:
                axes[i, 0].set_title(f'Synthetic Image {i} (All {len(all_boxes)} boxes: Blue=High, Red=Low scores)')
            else:
                axes[i, 0].set_title(f'Synthetic Image {i} (Blue: Top-k, Red: Bottom-k, Green: Best)')
        axes[i, 0].axis('off')
        
        if discriminator_scores is not None and i < len(discriminator_scores):
            score = discriminator_scores[i].item() if isinstance(discriminator_scores[i], torch.Tensor) else discriminator_scores[i]
            axes[i, 0].text(0.02, 0.98, f'Score: {score:.4f}', 
                           transform=axes[i, 0].transAxes,
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 真实图像
        real_img = real_images[i]
        if isinstance(real_img, torch.Tensor):
            real_img = real_img.cpu().numpy()
        
        # 检查是否是归一化的图像
        is_chw = len(real_img.shape) == 3 and real_img.shape[0] == 3
        is_normalized = real_img.min() < -0.5 or (real_img.max() > 2.0 and real_img.min() < 0)
        
        if is_normalized:
            mean = np.array([0.440, 0.440, 0.440]).reshape(3, 1, 1)
            std = np.array([0.320, 0.319, 0.318]).reshape(3, 1, 1)
            real_img = real_img * std + mean
        
        if is_chw:
            real_img = real_img.transpose(1, 2, 0)
        
        if real_img.dtype != np.uint8:
            real_img = np.clip(real_img, 0, 1)
            real_img = (real_img * 255.0).astype(np.uint8)
        else:
            real_img = np.clip(real_img, 0, 255).astype(np.uint8)
        
        axes[i, 1].imshow(real_img)
        axes[i, 1].set_title(f'Real Image {i}')
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(vis_dir / f'batch_{batch_idx:04d}_comparison_with_boxes.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_synthetic_generation_process(
    scene_image: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    object_images: List[np.ndarray],
    composite_image: np.ndarray,
    output_dir: Path,
    epoch: int,
    batch_idx: int,
    sample_idx: int
):
    """
    保存合成图像生成过程（场景+物体+合成结果）
    
    Args:
        scene_image: [H, W, 3] 原始场景图像
        boxes: List of (x, y, w, h) box坐标
        object_images: List of 物体图像
        composite_image: [H, W, 3] 合成图像
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
        sample_idx: 样本索引
    """
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations' / f'epoch_{epoch:04d}' / 'synthetic_process'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 原始场景图像
    scene_img = scene_image.copy()
    if scene_img.dtype != np.uint8:
        if scene_img.max() <= 1.0:
            scene_img = scene_img * 255.0
        scene_img = np.clip(scene_img, 0, 255).astype(np.uint8)
    else:
        scene_img = np.clip(scene_img, 0, 255).astype(np.uint8)
    
    axes[0, 0].imshow(scene_img)
    axes[0, 0].set_title('Original Scene')
    axes[0, 0].axis('off')
    
    # 在场景上绘制box
    scene_with_boxes = scene_img.copy()
    for box in boxes[:5]:  # 最多显示5个box
        x, y, w, h = box
        rect = patches.Rectangle((x, y), w, h, linewidth=2, 
                                edgecolor='red', facecolor='none')
        axes[0, 0].add_patch(rect)
    
    # 物体图像（显示前几个）
    num_objects = min(len(object_images), 4)
    if num_objects > 0:
        for i in range(num_objects):
            obj_img = object_images[i]
            if obj_img is None:
                continue
            if isinstance(obj_img, torch.Tensor):
                obj_img = obj_img.cpu().numpy()
            
            # 确保是HWC格式
            if len(obj_img.shape) == 3 and obj_img.shape[0] == 3:  # CHW格式
                obj_img = obj_img.transpose(1, 2, 0)
            
            # 转换为uint8并确保在[0, 255]范围内
            if obj_img.dtype != np.uint8:
                if obj_img.max() <= 1.0:
                    obj_img = obj_img * 255.0
                obj_img = np.clip(obj_img, 0, 255).astype(np.uint8)
            else:
                obj_img = np.clip(obj_img, 0, 255).astype(np.uint8)
            
            row = i // 2
            col = (i % 2) + 1
            if row < 2 and col < 2:
                axes[row, col].imshow(obj_img)
                axes[row, col].set_title(f'Object {i+1}')
                axes[row, col].axis('off')
    
    # 合成图像
    composite = composite_image.copy()
    if composite.dtype != np.uint8:
        if composite.max() <= 1.0:
            composite = composite * 255.0
        composite = np.clip(composite, 0, 255).astype(np.uint8)
    else:
        composite = np.clip(composite, 0, 255).astype(np.uint8)
    
    # 如果还有空间，显示合成图像
    if num_objects < 3:
        axes[1, 1].imshow(composite)
        axes[1, 1].set_title('Composite Result')
        axes[1, 1].axis('off')
    else:
        # 创建新的子图显示合成结果
        fig2, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.imshow(composite)
        ax.set_title('Composite Result')
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(vis_dir / f'batch_{batch_idx:04d}_sample_{sample_idx}_composite.png', 
                   dpi=150, bbox_inches='tight')
        plt.close(fig2)
    
    plt.tight_layout()
    plt.savefig(vis_dir / f'batch_{batch_idx:04d}_sample_{sample_idx}_process.png', 
               dpi=150, bbox_inches='tight')
    plt.close()


def save_discriminator_features(
    synthetic_features: torch.Tensor,
    real_features: torch.Tensor,
    output_dir: Path,
    epoch: int,
    batch_idx: int
):
    """
    可视化判别器特征分布（使用t-SNE或PCA降维）
    
    Args:
        synthetic_features: [B, D] 合成图像特征
        real_features: [B, D] 真实图像特征
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
    """
    try:
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
    except ImportError:
        # sklearn 未安装，静默跳过特征可视化（这是可选的）
        return
    
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations' / f'epoch_{epoch:04d}' / 'features'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # 转换为numpy
    if isinstance(synthetic_features, torch.Tensor):
        synth_feat = synthetic_features.detach().cpu().numpy()
    else:
        synth_feat = synthetic_features
    
    if isinstance(real_features, torch.Tensor):
        real_feat = real_features.cpu().numpy()
    else:
        real_feat = real_features
    
    # 合并特征
    all_features = np.vstack([synth_feat, real_feat])
    labels = np.array(['Synthetic'] * len(synth_feat) + ['Real'] * len(real_feat))
    
    # 如果特征维度太高，先用PCA降维
    if all_features.shape[1] > 8:  # 限制为min(n_samples, n_features)=8
        pca = PCA(n_components=min(8, all_features.shape[1]))
        all_features = pca.fit_transform(all_features)
    
    # t-SNE降维到2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_features)-1))
    features_2d = tsne.fit_transform(all_features)
    
    # 可视化
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    synth_mask = labels == 'Synthetic'
    real_mask = labels == 'Real'
    
    ax.scatter(features_2d[synth_mask, 0], features_2d[synth_mask, 1], 
              c='red', label='Synthetic', alpha=0.6, s=50)
    ax.scatter(features_2d[real_mask, 0], features_2d[real_mask, 1], 
              c='blue', label='Real', alpha=0.6, s=50)
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title(f'Feature Distribution (Epoch {epoch}, Batch {batch_idx})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(vis_dir / f'batch_{batch_idx:04d}_features.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_loss_curves(
    loss_history: Dict[str, List[float]],
    output_dir: Path,
    epoch: int
):
    """
    保存损失曲线
    
    Args:
        loss_history: Dict of loss names to lists of values
        output_dir: 输出目录
        epoch: 当前epoch
    """
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations' / 'loss_curves'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (loss_name, values) in enumerate(loss_history.items()):
        if idx >= 4:
            break
        ax = axes[idx]
        ax.plot(values, label=loss_name)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title(loss_name)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(vis_dir / f'epoch_{epoch:04d}_losses.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_feature_maps(
    feature_maps: torch.Tensor,
    output_dir: Path,
    filename: str,
    num_channels: int = 16,
    save_original_size: bool = False
):
    """
    保存特征图

    Args:
        feature_maps: [B, C, H, W] 特征图
        output_dir: 输出目录
        filename: 文件名（不带扩展名）
        num_channels: 要显示的通道数量
        save_original_size: 是否保存原始尺寸
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    B, C, H, W = feature_maps.shape

    # 归一化特征图
    feature_maps = feature_maps.detach().cpu()
    feature_maps = (feature_maps - feature_maps.min()) / (feature_maps.max() - feature_maps.min() + 1e-8)

    # 选择要显示的通道
    if num_channels > C:
        num_channels = C

    # 创建网格
    grid_h = int(np.ceil(np.sqrt(num_channels)))
    grid_w = int(np.ceil(num_channels / grid_h))

    # 调整特征图大小以便显示
    if H > 256 or W > 256:
        resized_features = F.interpolate(feature_maps[:, :num_channels], size=(256, 256), mode='bilinear', align_corners=False)
    else:
        resized_features = feature_maps[:, :num_channels]

    # 创建网格
    grid = vutils.make_grid(resized_features, nrow=grid_w, padding=2, pad_value=1.0, normalize=True)

    # 转换为numpy数组
    grid_np = grid.permute(1, 2, 0).numpy()
    grid_np = (grid_np * 255).astype(np.uint8)

    # 处理通道数：如果是3通道或4通道，直接保存；如果是多通道，保存为灰度图
    if grid_np.shape[2] == 3:
        # 3通道RGB图像
        cv2.imwrite(str(output_dir / f'{filename}_feature_grid.jpg'), cv2.cvtColor(grid_np, cv2.COLOR_RGB2BGR))
    elif grid_np.shape[2] == 4:
        # 4通道RGBA图像
        cv2.imwrite(str(output_dir / f'{filename}_feature_grid.jpg'), cv2.cvtColor(grid_np, cv2.COLOR_RGBA2BGR))
    else:
        # 多通道特征图：转换为灰度图或分别保存
        if grid_np.shape[2] <= 8:
            # 如果通道数较少，转换为灰度图
            gray_grid = np.zeros((grid_np.shape[0], grid_np.shape[1]), dtype=np.uint8)
            for i in range(grid_np.shape[2]):
                gray_grid = np.maximum(gray_grid, grid_np[:, :, i])
            cv2.imwrite(str(output_dir / f'{filename}_feature_grid.jpg'), gray_grid)
        else:
            # 如果通道数很多，只保存前3个通道作为RGB
            rgb_grid = grid_np[:, :, :3]
            cv2.imwrite(str(output_dir / f'{filename}_feature_grid.jpg'), cv2.cvtColor(rgb_grid, cv2.COLOR_RGB2BGR))

    # 保存单个通道
    if num_channels <= 25:  # 如果通道数不多，保存单个通道
        for i in range(min(num_channels, C)):
            channel_img = feature_maps[0, i].numpy()
            channel_img = (channel_img * 255).astype(np.uint8)
            cv2.imwrite(str(output_dir / f'{filename}_channel_{i:02d}.jpg'), channel_img)

    # 保存原始尺寸的灰度图
    if save_original_size:
        first_channel = feature_maps[0, 0].numpy()
        cv2.imwrite(str(output_dir / f'{filename}_original_size.jpg'), first_channel)


def save_discriminator_features_with_filenames(
    discriminator,
    real_images: List[torch.Tensor],
    synthetic_images: List[torch.Tensor],
    real_filenames: List[str],
    synthetic_filenames: List[str],
    output_dir: Path,
    epoch: int,
    batch_idx: int,
    feature_layer: str = 'layer4'
):
    """
    保存Fishyscape真实图像和合成图像的特征图，保持原文件名

    Args:
        discriminator: 判别器模型
        real_images: 真实图像列表
        synthetic_images: 合成图像列表
        real_filenames: 真实图像文件名列表
        synthetic_filenames: 合成图像文件名列表
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
        feature_layer: 特征提取层
    """
    output_dir = Path(output_dir)
    features_dir = output_dir / 'feature_maps' / f'epoch_{epoch:04d}'
    features_dir.mkdir(parents=True, exist_ok=True)

    # 保存真实图像特征图
    if len(real_images) > 0 and len(real_filenames) > 0:
        with torch.no_grad():
            for i, (img, filename) in enumerate(zip(real_images, real_filenames)):
                if i >= 4:  # 最多保存4个
                    break

                # 转换为tensor格式
                if isinstance(img, np.ndarray):
                    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                    img_tensor = img_tensor.unsqueeze(0)
                else:
                    img_tensor = img.unsqueeze(0)

                # 提取特征图
                features, feature_maps = discriminator.extract_features(
                    img_tensor, return_features=True, feature_layer=feature_layer
                )

                # 获取文件名（不含扩展名）
                base_filename = Path(filename).stem

                # 保存特征图
                save_feature_maps(
                    feature_maps,
                    features_dir / 'real',
                    f'real_{base_filename}_{i}',
                    num_channels=min(16, feature_maps.shape[1])
                )

    # 保存合成图像特征图
    if len(synthetic_images) > 0 and len(synthetic_filenames) > 0:
        with torch.no_grad():
            for i, (img, filename) in enumerate(zip(synthetic_images, synthetic_filenames)):
                if i >= 4:  # 最多保存4个
                    break

                # 转换为tensor格式
                if isinstance(img, np.ndarray):
                    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                    img_tensor = img_tensor.unsqueeze(0)
                else:
                    img_tensor = img.unsqueeze(0)

                # 提取特征图
                features, feature_maps = discriminator.extract_features(
                    img_tensor, return_features=True, feature_layer=feature_layer
                )

                # 获取文件名（不含扩展名）
                base_filename = Path(filename).stem

                # 保存特征图
                save_feature_maps(
                    feature_maps,
                    features_dir / 'synthetic',
                    f'synthetic_{base_filename}_{i}',
                    num_channels=min(16, feature_maps.shape[1])
                )


def save_best_worst_feature_maps(
    discriminator,
    real_images: List[torch.Tensor],
    synthetic_images: List[torch.Tensor],
    synthetic_scores: torch.Tensor,
    synthetic_filenames: List[str],
    output_dir: Path,
    epoch: int,
    batch_idx: int,
    feature_layer: str = 'layer4',
    num_to_save: int = 2
):
    """
    保存最好和最坏合成图像的特征图

    Args:
        discriminator: 判别器模型
        real_images: 真实图像列表
        synthetic_images: 合成图像列表
        synthetic_scores: 合成图像分数
        synthetic_filenames: 合成图像文件名列表
        output_dir: 输出目录
        epoch: 当前epoch
        batch_idx: 当前batch索引
        feature_layer: 特征提取层
        num_to_save: 每种要保存的数量
    """
    output_dir = Path(output_dir)
    features_dir = output_dir / 'feature_maps' / f'epoch_{epoch:04d}'
    best_worst_dir = features_dir / 'best_worst'
    best_worst_dir.mkdir(parents=True, exist_ok=True)

    # 转换为numpy数组
    scores_np = synthetic_scores.detach().cpu().numpy()

    # 获取最好和最坏的索引
    num_total = min(len(scores_np), len(synthetic_images), len(synthetic_filenames))

    if num_total >= 2:
        # 获取最好和最坏的索引
        best_indices = np.argsort(scores_np)[-num_to_save:][::-1]  # 最好的
        worst_indices = np.argsort(scores_np)[:num_to_save]       # 最坏的

        # 合并索引
        selected_indices = np.concatenate([best_indices, worst_indices])

        with torch.no_grad():
            for idx, selected_idx in enumerate(selected_indices):
                if selected_idx >= len(synthetic_images) or selected_idx >= len(synthetic_filenames):
                    continue

                img = synthetic_images[selected_idx]
                filename = synthetic_filenames[selected_idx]
                score = scores_np[selected_idx]
                is_best = selected_idx in best_indices

                # 转换为tensor格式
                if isinstance(img, np.ndarray):
                    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                    img_tensor = img_tensor.unsqueeze(0)
                else:
                    img_tensor = img.unsqueeze(0)

                # 提取特征图
                features, feature_maps = discriminator.extract_features(
                    img_tensor, return_features=True, feature_layer=feature_layer
                )

                # 获取文件名（不含扩展名）
                base_filename = Path(filename).stem

                # 确定类别
                category = 'best' if is_best else 'worst'

                # 保存特征图，使用原始文件名
                save_feature_maps(
                    feature_maps,
                    best_worst_dir,
                    f'{category}_{base_filename}_score_{score:.3f}',
                    num_channels=min(16, feature_maps.shape[1])
                )
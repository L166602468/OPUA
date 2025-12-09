# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import logging

import numpy as np
import torch
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.projects.point_rend import ColorAugSSDTransform
from detectron2.structures import BitMasks, Instances

__all__ = ["MaskFormerSemanticDatasetMapperBinary"]

logger = logging.getLogger(__name__)


class MaskFormerSemanticDatasetMapperBinary:
    """
    数据集mapper，用于处理二值化mask（0=正常，255=异常）
    将二值化mask转换为语义分割格式：
    - 0 -> 正常类别（0-18，根据实际类别）
    - 255 -> 异常类别（19）
    """

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        augmentations,
        image_format,
        ignore_label,
        size_divisibility,
        num_classes=20,
    ):
        """
        Args:
            is_train: 是否为训练模式
            augmentations: 数据增强
            image_format: 图像格式
            ignore_label: 忽略标签
            size_divisibility: 尺寸对齐
            num_classes: 类别数（包括异常类别）
        """
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility
        self.num_classes = num_classes
        
        logger.info(f"[MaskFormerSemanticDatasetMapperBinary] num_classes={num_classes}")

    @classmethod
    def from_config(cls, cfg, is_train=True):
        # 构建数据增强
        augs = [T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TRAIN, cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING)]
        if is_train:
            augs.append(T.RandomFlip())
        augs.append(T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TRAIN, cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING))
        augs.append(T.ResizeWithPad(cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TRAIN))

        ret = {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg.INPUT.FORMAT,
            "ignore_label": cfg.INPUT.IGNORE_LABEL,
            "size_divisibility": cfg.INPUT.SIZE_DIVISIBILITY,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
        }
        return ret

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict: 包含图像和标签信息的字典
        Returns:
            dict: 处理后的数据字典
        """
        assert self.is_train, "MaskFormerSemanticDatasetMapperBinary should only be used for training!"

        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        # 读取语义分割标签（二值化mask：0=正常，255=异常）
        sem_seg_file_name = dataset_dict.get("sem_seg_file_name")
        if sem_seg_file_name:
            sem_seg_gt = utils.read_image(sem_seg_file_name).astype("double")
        else:
            sem_seg_gt = None

        if sem_seg_gt is None:
            raise ValueError(
                "Cannot find 'sem_seg_file_name' for semantic segmentation dataset {}.".format(
                    dataset_dict.get("file_name", "")
                )
            )

        # 将二值化mask转换为类别标签
        # 0 -> 0 (正常类别，这里我们假设所有正常区域都是类别0，实际可以根据需要调整)
        # 255 -> 19 (异常类别)
        sem_seg_gt = sem_seg_gt.astype(np.int64)
        # 创建类别mask：0保持为0，255转换为19
        sem_seg_gt[sem_seg_gt == 255] = self.num_classes - 1  # 异常类别索引
        # 0保持为0（正常类别）

        # 应用数据增强
        aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        image = aug_input.image
        sem_seg_gt = aug_input.sem_seg

        # 转换为tensor
        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if sem_seg_gt is not None:
            sem_seg_gt = torch.as_tensor(sem_seg_gt.astype("long"))

        # 尺寸对齐
        if self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            padding_size = (
                0,
                self.size_divisibility - image_size[1],
                0,
                self.size_divisibility - image_size[0],
            )
            image = F.pad(image, padding_size, value=128).contiguous()
            if sem_seg_gt is not None:
                sem_seg_gt = F.pad(sem_seg_gt, padding_size, value=self.ignore_label).contiguous()

        image_shape = (image.shape[-2], image.shape[-1])
        dataset_dict["image"] = image

        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = sem_seg_gt.long()

        # 创建实例（用于mask匹配）
        if sem_seg_gt is not None:
            sem_seg_gt = sem_seg_gt.numpy()
            instances = Instances(image_shape)
            classes = np.unique(sem_seg_gt)
            classes = classes[classes != self.ignore_label]
            instances.gt_classes = torch.tensor(classes, dtype=torch.int64)

            masks = []
            for class_id in classes:
                masks.append(sem_seg_gt == class_id)

            if len(masks) == 0:
                instances.gt_masks = torch.zeros((0, sem_seg_gt.shape[-2], sem_seg_gt.shape[-1]))
            else:
                instances.gt_masks = BitMasks(
                    torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks])
                )
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
            dataset_dict["instances"] = instances

        return dataset_dict
























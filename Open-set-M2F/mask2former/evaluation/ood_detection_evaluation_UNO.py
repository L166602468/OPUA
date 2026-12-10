# Copyright (c) Facebook, Inc. and its affiliates.
import itertools
import json
import logging
import numpy as np
import os
from collections import OrderedDict
from typing import Optional, Union
import pycocotools.mask as mask_util
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_curve, auc, f1_score, precision_score, recall_score
import h5py

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.utils.file_io import PathManager

from detectron2.evaluation import DatasetEvaluator
from torchvision.utils import save_image
import torch.nn.functional as F
# from mask2former.utils import colorize_labels
import matplotlib.pyplot as plt

_CV2_IMPORTED = True
try:
    import cv2  # noqa
except ImportError:
    # OpenCV is an optional dependency at the moment
    _CV2_IMPORTED = False


def load_image_into_numpy_array(
    filename: str,
    copy: bool = False,
    dtype: Optional[Union[np.dtype, str]] = None,
) -> np.ndarray:
    with PathManager.open(filename, "rb") as f:
        array = np.array(Image.open(f), copy=copy, dtype=dtype)
    return array


def calculate_stat(conf, gt):
    fpr, tpr, threshold = roc_curve(gt, conf)
    fpr = np.array(fpr)
    tpr = np.array(tpr)
    threshold = np.array(threshold)

    roc_auc = auc(fpr, tpr)
    
    # FPR@TPR95: 当TPR=0.95时的FPR值
    if len(fpr[tpr >= 0.95]) > 0:
        fpr_best = fpr[tpr >= 0.95][0]
        tau = threshold[tpr >= 0.95][0]
    else:
        fpr_best = 1.0
        tau = threshold[-1] if len(threshold) > 0 else 0.0
    
    return roc_auc, fpr_best, tau

def calculate_auiou(ood_scores, gt_masks, thresholds=100):
    """
    Calculate Area Under IoU (AuIoU)
    Computes IoU at different thresholds and calculates area under the curve
    """
    ood_scores_flat = ood_scores.flatten()
    gt_flat = gt_masks.flatten()
    
    # Get threshold range
    min_score = ood_scores_flat.min()
    max_score = ood_scores_flat.max()
    
    if max_score == min_score:
        return 0.0
    
    thresh_list = np.linspace(min_score, max_score, thresholds)
    
    ious = []
    for thresh in thresh_list:
        pred_binary = (ood_scores_flat >= thresh).astype(np.uint8)
        gt_binary = (gt_flat > 0).astype(np.uint8)
        
        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        ious.append(iou)
    
    # Calculate area under curve using trapezoidal rule
    auiou = np.trapz(ious, thresh_list) / (max_score - min_score)
    
    return auiou

def calculate_iou_metrics(pred_mask, gt_mask):
    """
    计算IoU相关指标
    pred_mask: 预测的二进制mask (0或1)
    gt_mask: 真实标签的二进制mask (0或1)
    """
    # 确保是二进制
    pred_binary = (pred_mask > 0.5).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)
    
    # 计算交集和并集
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    
    # IoU
    if union == 0:
        iou = 1.0 if intersection == 0 else 0.0
    else:
        iou = intersection / union
    
    # 计算TP, FP, FN, TN
    tp = intersection
    fp = np.logical_and(pred_binary, 1 - gt_binary).sum()
    fn = np.logical_and(1 - pred_binary, gt_binary).sum()
    tn = np.logical_and(1 - pred_binary, 1 - gt_binary).sum()
    
    # Precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # Recall
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return iou, precision, recall, f1

def calculate_auiou(ood_scores, gt_masks, thresholds=100):
    """
    计算Area Under IoU (AuIoU)
    通过在不同阈值下计算IoU，然后计算曲线下面积
    """
    ood_scores_flat = ood_scores.flatten()
    gt_flat = gt_masks.flatten()
    
    # 获取阈值范围
    min_score = ood_scores_flat.min()
    max_score = ood_scores_flat.max()
    thresh_list = np.linspace(min_score, max_score, thresholds)
    
    ious = []
    for thresh in thresh_list:
        pred_binary = (ood_scores_flat >= thresh).astype(np.uint8)
        gt_binary = (gt_flat > 0).astype(np.uint8)
        
        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        ious.append(iou)
    
    # 计算曲线下面积（使用梯形法则）
    auiou = np.trapz(ious, thresh_list) / (max_score - min_score) if (max_score - min_score) > 0 else 0.0
    
    return auiou

class DenseOODDetectionEvaluatorUNO(DatasetEvaluator):
    """
    Evaluate OOD detection metrics.
    """

    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        *,
        sem_seg_loading_fn=load_image_into_numpy_array,
        num_classes=None,
        ignore_label=None,
    ):
        """
        Args:
            dataset_name (str): name of the dataset to be evaluated.
            distributed (bool): if True, will collect results from all ranks for evaluation.
                Otherwise, will evaluate the results in the current process.
            output_dir (str): an output directory to dump results.
            sem_seg_loading_fn: function to read sem seg file and load into numpy array.
                Default provided, but projects can customize.
            num_classes, ignore_label: deprecated argument
        """
        self._logger = logging.getLogger(__name__)
        if num_classes is not None:
            self._logger.warn(
                "SemSegEvaluator(num_classes) is deprecated! It should be obtained from metadata."
            )
        if ignore_label is not None:
            self._logger.warn(
                "SemSegEvaluator(ignore_label) is deprecated! It should be obtained from metadata."
            )
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._output_dir = output_dir

        self._cpu_device = torch.device("cpu")

        self.input_file_to_gt_file = {
            dataset_record["file_name"]: dataset_record["sem_seg_file_name"]
            for dataset_record in DatasetCatalog.get(dataset_name)
        }

        meta = MetadataCatalog.get(dataset_name)
        # Dict that maps contiguous training ids to COCO category ids
        try:
            c2d = meta.stuff_dataset_id_to_contiguous_id
            self._contiguous_id_to_dataset_id = {v: k for k, v in c2d.items()}
        except AttributeError:
            self._contiguous_id_to_dataset_id = None
        self._class_names = meta.stuff_classes
        self.sem_seg_loading_fn = sem_seg_loading_fn
        self._num_classes = len(meta.stuff_classes)
        if num_classes is not None:
            assert self._num_classes == num_classes, f"{self._num_classes} != {num_classes}"
        self._ignore_label = ignore_label if ignore_label is not None else meta.ignore_label

        # This is because cv2.erode did not work for int datatype. Only works for uint8.
        self._compute_boundary_iou = True
        if not _CV2_IMPORTED:
            self._compute_boundary_iou = False
            self._logger.warn(
                """Boundary IoU calculation requires OpenCV. B-IoU metrics are
                not going to be computed because OpenCV is not available to import."""
            )
        if self._num_classes >= np.iinfo(np.uint8).max:
            self._compute_boundary_iou = False
            self._logger.warn(
                f"""SemSegEvaluator(num_classes) is more than supported value for Boundary IoU calculation!
                B-IoU metrics are not going to be computed. Max allowed value (exclusive)
                for num_classes for calculating Boundary IoU is {np.iinfo(np.uint8).max}.
                The number of classes of dataset {self._dataset_name} is {self._num_classes}"""
            )



    def reset(self):
        self._gt = []
        self._ood_score = []
        self._ood_score_masks = []  # Save full masks for AuIoU calculation
        self._gt_masks = []  # Save full GT masks

    def process(self, inputs, outputs):
        """
        Args:
            inputs: the inputs to a model.
                It is a list of dicts. Each dict corresponds to an image and
                contains keys like "height", "width", "file_name".
            outputs: the outputs of a model. It is either list of semantic segmentation predictions
                (Tensor [H, W]) or list of dicts with key "sem_seg" that contains semantic
                segmentation prediction in the same format.
        """

        for input, output in zip(inputs, outputs):
            mask_pred = output['mask_pred']
            mask_cls_ = output['mask_cls']
            mask_pred = mask_pred.sigmoid()
            
            s_no = mask_cls_.softmax(-1)[..., :-2]
            s_unc = mask_cls_.softmax(-1)

            s_x = - s_unc[..., -2] + s_no.max(1)[0]

            v = (mask_pred * s_x.view(-1, 1, 1)).sum(0)
            ood_score = - v.to(self._cpu_device)

            gt_filename = self.input_file_to_gt_file[input["file_name"]]
            gt = self.sem_seg_loading_fn(gt_filename, dtype=np.int64)
            gt_vec = torch.from_numpy(gt).view(-1)
            if self._dataset_name == 'road_anomaly':
                gt_vec[gt_vec == 2] = 1

            # 保存flatten的数据用于ROC/AP计算
            valid_mask = (gt_vec != self._ignore_label)
            self._ood_score += [ood_score.view(-1)[valid_mask]]
            self._gt += [gt_vec[valid_mask]]
            
            # 保存完整的mask用于IoU/AuIoU计算
            self._ood_score_masks.append(ood_score.cpu().numpy())
            # 创建有效的GT mask（将ignore label设为0）
            gt_mask = gt.cpu().numpy().copy()
            gt_mask[gt_mask == self._ignore_label] = 0
            self._gt_masks.append(gt_mask)

    def evaluate(self):
        if self._distributed:
            raise Exception('Not implemented.')
        
        gt = torch.cat(self._gt, 0)
        score = torch.cat(self._ood_score, 0)

        # 转换为numpy
        gt_np = gt.cpu().numpy()
        score_np = score.cpu().numpy()

        # 1. 计算ROC相关指标
        AUROC, FPR95, threshold_95 = calculate_stat(score_np, gt_np)
        AP = average_precision_score(gt_np, score_np)

        # 2. 计算IoU相关指标（使用最佳阈值）
        # 使用FPR@TPR95对应的阈值
        pred_binary = (score_np >= threshold_95).astype(np.uint8)
        gt_binary = (gt_np > 0).astype(np.uint8)
        
        # IoU
        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()
        IoU = intersection / union if union > 0 else 0.0
        
        # 3. 计算AuIoU (Area Under IoU)
        # 使用完整的mask数据
        if len(self._ood_score_masks) > 0:
            # 合并所有mask
            all_scores = np.concatenate([mask.flatten() for mask in self._ood_score_masks])
            all_gts = np.concatenate([mask.flatten() for mask in self._gt_masks])
            AuIoU = calculate_auiou(all_scores, all_gts)
        else:
            AuIoU = 0.0
        
        # 4. 计算F1 score
        tp = intersection
        fp = np.logical_and(pred_binary, 1 - gt_binary).sum()
        fn = np.logical_and(1 - pred_binary, gt_binary).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # 5. Mean F1: 对于多类别情况，计算每个类别的F1然后平均
        # 这里我们只有二分类（正常/异常），所以mean F1就是F1
        mean_F1 = F1

        res = {}
        res["AP"] = 100 * AP
        res["AUROC"] = 100 * AUROC
        res["FPR@TPR95"] = 100 * FPR95
        res["IoU"] = 100 * IoU
        res["AuIoU"] = 100 * AuIoU
        res["F1"] = 100 * F1
        res["mean_F1"] = 100 * mean_F1

        results = OrderedDict({"ood_detection": res})
        self._logger.info(results)
        return results
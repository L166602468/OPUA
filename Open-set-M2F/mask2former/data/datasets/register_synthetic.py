# Copyright (c) Facebook, Inc. and its affiliates.
import os
import glob
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

# 二值化异常检测类别定义
# 0 = 正常区域 (Inliers)
# 255 = 异常区域 (Outliers)
SYNTHETIC_SEM_SEG_CATEGORIES = [
    {
        "color": [0, 0, 0],
        "instances": True,
        "readable": "Inliers",
        "name": "inliers",
        "evaluate": True,
    },
    {
        "color": [255, 255, 255],
        "instances": True,
        "readable": "Outlier",
        "name": "outlier",
        "evaluate": True,
    }
]

def _get_synthetic_meta():
    stuff_classes = [k["readable"] for k in SYNTHETIC_SEM_SEG_CATEGORIES if k["evaluate"]]
    stuff_colors = [k["color"] for k in SYNTHETIC_SEM_SEG_CATEGORIES if k["evaluate"]]
    ret = {
        "stuff_classes": stuff_classes,
        "stuff_colors": stuff_colors,
    }
    return ret

def load_synthetic_train(root):
    """
    加载合成训练数据集
    图像路径: synthetic_images/*.jpg
    标签路径: synthetic_masks/*.png (文件名相同)
    """
    image_dir = os.path.join(root, "synthetic_images")
    mask_dir = os.path.join(root, "synthetic_masks")
    
    # 获取所有图像文件
    image_files = list(sorted(glob.glob(os.path.join(image_dir, "*.jpg"))))
    examples = []

    for im_file in image_files:
        # 获取文件名（不含路径和扩展名）
        base_name = os.path.basename(im_file)
        mask_file = os.path.join(mask_dir, base_name.replace('.jpg', '.png'))
        
        # 检查对应的mask文件是否存在
        if os.path.exists(mask_file):
            examples.append({
                "file_name": im_file,
                "sem_seg_file_name": mask_file,
                "height": 1024,  # 根据实际图像尺寸调整
                "width": 2048,
            })
    
    return examples

def register_synthetic_train(root):
    """
    注册合成训练数据集
    """
    meta = _get_synthetic_meta()
    
    DatasetCatalog.register(
        "synthetic_train", lambda x=root: load_synthetic_train(x)
    )
    MetadataCatalog.get("synthetic_train").set(
        evaluator_type="sem_seg",
        ignore_label=255,  # 255 是异常标签，不是ignore
        **meta,
    )

# 修改默认路径为项目上级目录下的 train_set
_root = os.getenv("DETECTRON2_DATASETS", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "..", "train_set"))
register_synthetic_train(_root)


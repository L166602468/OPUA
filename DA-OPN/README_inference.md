# BOOTPLACE 推理流程

## 概述

本推理流程基于训练好的判别器，为每个背景-图像对生成排行前三的合成图像。推理流程与训练流程保持一致，使用相同的数据加载和采样框方法。

## 文件结构

- `inference.py` - 完整版推理脚本，包含详细注释和调试功能
- `inference_top3.py` - 优化版推理脚本，专注于top 3选择逻辑
- `run_inference.sh` - 推理运行示例脚本

## 核心功能

### 1. 数据加载
- 使用与训练相同的 `CityscapesDataset` 加载背景图像
- 使用相同的 `COCOObjectDataset` 加载物体数据
- 支持不同尺寸图像的自动填充

### 2. 合成图像生成
- 从颜色映射中采样候选框位置（道路区域）
- 使用相同的 `SyntheticDataGenerator` 生成合成图像
- 支持RGBA物体图像和mask混合

### 3. 判别器评分
- 加载训练好的判别器模型
- 对每个候选合成图像进行真实性评分
- 使用特征分布对齐方法评估放置质量

### 4. Top 3 选择
- 按判别器分数降序排序候选合成图像
- 选择得分最高的top 3个合成图像
- 保存结果和可视化信息

## 使用方法

### 基本命令

```bash
# 使用简化版推理脚本
python inference_top3.py \
    --data_path /path/to/your/data \
    --discriminator_checkpoint ./output/discriminator_final.pth \
    --output_dir ./inference_results \
    --split val \
    --num_samples_per_image 10 \
    --top_k 3 \
    --save_images \
    --device cpu
```

### 参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `--discriminator_checkpoint` | str | 必填 | 训练好的判别器模型路径 |
| `--data_path` | str | 必填 | 数据根目录（包含city_scape, coco等） |
| `--output_dir` | str | 必填 | 输出目录 |
| `--split` | str | 'val' | 数据集划分（train/val/test） |
| `--num_samples_per_image` | int | 10 | 每张背景图像的候选框数量 |
| `--top_k` | int | 3 | 输出top k个合成图像 |
| `--save_images` | flag | False | 是否保存合成图像到磁盘 |
| `--device` | str | 'cpu' | 计算设备（cpu/cuda） |
| `--max_images` | int | -1 | 最大处理图像数量（-1为全部） |

### 高级选项

```bash
# 使用详细版推理脚本（支持更多调试功能）
python inference.py \
    --discriminator_checkpoint ./output/discriminator_final.pth \
    --data_path /path/to/your/data \
    --output_dir ./inference_results \
    --split val \
    --num_samples_per_image 15 \
    --top_k 3 \
    --save_images \
    --save_scores \
    --device cuda \
    --max_images 50
```

## 输出结果

### 1. 结果JSON文件 (`inference_results.json`)

```json
{
    "args": {
        "discriminator_checkpoint": "...",
        "data_path": "...",
        "top_k": 3,
        ...
    },
    "total_images_processed": 100,
    "average_time_per_image": 2.34,
    "results": [
        {
            "background_id": "xxx",
            "background_shape": [1024, 2048, 3],
            "total_candidates_processed": 10,
            "top_synthetic_images": [
                {
                    "rank": 1,
                    "score": 0.8765,
                    "box": [x, y, w, h],
                    "category_id": 1,
                    "object_filename": "person_001.png",
                    "candidate_index": 0
                },
                ...
            ]
        }
    ]
}
```

### 2. 图像文件输出

```
inference_results/
├── inference_results.json
├── background_xxx/
│   ├── top_1_score_0.8765.png
│   ├── top_1_info.json
│   ├── top_2_score_0.8543.png
│   ├── top_2_info.json
│   ├── top_3_score_0.8321.png
│   └── top_3_info.json
└── background_yyy/
    └── ...
```

## 性能优化

### 1. 批量处理
- 使用 `--batch_size` 参数调整批量大小
- 推荐在GPU上使用较大的batch size

### 2. 内存管理
- 使用 `--num_workers` 调整数据加载并行度
- 处理高分辨率图像时考虑内存限制

### 3. 处理速度
- 使用 `--max_images` 限制处理数量用于快速测试
- 在GPU上运行显著提高速度

## 故障排除

### 常见问题

1. **COCO数据集加载失败**
   - 检查coco文件夹结构是否正确
   - 确保包含objects和masks子目录

2. **判别器模型加载失败**
   - 检查checkpoint文件是否完整
   - 确认模型参数与训练时一致

3. **内存不足**
   - 减少 `--num_samples_per_image`
   - 使用 `--max_images` 限制处理数量
   - 考虑在CPU上运行

### 调试选项

```bash
# 启用详细输出
python inference_top3.py ... --debug

# 保存所有候选图像（用于调试）
python inference.py ... --save_all_candidates

# 检查数据加载
python -c "
from datasets.multi_dataset_loader import build_cityscapes_dataset
from util.synthetic_generator import SyntheticDataGenerator
import torch

dataset = build_cityscapes_dataset('val', args)
print(f'Dataset size: {len(dataset)}')

# 测试单张图像
img, target = dataset[0]
print(f'Image shape: {img.shape}')
"
```

## 与训练流程的对比

| 特性 | 训练流程 | 推理流程 |
|------|----------|----------|
| 数据加载 | 相同 | 相同 |
| 采样框生成 | 相同 | 相同 |
| 合成图像生成 | 相同 | 相同 |
| 判别器评分 | 训练模式 | 推理模式 |
| 损失计算 | 是 | 否 |
| 输出 | 模型权重 | Top 3合成图像 |
| 批处理 | 支持 | 支持 |

## 扩展功能

### 1. 多物体合成
可以修改 `process_single_background` 方法支持多个物体：

```python
# 多物体合成示例
for category_id in selected_categories:
    object_img, object_mask, obj_meta = extract_object(...)
    for box in boxes:
        synthetic_img = generate_synthetic_image(...)
        score = discriminator_score(synthetic_img)
        candidates.append({'image': synthetic_img, 'score': score})
```

### 2. 实时推理
可以优化为实时推理模式：

```python
# 实时推理配置
python inference_top3.py \
    --num_samples_per_image 5 \
    --top_k 1 \
    --device cuda \
    --max_images 1  # 单张图像实时处理
```

### 3. 批量评估
支持批量评估多个场景：

```bash
# 批量处理脚本
for scene in scenes_list; do
    python inference_top3.py \
        --data_path $DATA_PATH \
        --discriminator_checkpoint $CHECKPOINT \
        --output_dir $OUTPUT_DIR/$scene \
        --split $scene
done
```

这个推理流程保持了与训练流程的一致性，同时专注于生成高质量的top 3合成图像。
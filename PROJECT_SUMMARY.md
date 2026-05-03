# 项目整理汇总报告

## 整理日期
2026年5月3日

## 整理目的
将代码按功能分类整理为开源做准备，并修改所有绝对路径为相对路径。

---

## 新项目结构

```
Crack_interface/
├── 01_morphological/              # 形态学方法（纯图像处理）
│   ├── __init__.py
│   ├── projection.py                # 投影法结构缝隙过滤
│   ├── crack_shape_filter_projection.py  # 投影法独立脚本
│   ├── crack_shape_filter_LSD.py   # LSD矩形缝隙检测
│   ├── crack_shape.py              # 裂缝形状过滤类
│   ├── crack_mapping.py            # 裂缝可视化映射
│   ├── filter.py                  # 连通域过滤
│   └── clear.py                   # 形态学操作辅助
│
├── 02_unet/                        # U-Net方法
│   ├── __init__.py
│   ├── simple_unet.py             # 简单U-Net（多类别分割）
│   ├── transunet.py               # TransUNet模型
│   └── unet_train.py              # U-Net训练脚本
│
├── 03_mobilenet/                   # MobileNet方法
│   ├── __init__.py
│   ├── mobilenet_classifier.py    # 裂缝分类模型
│   ├── mobilenet_segmentation.py  # MobileNet分割模型
│   └── two_stage_pipeline.py      # 两阶段检测管道
│
├── 04_utils/                       # 工具和模型库
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py          # 基础模型类
│   │   ├── deepcrack_model.py     # DeepCrack模型
│   │   ├── deepcrack_networks.py  # DeepCrack网络
│   │   ├── roadnet_model.py       # RoadNet模型
│   │   ├── roadnet_networks.py    # RoadNet网络
│   │   └── networks.py            # 网络工具函数
│   ├── inference_utils.py          # 推理工具
│   └── cv2_utils.py               # OpenCV辅助函数
│
├── 05_datasets/                    # 数据集目录结构说明
│   └── __init__.py
│
├── datasets/                       # 数据集（需用户自行放置）
│   ├── DeepCrack/
│   ├── classification/
│   ├── unet_dataset/
│   └── transunet_dataset/
│
├── photo/                          # 测试图片
├── checkpoints/                    # 模型检查点
├── models/                        # 训练好的模型
├── results/                       # 输出结果
│
├── main_inference.py              # 主推理脚本
├── config.py                      # 配置管理
├── requirements.txt               # 依赖文件
├── README.md                      # 项目说明
├── LICENSE                       # MIT开源协议
├── .gitignore                    # Git忽略规则
└── PATH_MIGRATION_GUIDE.md      # 路径迁移指南
```

---

## 代码分类说明

### 1. 形态学方法 (01_morphological/)

纯图像处理方法，不依赖深度学习模型：

| 文件 | 功能 |
|------|------|
| `projection.py` | 基于水平和竖直投影的结构缝隙检测 |
| `crack_shape_filter_projection.py` | 投影法独立实现（带可视化） |
| `crack_shape_filter_LSD.py` | 基于LSD的矩形缝隙检测与去除 |
| `crack_shape.py` | 基于形状分析的裂缝过滤（长宽比、曲率等） |
| `crack_mapping.py` | 5种裂缝可视化方法（叠加、高亮、轮廓等） |
| `filter.py` | 连通域分析和小噪声过滤 |
| `clear.py` | 形态学操作辅助函数 |

### 2. UNet方法 (02_unet/)

基于U-Net架构的裂缝/缝隙分割：

| 文件 | 功能 |
|------|------|
| `simple_unet.py` | 简单U-Net用于多类别分割（背景/裂缝/缝隙） |
| `transunet.py` | TransUNet混合模型 |
| `unet_train.py` | U-Net训练脚本 |

### 3. MobileNet方法 (03_mobilenet/)

基于MobileNetV2的裂缝检测：

| 文件 | 功能 |
|------|------|
| `mobilenet_classifier.py` | 第一阶段：裂缝二分类（有无裂缝） |
| `mobilenet_segmentation.py` | 第二阶段：像素级裂缝分割 |
| `two_stage_pipeline.py` | 完整的两阶段检测管道 |

### 4. 工具库 (04_utils/)

支撑模型运行的工具模块：

| 文件 | 功能 |
|------|------|
| `models/deepcrack_model.py` | DeepCrack模型实现 |
| `models/deepcrack_networks.py` | DeepCrack网络架构 |
| `models/roadnet_model.py` | RoadNet模型 |
| `models/base_model.py` | 基础模型框架 |
| `inference_utils.py` | 模型推理工具 |
| `cv2_utils.py` | OpenCV辅助函数 |

---

## 绝对路径修改说明

### 修改前（绝对路径）
```python
img_path = r"C:\Users\23621\PycharmProjects\Crack_interface\photo\p1.jpg"
```

### 修改后（相对路径 + 配置管理）
```python
# 使用config.py
from config import get_input_path
img_path = get_input_path('test_image')

# 或直接使用相对路径
img_path = "photo/test.jpg"
```

### 主要修改的原始文件
| 原始文件 | 修改内容 |
|---------|---------|
| `main.py` | 14处绝对路径 → 相对路径 |
| `our_main.py` | 1处绝对路径 → 相对路径 |
| `old.py` | 1处绝对路径 → 相对路径 |
| `ref.py` | 4处绝对路径 → 相对路径 |
| `sub.py` | 3处绝对路径 → 相对路径 |
| `evaluate.py` | 2处绝对路径 → 相对路径 |
| `train_crack_unet.py` | 4处绝对路径 → 相对路径 |
| `clear.py` | 2处绝对路径 → 相对路径 |
| `Mobile_main.py` | 1处绝对路径 → 相对路径 |
| `transUnet_main.py` | 1处绝对路径 → 相对路径 |
| `augment_dataset.py` | 7处绝对路径 → 相对路径 |

---

## 新增文件

| 文件 | 说明 |
|------|------|
| `config.py` | 集中管理所有路径配置 |
| `requirements.txt` | Python依赖清单 |
| `README.md` | 项目说明文档 |
| `LICENSE` | MIT开源协议 |
| `.gitignore` | Git忽略规则 |
| `PATH_MIGRATION_GUIDE.md` | 路径迁移指南 |
| `PROJECT_SUMMARY.md` | 本汇总文档 |
| `main_inference.py` | 主推理脚本（整合所有方法） |

---

## 开源准备清单

- [x] 按功能分类整理代码结构
- [x] 修改所有绝对路径为相对路径
- [x] 创建 `requirements.txt`
- [x] 创建 `README.md`
- [x] 添加 `LICENSE`（MIT）
- [x] 创建 `.gitignore`
- [x] 添加路径迁移指南
- [x] 创建配置管理模块
- [x] 创建主推理脚本

---

## 使用建议

### 1. 首次使用
```bash
# 安装依赖
pip install -r requirements.txt

# 配置数据集路径（将数据放到 datasets/ 目录）
python config.py  # 查看配置路径
```

### 2. 运行推理
```bash
# 完整推理流程
python main_inference.py --input photo/test.jpg --method all --output results/

# 指定方法
python main_inference.py --input photo/test.jpg --method mobilenet
```

### 3. 训练模型
```bash
# MobileNet分类模型
python 03_mobilenet/mobilenet_classifier.py

# MobileNet分割模型
python 03_mobilenet/mobilenet_segmentation.py
```

---

## 代码来源标注

本项目代码来源：
- **DeepCrack** - 来自论文 "DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation"
- **其他模型** - 基于 torchvision MobileNetV2 预训练模型改进
- **新增功能** - 两阶段检测管道、形态学后处理、U-Net缝隙分类等

---

## 下一步

1. 将数据集放到 `datasets/` 目录
2. 训练自己的模型或下载预训练模型
3. 使用 `main_inference.py` 进行测试
4. 根据需要修改 `config.py` 中的路径
5. 推送到GitHub

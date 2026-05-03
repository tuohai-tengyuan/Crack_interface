# 绝对路径迁移指南

本文档记录了项目中原始使用的绝对路径，以及如何将其迁移到相对路径。

## 迁移原则

1. **使用 `config.py`** - 所有路径都通过 `config.py` 集中管理
2. **使用相对路径** - 基于项目根目录的相对路径
3. **创建符号链接或复制数据集** - 将数据集放到标准位置

## 原始绝对路径对照表

### 主脚本中的路径

| 原始绝对路径 | 迁移后方式 | 用途 |
|-------------|-----------|------|
| `C:\Users\23621\PycharmProjects\Crack_interface\photo\p1.jpg` | `config.get_input_path('test_image')` | 测试图片 |
| `C:\Users\23621\PycharmProjects\Crack_interface\photo\p5.jpg` | `config.get_input_path('photo') + '/p5.jpg'` | 测试图片 |
| `C:\Users\23621\PycharmProjects\Crack_interface\ModelPath\model.pickle` | `config.get_model_path('classifier_pickle')` | 模型保存 |
| `C:\Users\23621\PycharmProjects\Crack_interface\dataset\img\*.png` | `config.get_dataset_path('unet_train_img')` | U-Net训练图片 |
| `C:\Users\23621\PycharmProjects\Crack_interface\dataset\label\*.png` | `config.get_dataset_path('unet_train_label')` | U-Net训练标签 |
| `C:\Users\23621\PycharmProjects\Crack_interface\dataset\t_img\*.png` | `config.get_dataset_path('unet_test_img')` | U-Net测试图片 |
| `C:\Users\23621\PycharmProjects\Crack_interface\dataset\t_label\*.png` | `config.get_dataset_path('unet_test_label')` | U-Net测试标签 |
| `C:\Users\23621\PycharmProjects\Crack_interface\dataset_1\color\6.png` | `datasets/custom/6.png` | 评估真值 |

### 数据集路径

| 原始绝对路径 | 迁移后方式 |
|-------------|-----------|
| `C:\Users\23621\PycharmProjects\Crack_interface\train\Positive` | `datasets/classification/Positive/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\train\Negative` | `datasets/classification/Negative/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\DeepCrack\train_img` | `datasets/DeepCrack/train_img/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\DeepCrack\train_lab` | `datasets/DeepCrack/train_lab/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\DeepCrack\test_img` | `datasets/DeepCrack/test_img/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\DeepCrack\test_lab` | `datasets/DeepCrack/test_lab/` |
| `C:\Users\23621\PycharmProjects\Crack_interface\data_set\*` | `datasets/transunet_dataset/` |

## 使用方法

### 1. 在脚本中导入配置

```python
import config
```

### 2. 使用配置获取路径

```python
# 获取数据集路径
train_img_dir = config.get_dataset_path('deepcrack_train_img')
train_label_dir = config.get_dataset_path('deepcrack_train_label')

# 获取模型路径
classifier_path = config.get_model_path('stage1_classifier')
segmentation_path = config.get_model_path('stage2_segmentation')

# 获取输入图片
input_image = config.get_input_path('test_image')

# 获取输出目录
output_dir = config.get_output_path('results')
```

### 3. 批量替换示例

如果需要手动替换代码中的绝对路径，可以使用以下模式：

**替换前：**
```python
img_path = r"C:\Users\23621\PycharmProjects\Crack_interface\photo\p1.jpg"
```

**替换后：**
```python
from config import get_input_path
img_path = get_input_path('test_image')
# 或直接使用
img_path = "photo/p1.jpg"
```

## 推荐的数据集组织方式

```
Crack_interface/
├── datasets/
│   ├── DeepCrack/
│   │   ├── train_img/
│   │   ├── train_lab/
│   │   ├── test_img/
│   │   └── test_lab/
│   ├── classification/
│   │   ├── Positive/
│   │   └── Negative/
│   ├── unet_dataset/
│   │   ├── img/
│   │   ├── label/
│   │   ├── t_img/
│   │   └── t_label/
│   └── transunet_dataset/
│       ├── a_train_img/
│       ├── a_train_label/
│       ├── a_text_img/
│       └── a_text_label/
├── photo/              # 测试图片
├── checkpoints/        # 模型检查点
├── models/            # 训练好的模型
└── results/           # 输出结果
```

## 注意事项

1. **Windows路径兼容性** - 代码中使用 `os.path.join()` 确保跨平台兼容
2. **符号链接** - 如果不想复制数据集，可以使用符号链接
3. **环境变量** - 也可以设置环境变量 `CRACK_DATA_ROOT` 来自定义数据集位置

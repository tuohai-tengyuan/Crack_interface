"""
=============================================================================
配置文件 - 集中管理所有路径和参数
=============================================================================
使用此文件集中配置项目中的所有路径，确保代码的可移植性
=============================================================================
"""

import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 数据集路径
DATASET_PATHS = {
    # DeepCrack数据集
    'deepcrack_train_img': os.path.join(PROJECT_ROOT, 'datasets', 'DeepCrack', 'train_img'),
    'deepcrack_train_label': os.path.join(PROJECT_ROOT, 'datasets', 'DeepCrack', 'train_lab'),
    'deepcrack_test_img': os.path.join(PROJECT_ROOT, 'datasets', 'DeepCrack', 'test_img'),
    'deepcrack_test_label': os.path.join(PROJECT_ROOT, 'datasets', 'DeepCrack', 'test_lab'),
    
    # 分类数据集
    'classification_positive': os.path.join(PROJECT_ROOT, 'datasets', 'classification', 'Positive'),
    'classification_negative': os.path.join(PROJECT_ROOT, 'datasets', 'classification', 'Negative'),
    
    # U-Net数据集
    'unet_train_img': os.path.join(PROJECT_ROOT, 'datasets', 'unet_dataset', 'img'),
    'unet_train_label': os.path.join(PROJECT_ROOT, 'datasets', 'unet_dataset', 'label'),
    'unet_test_img': os.path.join(PROJECT_ROOT, 'datasets', 'unet_dataset', 't_img'),
    'unet_test_label': os.path.join(PROJECT_ROOT, 'datasets', 'unet_dataset', 't_label'),
    
    # TransUNet数据集
    'transunet_train_img': os.path.join(PROJECT_ROOT, 'datasets', 'transunet_dataset', 'a_train_img'),
    'transunet_train_label': os.path.join(PROJECT_ROOT, 'datasets', 'transunet_dataset', 'a_train_label'),
    'transunet_test_img': os.path.join(PROJECT_ROOT, 'datasets', 'transunet_dataset', 'a_text_img'),
    'transunet_test_label': os.path.join(PROJECT_ROOT, 'datasets', 'transunet_dataset', 'a_text_label'),
}

# 模型检查点路径
MODEL_PATHS = {
    'stage1_classifier': os.path.join(PROJECT_ROOT, 'checkpoints', 'stage1_classifier.pth'),
    'stage2_segmentation': os.path.join(PROJECT_ROOT, 'checkpoints', 'stage2_segmentation.pth'),
    'deepcrack': os.path.join(PROJECT_ROOT, 'checkpoints', 'pretrained_net_G.pth'),
    'crack_unet': os.path.join(PROJECT_ROOT, 'models', 'crack_unet.pth'),
    'crack_transunet': os.path.join(PROJECT_ROOT, 'models', 'crack_transunet.pth'),
}

# 输出路径
OUTPUT_PATHS = {
    'results': os.path.join(PROJECT_ROOT, 'results'),
    'crack_detection': os.path.join(PROJECT_ROOT, 'results', 'crack_detection'),
    'classification': os.path.join(PROJECT_ROOT, 'results', 'classification'),
    'segmentation': os.path.join(PROJECT_ROOT, 'results', 'segmentation'),
    'two_stage': os.path.join(PROJECT_ROOT, 'results', 'two_stage'),
}

# 输入图片路径
INPUT_PATHS = {
    'photo': os.path.join(PROJECT_ROOT, 'photo'),
    'test_image': os.path.join(PROJECT_ROOT, 'photo', 'test.jpg'),
}

# 默认参数
DEFAULT_PARAMS = {
    # 分割参数
    'segmentation_threshold': 0.5,
    'block_size': 1024,
    
    # 投影法过滤参数
    'projection_min_ratio': 0.3,
    'projection_min_width': 7,
    'projection_expand': 50,
    
    # LSD过滤参数
    'lsd_min_area': 800,
    'lsd_min_aspect': 4.0,
    'lsd_min_rectangularity': 0.7,
    'lsd_border_threshold': 10,
    
    # 训练参数
    'batch_size': 32,
    'epochs': 30,
    'learning_rate': 1e-4,
    'image_size': (544, 384),
}


def get_dataset_path(name):
    """获取数据集路径"""
    return DATASET_PATHS.get(name, os.path.join(PROJECT_ROOT, name))


def get_model_path(name):
    """获取模型路径"""
    return MODEL_PATHS.get(name, os.path.join(PROJECT_ROOT, 'models', f'{name}.pth'))


def get_output_path(name):
    """获取输出路径"""
    path = OUTPUT_PATHS.get(name, os.path.join(PROJECT_ROOT, 'results', name))
    os.makedirs(path, exist_ok=True)
    return path


def get_input_path(name='test_image'):
    """获取输入图片路径"""
    return INPUT_PATHS.get(name, os.path.join(PROJECT_ROOT, 'photo', name))


# 确保必要的目录存在
def ensure_directories():
    """确保必要的目录存在"""
    directories = [
        os.path.join(PROJECT_ROOT, 'datasets'),
        os.path.join(PROJECT_ROOT, 'datasets', 'DeepCrack'),
        os.path.join(PROJECT_ROOT, 'datasets', 'classification'),
        os.path.join(PROJECT_ROOT, 'datasets', 'unet_dataset'),
        os.path.join(PROJECT_ROOT, 'datasets', 'transunet_dataset'),
        os.path.join(PROJECT_ROOT, 'checkpoints'),
        os.path.join(PROJECT_ROOT, 'models'),
        os.path.join(PROJECT_ROOT, 'results'),
        os.path.join(PROJECT_ROOT, 'photo'),
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


if __name__ == '__main__':
    ensure_directories()
    print("项目路径配置:")
    print(f"项目根目录: {PROJECT_ROOT}")
    print("\n数据集路径:")
    for name, path in DATASET_PATHS.items():
        print(f"  {name}: {path}")
    print("\n模型路径:")
    for name, path in MODEL_PATHS.items():
        print(f"  {name}: {path}")

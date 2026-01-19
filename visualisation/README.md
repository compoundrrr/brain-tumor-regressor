# PCA 可视化模块

## 功能概述

该模块实现了基于PCA(主成分分析)的数据可视化功能,支持:
- 自动提取特征并进行降维
- 按批次着色
- 按连续标签值分配不同形状
- 生成2D和3D可视化图
- 显示主成分解释方差
- **训练集和验证集数据分布对比** ⭐ 新功能

## 数据要求

- **特征列**: 从第18列(索引17)到倒数第5列
- **标签列**: 倒数第5列,连续值范围 [-1, 1]
- **批次列**: 可选,用于着色区分(默认使用cluster列)

## 使用方法

### 方法1: 直接运行脚本

```bash
python run_pca_visualization.py
```

这将自动对训练集和验证集进行PCA可视化。

### 方法2: 使用Python API

```python
from visualisation.pca_visualization import visualize_pca

# 对单个数据集进行可视化
visualizer = visualize_pca(
    data_path='data/train.csv',
    label_col=-5,           # 倒数第5列
    batch_col=None,         # 自动检测批次
    n_components=3,         # 提取3个主成分
    output_dir='visualisation/train'
)
```

### 方法3: 自定义可视化

```python
from visualisation.pca_visualization import PCAVisualizer
import pandas as pd

# 读取数据
data = pd.read_csv('data/train.csv')

# 创建可视化器
visualizer = PCAVisualizer(n_components=3)

# PCA降维
visualizer.fit_transform(data, feature_start_col=17, feature_end_col=-5)

# 绘制2D可视化
visualizer.plot_2d(
    data,
    label_col=-5,
    batch_col='cluster1',  # 指定批次列
    save_path='pca_2d.png'
)

# 绘制3D可视化
visualizer.plot_3d(
    data,
    label_col=-5,
    batch_col='cluster1',
    save_path='pca_3d.png'
)

# 绘制解释方差图
visualizer.plot_variance_explained(save_path='variance.png')
```

## 可视化说明

### 颜色编码
- 不同的颜色代表不同的批次(基于cluster列或指定的batch_col)

### 形状编码
标签值被分为三个区间:
- **圆形(o)**: Low 区间 [-1, -0.33)
- **方形(s)**: Medium 区间 [-0.33, 0.33)
- **三角形(^)**: High 区间 [0.33, 1]

### 输出文件

每次运行会生成以下文件:

```
visualisation/
├── train/
│   ├── pca_variance_explained.png   # 解释方差图
│   ├── pca_2d_visualization.png     # 2D PCA可视化
│   └── pca_3d_visualization.png     # 3D PCA可视化
└── val/
    ├── pca_variance_explained.png
    ├── pca_2d_visualization.png
    └── pca_3d_visualization.png
```

### 方法4: 训练集和验证集对比分析 ⭐ 新功能

```bash
python compare_train_val.py
```

或使用Python API:

```python
from visualisation.pca_visualization import compare_train_val_distribution

# 对比训练集和验证集的分布
visualizer, train_pca, val_pca = compare_train_val_distribution(
    train_path='data/train.csv',
    val_path='data/val.csv',
    label_col=-5,
    batch_col=None,
    n_components=3,
    output_dir='visualisation/comparison'
)
```

生成的对比分析结果:

```
visualisation/
└── comparison/
    ├── comparison_2d_pca.png          # 2D PCA对比图(训练/验证/叠加)
    ├── comparison_3d_pca.png          # 3D PCA对比图
    ├── comparison_distributions.png    # 各主成分密度分布对比
    └── comparison_statistics.csv       # 统计信息表
```

**对比图说明:**
- 🔵 **蓝色边框/浅蓝色填充**: 训练集样本
- 🔴 **红色边框/浅红色填充**: 验证集样本
- ⭕ **圆形**: 低标签值 (Low: -1 to -0.33)
- ⬜ **方形**: 中标签值 (Medium: -0.33 to 0.33)
- 🔺 **三角形**: 高标签值 (High: 0.33 to 1)

**统计信息对比示例:**

| Component | Train_Mean | Train_Std | Val_Mean   | Val_Std   |
|-----------|------------|-----------|------------|-----------|
| PC1       | 0.0000     | 21.8188   | -12.4819   | 127.1406  |
| PC2       | 0.0000     | 18.6744   | 14.6194    | 205.4587  |
| PC3       | 0.0000     | 14.8091   | -5.7164    | 48.6287   |

**分析要点:**
- 检查训练集和验证集在PCA空间中的分布是否一致
- 验证集的标准差较大可能表明数据分布有差异
- 通过叠加图可以直观看出两个数据集的重叠程度
- 密度分布图显示各主成分的概率分布对比

## 输出结构

```
visualisation/
├── train/
│   ├── pca_variance_explained.png
│   ├── pca_2d_visualization.png
│   └── pca_3d_visualization.png

## 结果解读

### 训练集结果
- PC1 解释方差: 27.57%
- PC2 解释方差: 20.19%
- PC3 解释方差: 12.70%
- 前3个主成分累计: 60.46%

### 验证集结果
- PC1 解释方差: 22.39%
- PC2 解释方差: 19.01%
- PC3 解释方差: 12.65%
- 前3个主成分累计: 54.05%

## 依赖项

```python
pandas
numpy
matplotlib
scikit-learn
seaborn
```

## 注意事项

1. 中文字体可能显示为方框,但不影响图形保存和使用
2. 图形会自动保存为高分辨率PNG文件(300 DPI)
3. 如果需要指定特定的批次列,可以通过`batch_col`参数设置
4. 标签离散化阈值可以在代码中自定义修改

## 扩展功能

如需修改标签离散化的区间,可以编辑 `pca_visualization.py` 中的以下代码:

```python
# 当前设置: [-1, -0.33), [-0.33, 0.33), [0.33, 1]
label_bins = [-np.inf, -0.33, 0.33, np.inf]
label_categories = pd.cut(labels, bins=label_bins, labels=['Low', 'Medium', 'High'])
```

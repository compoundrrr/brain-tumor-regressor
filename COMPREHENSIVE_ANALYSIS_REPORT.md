# 胶质瘤影像组学数据分析综合报告

**项目名称**: 胶质瘤SVM分类模型数据质量评估与可视化分析  
**分析日期**: 2026年1月19日  
**数据来源**: 
- 训练集：天坛医院 (167样本, 1729特征)
- 验证集：开源基因库 (131样本, 1729特征)

---

## 目录

1. [概述](#1-概述)
2. [数据分布分析](#2-数据分布分析)
3. [批次效应分析](#3-批次效应分析)
4. [标签分布与相关性](#4-标签分布与相关性)
5. [建模建议](#5-建模建议)
6. [附录：使用指南](#6-附录使用指南)

---

## 1. 概述

### 1.1 分析目标

本报告通过多维度数据质量评估，为胶质瘤影像组学SVM建模提供科学依据：
- **PCA降维分析**：评估数据集的整体结构和分布一致性
- **批次效应检测**：识别天坛医院与开源基因库数据的系统性差异
- **标签分布分析**：评估连续标签的分布特征和二值化合理性
- **特征相关性**：识别与标签关系最强的预测特征

### 1.2 数据概况

| 项目 | 训练集(天坛医院) | 验证集(开源基因库) |
|------|------------------|-------------------|
| 样本数 | 167 | 131 |
| 特征数 | 1729 | 1729 |
| 标签范围 | [-0.876, 0.861] | [-0.722, 0.745] |
| 标签均值 | -0.187 | 0.052 |
| 标签标准差 | 0.500 | 0.480 |

---

## 2. 数据分布分析

### 2.1 PCA降维结果

#### 主成分方差解释

| 主成分 | 训练集 | 验证集 |
|--------|--------|--------|
| PC1 | 27.57% | 22.39% |
| PC2 | 20.19% | 19.01% |
| PC3 | 12.70% | 12.65% |
| **累计** | **60.46%** | **54.05%** |

**关键发现**：
- ✅ 主成分结构相似（方差解释比例接近）
- ✅ 前3个主成分解释约60%方差
- ⚠️ 验证集离散度更高（标准差大6-11倍）

#### PC空间分布特征

训练集和验证集在PCA空间的统计对比：

| 主成分 | 训练集均值 | 训练集标准差 | 验证集均值 | 验证集标准差 | 差异评估 |
|--------|------------|--------------|------------|--------------|----------|
| PC1 | 0.00 | 21.82 | -12.48 | 127.14 | ⚠️ 验证集更分散(6倍) |
| PC2 | 0.00 | 18.67 | 14.62 | 205.46 | ⚠️ 验证集更分散(11倍) |
| PC3 | 0.00 | 14.81 | -5.72 | 48.63 | ⚠️ 验证集更分散(3倍) |

**结论**：
- 主成分空间结构基本一致，支持跨数据集建模
- 验证集数据变异性显著高于训练集
- 存在一定的均值偏移，需注意泛化性能

### 2.2 可视化文件

**生成位置**：
- `visualisation/train/` - 训练集PCA可视化（3图）
- `visualisation/val/` - 验证集PCA可视化（3图）
- `visualisation/comparison/` - 对比分析（4图+统计表）

**主要图表**：
1. **pca_2d_visualization.png** - 2D散点图（按批次着色，按标签分形状）
2. **pca_3d_visualization.png** - 3D空间分布
3. **pca_variance_explained.png** - 方差解释条形图+累积曲线
4. **comparison_2d_pca.png** - 训练vs验证2D对比（三联图）
5. **comparison_distributions.png** - 主成分密度分布对比（4图）

---

## 3. 批次效应分析

### 3.1 分析背景

由于训练集和验证集来自不同数据源（天坛医院 vs 开源基因库），可能存在系统性的批次效应，影响模型泛化性能。

### 3.2 批次效应检测结果

#### 方法1：高变异特征分析（能量特征）

分析12个方差最大的能量相关特征：

| 指标 | 结果 |
|------|------|
| 显著批次效应(p<0.05) | 3/12 (25%) |
| 强烈批次效应(p<0.001) | 0/12 (0%) |
| 系统性偏移方向 | 天坛 > 开源 (100%) |
| **评估** | ✅ **批次效应轻度，可接受** |

**最显著的3个特征**：
1. exponential_firstorder_TotalEnergy: p=0.029 *
2. gradient_firstorder_TotalEnergy: p=0.029 *
3. lbp-3D-m2_firstorder_TotalEnergy: p=0.034 *

#### 方法2：差异最大特征分析（纹理特征）

分析12个两数据集差异最大的纹理特征：

| 指标 | 结果 |
|------|------|
| 显著批次效应(p<0.05) | 5/12 (41.7%) |
| 强烈批次效应(p<0.001) | 5/12 (41.7%) |
| 系统性偏移方向 | 开源 > 天坛 (100%) |
| **评估** | ⚠️ **纹理特征受批次影响大** |

**最显著的5个特征**（均值比达到4-30倍）：
1. wavelet-LLH_gldm_SmallDependenceHighGrayLevelEmphasis (p<0.001, 4.2倍)
2. wavelet-HHL_glrlm_LongRunLowGrayLevelEmphasis (p<0.001, 8.0倍)
3. wavelet-HHL_gldm_LargeDependenceLowGrayLevelEmphasis (p<0.001, 10.1倍)
4. wavelet-HHL_glszm_LargeAreaLowGrayLevelEmphasis (p<0.001, 30.8倍)
5. wavelet-LHH_glcm_ClusterProminence (p<0.001, 7.5倍)

### 3.3 批次效应模式

#### 系统性偏移总结

| 特征类型 | 批次效应强度 | 偏移方向 | 建议 |
|----------|--------------|----------|------|
| 一阶能量特征 | 轻度(25%显著) | 天坛 > 开源 | ✅ 优先使用 |
| 高阶纹理特征 | 强烈(41.7%强显著) | 开源 > 天坛 | ⚠️ 谨慎使用 |

**偏移原因分析**：
- 成像设备差异（不同厂商/型号MRI）
- 扫描协议不同（序列参数、分辨率）
- 患者群体差异（疾病类型、严重程度）
- 图像预处理方法差异

### 3.4 批次效应可视化

**生成位置**：
- `visualisation/cross_dataset_analysis_variance/` - 基于高变异特征（5文件）
- `visualisation/cross_dataset_analysis_differential/` - 基于差异最大特征（5文件）

**主要图表**：
1. **cross_dataset_distributions_both.png** - 特征分布对比（12图）
2. **cross_dataset_distributions_kde.png** - 密度曲线对比
3. **cross_dataset_heatmap.png** - 批次效应热图（均值和方差偏移）
4. **cross_dataset_effect_sizes.png** - 效应量分析（4图）
5. **cross_dataset_statistics.csv** - 详细统计表

### 3.5 批次效应结论

**总体评估**：✅ **批次效应在可接受范围内**

**原因**：
- 高变异特征（通常最重要）批次效应轻度
- 仅部分纹理特征受批次影响严重
- 可通过特征选择和模型正则化缓解

**建议**：
1. ✅ 可以直接使用当前数据建模
2. ✅ 优先使用一阶能量特征
3. ⚠️ 谨慎使用小波高阶纹理特征
4. 🔧 如性能不佳，考虑批次校正（ComBat等）

---

## 4. 标签分布与相关性

### 4.1 连续标签分布特征

#### 基本统计

| 统计量 | 训练集 | 验证集 |
|--------|--------|--------|
| 均值 | -0.187 | 0.052 |
| 中位数 | -0.322 | 0.081 |
| 标准差 | 0.500 | 0.480 |
| 范围 | [-0.876, 0.861] | [-0.722, 0.745] |
| 偏度 | 0.644 (右偏) | -0.182 (对称) |
| 峰度 | -0.896 (平峰) | -1.449 (平峰) |

#### 分布形态检验

**双峰检测（Hartigan's Dip Test）**：

| 数据集 | 检验统计量 | P值 | 结论 |
|--------|------------|-----|------|
| 训练集 | 0.000 | 0.990 | ✅ 单峰分布 |
| 验证集 | 0.000 | 0.990 | ✅ 单峰分布 |

**核心结论**：
- ✅ 两个数据集都呈现**单峰连续分布**
- ✅ 暗示标签反映**梯度变化**，而非离散亚型
- ❌ 不存在明显的自然分界点
- ⚠️ **二值化会丢失连续信息**

### 4.2 二值化合理性评估

#### 不同阈值下的样本分布

**训练集**：

| 阈值 | 类别0 | 类别1 | 平衡度 |
|------|-------|-------|--------|
| 均值(-0.187) | 100 (59.9%) | 67 (40.1%) | 0.670 |
| **中位数(-0.322)** | **84 (50.3%)** | **83 (49.7%)** | **0.988** ⭐ |
| 零值(0.000) | 118 (70.7%) | 49 (29.3%) | 0.415 |

**验证集**：

| 阈值 | 类别0 | 类别1 | 平衡度 |
|------|-------|-------|--------|
| 均值(0.052) | 62 (47.3%) | 69 (52.7%) | 0.899 |
| **中位数(0.081)** | **66 (50.4%)** | **65 (49.6%)** | **0.985** ⭐ |
| 零值(0.000) | 62 (47.3%) | 69 (52.7%) | 0.899 |

#### 二值化建议

**⚠️ 不推荐二值化**

**反对理由**：
1. 标签是单峰连续分布，暗示梯度变化
2. 不存在自然的分界点
3. 二值化会丢失标签的连续信息
4. 可能降低预测精度

**如果必须二值化**：
- 使用中位数作为阈值（两个数据集平衡度接近1.0）
- 设置类别权重
- 同时训练回归模型作为对比

**更好的替代方案**：
1. 🌟 **支持向量回归(SVR)** - 保留完整标签信息
2. 🌟 **三分类** - 低/中/高 (使用[-1, -0.33], [-0.33, 0.33], [0.33, 1])
3. 🌟 **有序回归** - 考虑标签的顺序关系

### 4.3 特征-标签相关性

#### 相关性统计

| 指标 | 训练集 | 验证集 |
|------|--------|--------|
| 总特征数 | 1729 | 1729 |
| 显著相关(p<0.05) | 364 (21.1%) | 195 (11.3%) |
| 强相关(\|r\|>0.5) | 0 (0%) | 0 (0%) |
| 最大相关系数 | 0.398 | 0.350 |

**关键发现**：
- ⚠️ **相关性普遍较弱**：没有任何特征\|r\|>0.5
- ⚠️ **跨数据集不一致**：训练集和验证集Top特征完全不同
- ✅ 仍有一定可预测性：训练集21.1%特征显著

#### Top 10高相关特征

**训练集（正相关为主）**：
1. square_glszm_GrayLevelNonUniformity: r=0.398 ***
2. original_glszm_GrayLevelNonUniformity: r=0.369 ***
3. original_shape_Maximum2DDiameterSlice: r=0.365 ***
4. squareroot_glszm_GrayLevelNonUniformity: r=0.360 ***
5. log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity: r=0.349 ***

**特征类型**：GLSZM纹理特征 + 形状特征（尺寸）

**验证集（负相关为主）**：
1. wavelet-HLH_gldm_LargeDependenceHighGrayLevelEmphasis: r=-0.350 ***
2. wavelet-HHH_firstorder_Kurtosis: r=-0.349 ***
3. wavelet-HLH_glrlm_LongRunHighGrayLevelEmphasis: r=-0.327 ***
4. wavelet-LHL_glcm_MaximumProbability: r=-0.304 ***
5. wavelet-LHL_gldm_LargeDependenceEmphasis: r=-0.301 ***

**特征类型**：小波变换的高阶纹理特征

#### 跨数据集特征一致性

**⚠️ 严重问题**：训练集和验证集的Top 20高相关特征**完全不重叠**！

**可能原因**：
1. 批次效应影响了特征-标签关系
2. 数据源差异（采集协议、患者群体）
3. 样本量较小，相关性估计不稳定
4. 特征与标签的非线性关系在不同数据集表现不同

### 4.4 标签分析可视化

**生成位置**：
- `visualisation/label_analysis_train/` - 训练集（4文件）
- `visualisation/label_analysis_val/` - 验证集（4文件）

**主要图表**：
1. **label_distribution.png** - 标签分布4图（直方图、箱线图、Q-Q图、CDF）
2. **top10_feature_label_scatterplots.png** - Top10特征散点图
3. **feature_label_correlation_pearson.csv** - 所有特征Pearson相关系数
4. **feature_label_correlation_spearman.csv** - 所有特征Spearman相关系数

---

## 5. 建模建议

### 5.1 模型类型选择

#### 推荐方案排序

**🥇 方案1：支持向量回归(SVR)** - 最推荐

```python
from sklearn.svm import SVR

model = SVR(
    kernel='rbf',        # 非线性核捕捉复杂关系
    C=10.0,              # 适度正则化
    gamma='scale',       # 自动缩放
    epsilon=0.1          # ε-不敏感损失
)
```

**理由**：
- ✅ 标签是单峰连续分布，适合回归
- ✅ 保留完整的标签信息
- ✅ 避免二值化的信息损失
- ✅ RBF核可捕捉非线性关系（相关性弱时尤其重要）

**🥈 方案2：三分类SVM**

```python
from sklearn.svm import SVC
import pandas as pd

# 将标签分为低/中/高三类
label_bins = [-np.inf, -0.33, 0.33, np.inf]
labels_3class = pd.cut(labels, bins=label_bins, labels=['Low', 'Medium', 'High'])

model = SVC(
    kernel='rbf',
    C=10.0,
    gamma='scale',
    class_weight='balanced'  # 处理可能的类别不平衡
)
```

**理由**：
- ✅ 保留部分标签的层次信息
- ✅ 比二分类更合理
- ⚠️ 仍然丢失部分信息

**🥉 方案3：二分类SVM（不推荐）**

仅在业务明确要求二值输出时使用：

```python
from sklearn.svm import SVC

# 使用中位数二值化
binary_labels = (labels > -0.322).astype(int)  # 训练集中位数

model = SVC(
    kernel='rbf',
    C=10.0,
    gamma='scale',
    class_weight='balanced'
)
```

### 5.2 特征选择策略

#### 挑战
- 相关性普遍较弱（最大|r|<0.4）
- 跨数据集高相关特征不一致
- 批次效应影响部分特征

#### 策略A：保守稳健法（推荐）

```python
# 1. 选择批次效应小的特征
batch_effect_features = features_with_p_value_gt_0.05

# 2. 选择两个数据集都显著的特征
train_sig = set(features with p<0.05 in train)
val_sig = set(features with p<0.05 in val)
stable_features = train_sig & val_sig

# 3. 优先选择能量特征（批次效应轻）
energy_features = [f for f in features if 'Energy' in f or 'firstorder' in f]

# 4. 使用SelectKBest结合交叉验证
from sklearn.feature_selection import SelectKBest, f_regression

selector = SelectKBest(f_regression, k=50)
X_selected = selector.fit_transform(X_train, y_train)
```

#### 策略B：正则化自动选择

```python
# 使用L1正则化的线性SVR进行特征选择
from sklearn.svm import LinearSVR

# 第一阶段：特征选择
selector = LinearSVR(loss='epsilon_insensitive', C=0.1, max_iter=10000)
selector.fit(X_train, y_train)

# 选择重要特征
important_features = np.abs(selector.coef_) > threshold
X_train_selected = X_train[:, important_features]

# 第二阶段：使用RBF核训练最终模型
model = SVR(kernel='rbf', C=10, gamma='scale')
model.fit(X_train_selected, y_train)
```

#### 策略C：集成学习

```python
from sklearn.ensemble import BaggingRegressor, VotingRegressor

# Bagging减少对单一特征的依赖
ensemble = BaggingRegressor(
    SVR(kernel='rbf', C=10, gamma='scale'),
    n_estimators=10,
    max_samples=0.8,
    max_features=0.8,
    random_state=42
)

# 或使用Voting集成
ensemble = VotingRegressor([
    ('svr_rbf', SVR(kernel='rbf', C=10)),
    ('svr_poly', SVR(kernel='poly', degree=2, C=10)),
    ('ridge', Ridge(alpha=1.0))
])
```

### 5.3 完整建模流程

```python
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 1. 数据加载
train_data = pd.read_csv('data/train.csv')
val_data = pd.read_csv('data/val.csv')

X_train = train_data.iloc[:, 17:-5].values
y_train = train_data.iloc[:, -5].values
X_val = val_data.iloc[:, 17:-5].values
y_val = val_data.iloc[:, -5].values

# 2. 特征选择（基于训练集）
# 移除常数特征和高度相关特征
from sklearn.feature_selection import VarianceThreshold
selector_var = VarianceThreshold(threshold=0.01)
X_train_var = selector_var.fit_transform(X_train)
X_val_var = selector_var.transform(X_val)

# 选择与标签相关的特征
selector = SelectKBest(f_regression, k=100)
X_train_selected = selector.fit_transform(X_train_var, y_train)
X_val_selected = selector.transform(X_val_var)

# 3. 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_selected)
X_val_scaled = scaler.transform(X_val_selected)

# 4. 超参数调优
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'epsilon': [0.01, 0.1, 0.5]
}

svr = SVR(kernel='rbf')
grid_search = GridSearchCV(
    svr, param_grid, 
    cv=5, 
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"最佳参数: {grid_search.best_params_}")
print(f"最佳CV得分: {-grid_search.best_score_:.4f} (MSE)")

# 5. 训练最终模型
best_model = grid_search.best_estimator_

# 6. 交叉验证评估
cv_scores = cross_val_score(
    best_model, X_train_scaled, y_train, 
    cv=5, scoring='r2'
)
print(f"\n交叉验证R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# 7. 验证集评估
y_train_pred = best_model.predict(X_train_scaled)
y_val_pred = best_model.predict(X_val_scaled)

print("\n训练集性能:")
print(f"  R²: {r2_score(y_train, y_train_pred):.4f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")
print(f"  MAE: {mean_absolute_error(y_train, y_train_pred):.4f}")

print("\n验证集性能:")
print(f"  R²: {r2_score(y_val, y_val_pred):.4f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_val, y_val_pred)):.4f}")
print(f"  MAE: {mean_absolute_error(y_val, y_val_pred):.4f}")

# 8. 性能诊断
val_r2 = r2_score(y_val, y_val_pred)
train_r2 = r2_score(y_train, y_train_pred)

if val_r2 < 0.5 * train_r2:
    print("\n⚠️ 警告: 验证集性能远低于训练集，建议:")
    print("  - 检查是否过拟合")
    print("  - 考虑批次校正")
    print("  - 增加正则化强度")
    print("  - 使用更稳健的特征")
```

### 5.4 性能预期

基于相关性分析和批次效应检测：

| 场景 | R² 范围 | 可能性 | 应对策略 |
|------|---------|--------|----------|
| **乐观** | 0.30-0.40 | 中等 | 特征工程+调优得当 |
| **一般** | 0.15-0.25 | 较高 | 基于最大相关性0.4 |
| **悲观** | <0.15 | 较低 | 跨数据集泛化差 |

**提高性能的方法**：
1. 特征工程（多项式交互）
2. 特征组合（PCA降维后训练）
3. 集成学习（Bagging/Stacking）
4. 批次校正（ComBat）
5. 域适应技术

### 5.5 批次校正（可选）

如果验证集性能不佳，考虑批次校正：

```python
# 方法1：ComBat批次校正
from combat.pycombat import pycombat

# 合并训练集和验证集
X_combined = np.vstack([X_train, X_val])
batch_labels = ['train'] * len(X_train) + ['val'] * len(X_val)

# 批次校正
X_corrected = pycombat(X_combined.T, batch_labels).T

# 分离回训练集和验证集
X_train_corrected = X_corrected[:len(X_train)]
X_val_corrected = X_corrected[len(X_train):]

# 方法2：Z-score标准化（分别对两个数据集）
X_train_norm = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)
X_val_norm = (X_val - X_val.mean(axis=0)) / X_val.std(axis=0)

# 方法3：分位数归一化
from sklearn.preprocessing import QuantileTransformer
qt = QuantileTransformer(output_distribution='normal', random_state=42)
X_train_qt = qt.fit_transform(X_train)
X_val_qt = qt.transform(X_val)
```

---

## 6. 附录：使用指南

### 6.1 快速开始

#### 完整分析流程

```bash
# 1. PCA可视化
python run_pca_visualization.py

# 2. 训练vs验证对比
python compare_train_val.py

# 3. 批次效应分析
python analyze_cross_dataset_batch.py

# 4. 标签分布与相关性
python analyze_label_distribution.py
```

#### 单独执行某个分析

```bash
# 只做批次效应分析
python analyze_cross_dataset_batch.py

# 只做标签分析
python analyze_label_distribution.py
```

### 6.2 Python API使用

```python
# PCA可视化
from visualisation.pca_visualization import visualize_pca
visualizer = visualize_pca('data/train.csv', n_components=3)

# 训练vs验证对比
from visualisation.pca_visualization import compare_train_val_distribution
viz, train_pca, val_pca = compare_train_val_distribution()

# 批次效应分析
from visualisation.cross_dataset_batch_analysis import analyze_tiantan_vs_opendb
analyzer, stats = analyze_tiantan_vs_opendb(n_features=12, method='variance')

# 标签分布分析
from visualisation.label_analysis import analyze_label_and_correlations
analyzer, stats, corr = analyze_label_and_correlations('data/train.csv', n_top_features=10)

# 稳定 Lasso 位置已迁移到 preprocessing 目录
from preprocessing.stable_lasso_selection import run_stable_lasso
```

### 6.3 生成文件结构

```
SVM/
├── data/
│   ├── train.csv
│   └── val.csv
│
├── visualisation/
│   ├── train/                              # 训练集PCA
│   ├── val/                                # 验证集PCA
│   ├── comparison/                         # PCA对比
│   ├── cross_dataset_analysis_variance/    # 批次分析-高变异
│   ├── cross_dataset_analysis_differential/# 批次分析-差异最大
│   ├── label_analysis_train/               # 标签分析-训练集
│   └── label_analysis_val/                 # 标签分析-验证集
│
├── models/                                 # 模型保存目录
│
├── 执行脚本/
│   ├── run_pca_visualization.py
│   ├── compare_train_val.py
│   ├── analyze_cross_dataset_batch.py
│   └── analyze_label_distribution.py
│
└── 分析报告/
    └── COMPREHENSIVE_ANALYSIS_REPORT.md    # 本报告
```

### 6.4 核心模块说明

| 模块 | 文件 | 功能 |
|------|------|------|
| PCA可视化 | `visualisation/pca_visualization.py` | PCA降维、2D/3D可视化、训练vs验证对比 |
| 批次效应 | `visualisation/cross_dataset_batch_analysis.py` | 跨数据集特征分布对比、统计检验 |
| 标签分析 | `visualisation/label_analysis.py` | 标签分布、二值化评估、特征相关性 |
| 特征分布 | `visualisation/feature_distribution.py` | 特征分布分析（单数据集批次） |

### 6.5 依赖环境

```bash
pip install pandas numpy matplotlib scikit-learn seaborn scipy
```

或使用Anaconda：
```bash
conda install pandas numpy matplotlib scikit-learn seaborn scipy
```

---

## 7. 总结与结论

### 7.1 核心结论

#### ✅ 可以直接建模
1. **数据质量整体良好**：PCA结构相似，支持跨数据集建模
2. **批次效应可控**：能量特征批次效应轻，可优先使用
3. **标签信息充分**：连续单峰分布，适合回归建模

#### ⚠️ 需要注意的问题
1. **验证集变异大**：PC标准差是训练集的6-11倍
2. **纹理特征批次敏感**：41.7%纹理特征有强批次效应
3. **相关性较弱**：最大|r|<0.4，预测可能有难度
4. **跨数据集特征不一致**：Top特征完全不同

### 7.2 最终建议

#### 🎯 推荐的建模方案

**主方案：支持向量回归(SVR)**
- 目标变量：连续标签（不二值化）
- 特征选择：优先使用能量特征 + 批次效应小的特征
- 核函数：RBF（捕捉非线性关系）
- 验证策略：5折交叉验证 + 独立验证集

**备选方案：三分类SVM**
- 如业务需要分类输出
- 低/中/高三类
- 设置类别权重

#### 🔧 关键实施要点

1. **特征选择**：
   - ✅ 使用能量特征（批次效应轻）
   - ✅ 选择两个数据集都显著的特征
   - ⚠️ 避免小波高阶纹理特征

2. **模型配置**：
   - RBF核 + 适度正则化(C=10-100)
   - 使用GridSearchCV调参
   - 考虑集成学习提高稳定性

3. **性能评估**：
   - 训练集：5折交叉验证
   - 验证集：独立评估
   - 如果val_R² < 0.5×train_R²，考虑批次校正

4. **预期性能**：
   - 目标：R² > 0.20
   - 较好：R² > 0.30
   - 优秀：R² > 0.40

### 7.3 风险与应对

| 风险 | 概率 | 影响 | 应对策略 |
|------|------|------|----------|
| 验证集性能低 | 中 | 高 | 批次校正、域适应、集成学习 |
| 相关性弱导致预测差 | 中 | 高 | 特征工程、非线性核、深度学习 |
| 过拟合 | 中 | 中 | 增加正则化、特征选择、交叉验证 |
| 特征不一致 | 高 | 中 | 稳健特征选择、多模型验证 |

### 7.4 下一步工作

1. ✅ **立即可做**：
   - 使用SVR训练基线模型
   - 评估验证集性能
   - 记录特征重要性

2. 🔧 **如性能不佳**：
   - 实施批次校正
   - 尝试特征工程
   - 考虑集成学习

3. 📊 **持续优化**：
   - 分析预测错误样本
   - 迭代特征选择
   - 探索深度学习方法

---

**报告完成日期**：2026年1月19日  
**分析工具**：Python 3.x (scikit-learn, scipy, matplotlib, seaborn)  
**数据版本**：train.csv (167×1751), val.csv (131×1751)  
**报告作者**：数据分析团队

---

## 附录A：重要特征列表

### 能量特征（批次效应小，推荐使用）
- exponential_firstorder_TotalEnergy
- gradient_firstorder_TotalEnergy
- lbp-3D-m2_firstorder_TotalEnergy
- original_firstorder_TotalEnergy
- square_firstorder_TotalEnergy
- logarithm_firstorder_Energy

### 高相关特征（训练集Top10）
1. square_glszm_GrayLevelNonUniformity
2. original_glszm_GrayLevelNonUniformity
3. original_shape_Maximum2DDiameterSlice
4. squareroot_glszm_GrayLevelNonUniformity
5. log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity

### 批次敏感特征（谨慎使用）
- wavelet-HHL_glszm_LargeAreaLowGrayLevelEmphasis
- wavelet-LLH_gldm_SmallDependenceHighGrayLevelEmphasis
- wavelet-HHL_glrlm_LongRunLowGrayLevelEmphasis
- wavelet-HHL_gldm_LargeDependenceLowGrayLevelEmphasis
- wavelet-LHH_glcm_ClusterProminence

---

## 附录C：稳定Lasso选择的特征

以下特征由 `visualisation/selection/selection_frequency.csv` 经稳定 Lasso（bootstrap=100，阈值=0.6）筛选得到：

- gradient_firstorder_Kurtosis
- square_glszm_GrayLevelNonUniformity
- original_shape_Maximum2DDiameterSlice
- wavelet-LHL_firstorder_Kurtosis
- exponential_gldm_DependenceNonUniformityNormalized
- wavelet-LHH_glszm_GrayLevelNonUniformityNormalized
- lbp-3D-m1_glszm_LowGrayLevelZoneEmphasis
- wavelet-HHL_firstorder_Kurtosis
- original_shape_Sphericity

---

## 附录B：术语表

| 术语 | 说明 |
|------|------|
| PCA | 主成分分析，一种降维方法 |
| 批次效应 | 不同数据源间的系统性差异 |
| SVR | 支持向量回归 |
| SVC | 支持向量分类 |
| GLSZM | 灰度区域大小矩阵纹理特征 |
| GLDM | 灰度依赖矩阵纹理特征 |
| GLRLM | 灰度游程矩阵纹理特征 |
| GLCM | 灰度共生矩阵纹理特征 |
| RBF核 | 径向基函数核，捕捉非线性关系 |
| ComBat | 统计学批次校正方法 |

---

*本报告整合了PCA分析、批次效应检测、标签分布分析的完整结果，为胶质瘤影像组学建模提供全面的数据质量评估和科学建议。*

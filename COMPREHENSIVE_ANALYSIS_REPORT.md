# 胶质瘤影像组学数据分析综合报告

**项目**: 胶质瘤SVM分类模型数据质量评估与可视化分析  
**最新分析日期**: 2026年1月19日（本次已重新跑完全流程）  
**数据**: train/val 影像组学特征表（约 1700 维），标签列位于倒数第 5 列；特征起始列索引 17

---

## 本次执行的流程（已完成）
- PCA 可视化：train 与 val 投影结果已输出到 [visualisation/train](visualisation/train) 和 [visualisation/val](visualisation/val)。
- 批次效应（天坛 vs OpenDB 对照）：t 检验 + Cohen's d 结果写入 [visualisation/cross_dataset_analysis_variance/cross_dataset_statistics.csv](visualisation/cross_dataset_analysis_variance/cross_dataset_statistics.csv)。
- 标签分布与特征-标签相关：直方图、相关系数与散点图输出到 [visualisation/label_analysis_train](visualisation/label_analysis_train) 与 [visualisation/label_analysis_val](visualisation/label_analysis_val)。
- 稳定 Lasso 选特征：批次/方向过滤与稳定选择结果写入 [visualisation/selection](visualisation/selection)。
- 基线 SVR 训练：使用稳定 Lasso 选出的特征，评估结果与模型保存于 [models/out](models/out)。

---

## 关键结果摘要
- **稳定 Lasso 最终特征（9 个）**：
  `gradient_firstorder_Kurtosis`, `square_glszm_GrayLevelNonUniformity`, `original_shape_Maximum2DDiameterSlice`, `wavelet-LHL_firstorder_Kurtosis`, `exponential_gldm_DependenceNonUniformityNormalized`, `wavelet-LHH_glszm_GrayLevelNonUniformityNormalized`, `lbp-3D-m1_glszm_LowGrayLevelZoneEmphasis`, `wavelet-HHL_firstorder_Kurtosis`, `original_shape_Sphericity`。详情见 [visualisation/selection/selected_features.csv](visualisation/selection/selected_features.csv)。
- **选中特征频次表**：见 [visualisation/selection/selection_frequency.csv](visualisation/selection/selection_frequency.csv)。
- **SVR 评估（核 rbf，C=1.0，ε=0.1，5 折 CV）**：
  - 训练集：MAE 0.212，MSE 0.085，R² 0.660
  - 验证集：MAE 0.506，MSE 0.361，R² -0.567，Pearson r 0.172 (p=0.049)
  - 指标文件： [models/out/svr_metrics.json](models/out/svr_metrics.json)；模型+标准化器： [models/out/svr_model.joblib](models/out/svr_model.joblib)
- **批次/方向过滤与差异统计**：
  - 全量 per-feature 统计： [visualisation/selection/batch_stats.csv](visualisation/selection/batch_stats.csv)
  - 保留/剔除特征列表： [visualisation/selection/kept_features_after_batch_filter.csv](visualisation/selection/kept_features_after_batch_filter.csv) / [visualisation/selection/removed_features_due_to_batch_or_direction.csv](visualisation/selection/removed_features_due_to_batch_or_direction.csv)
  - 天坛 vs OpenDB t 检验与效果量： [visualisation/cross_dataset_analysis_variance/cross_dataset_statistics.csv](visualisation/cross_dataset_analysis_variance/cross_dataset_statistics.csv)

---

## 运行中的提示与风险
- 多个特征在相关性或批次检测时为常量，scipy 会提示 Pearson 相关不可定义；结果已回退为 0，不影响流水线执行，但建议后续做零方差过滤。
- Lasso 多次出现收敛告警；可考虑提高 `max_iter`（例如 20000）或增加正则力度以稳定系数。
- SVR 在验证集 R² 为负，提示当前特征/超参对泛化不足；可调参或更换模型。

---

## 下一步建议
1) 特征层面：在入模前做零方差/极低方差剔除，并可尝试标准化后的稳健缩放。  
2) 模型层面：对 SVR 进行网格/贝叶斯调参（C、gamma、epsilon），或试试 ElasticNet/RandomForest/XGBoost 作为对照。  
3) 稳定选择：若收敛问题持续，提升 Lasso `max_iter`，或使用 ElasticNetCV 取代 Lasso。  
4) 评估：增加重复 CV 或外部留出集，观察稳定性；必要时做分层采样避免分布偏差。

---

## 使用与复现
- PCA：`python run_pca_visualization.py`
- 批次效应：`python analyze_cross_dataset_batch.py`
- 标签分布与相关：`python analyze_label_distribution.py`
- 稳定 Lasso：`python -m preprocessing.stable_lasso_selection --train data/train.csv --val data/val.csv --out visualisation/selection --boots 100 --threshold 0.6`
- 基线 SVR：`python run_svr.py --train data/train.csv --val data/val.csv --selected visualisation/selection/selected_features.csv --out models/out --cv 5`

输出目录见上方链接，可直接查看最新产物。

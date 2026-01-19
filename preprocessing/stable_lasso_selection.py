"""
Stable Lasso Selection

功能：
1. 计算每个特征在训练集与验证集之间的批次差异（t检验、Cohen's d）
2. 计算每个特征与连续标签的方向性（Pearson r），保留训练/验证方向一致的特征
3. 基于保留特征，用稳定性选择（bootstrap + Lasso）进行稀疏化筛选

主要输出（默认保存到 `visualisation/selection/`）：
- `batch_stats.csv`：每个特征的均值、p-value、Cohen's d、r_train、r_val
- `selection_frequency.csv`：每个保留特征在多次自助抽样中被 Lasso 选中的频率
- `selected_features.csv`：最终频率 >= threshold 的特征列表

用法示例：
from preprocessing.stable_lasso_selection import run_stable_lasso
run_stable_lasso('data/train.csv','data/val.csv')

"""

from typing import List, Tuple
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from sklearn.utils import resample


def cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x)
    y = np.asarray(y)
    nx = len(x)
    ny = len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx = np.nanstd(x, ddof=1)
    sy = np.nanstd(y, ddof=1)
    # pooled sd
    pooled = np.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled == 0:
        return 0.0
    return (np.nanmean(x) - np.nanmean(y)) / pooled


def analyze_batch_and_direction(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    ttest_alternative: str = 'two-sided'
) -> pd.DataFrame:
    """计算每个特征的批次统计和标签相关性方向

    返回 DataFrame，包含：mean_train, mean_val, p_value, cohens_d, r_train, p_r_train, r_val, p_r_val
    """
    rows = []
    for feat in feature_cols:
        x = train_df[feat].values
        y = val_df[feat].values
        # t-test
        try:
            tstat, pval = stats.ttest_ind(x, y, equal_var=False, nan_policy='omit')
        except Exception:
            pval = 1.0
        d = cohen_d(x, y)
        # correlation with label (train)
        try:
            rtr, ptr = stats.pearsonr(train_df[feat].fillna(0).values, train_df[label_col].fillna(0).values)
        except Exception:
            rtr, ptr = 0.0, 1.0
        try:
            rva, pva = stats.pearsonr(val_df[feat].fillna(0).values, val_df[label_col].fillna(0).values)
        except Exception:
            rva, pva = 0.0, 1.0
        rows.append({
            'feature': feat,
            'mean_train': np.nanmean(x),
            'mean_val': np.nanmean(y),
            'p_value': pval,
            'cohens_d': d,
            'r_train': rtr,
            'p_r_train': ptr,
            'r_val': rva,
            'p_r_val': pva,
        })
    stats_df = pd.DataFrame(rows).set_index('feature')
    return stats_df


def filter_features_by_batch_and_direction(
    stats_df: pd.DataFrame,
    p_thresh: float = 0.05,
    d_thresh: float = 0.5,
    require_direction_consistent: bool = True
) -> Tuple[pd.Index, pd.Index]:
    """根据批次敏感性与方向一致性筛选特征。

    返回 (kept_features, removed_features)
    批次敏感定义：p_value < p_thresh OR |Cohen's d| > d_thresh
    方向一致定义：r_train * r_val > 0
    """
    batch_sensitive = (stats_df['p_value'] < p_thresh) | (stats_df['cohens_d'].abs() > d_thresh)
    if require_direction_consistent:
        direction_consistent = (stats_df['r_train'] * stats_df['r_val']) > 0
    else:
        direction_consistent = pd.Series(True, index=stats_df.index)
    keep_mask = (~batch_sensitive) & (direction_consistent)
    kept = stats_df.index[keep_mask].tolist()
    removed = stats_df.index[~keep_mask].tolist()
    return pd.Index(kept), pd.Index(removed)


def stable_lasso_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_bootstraps: int = 100,
    sample_frac: float = 0.8,
    selection_threshold: float = 0.6,
    random_state: int = 0
) -> Tuple[pd.Series, List[str]]:
    """基于bootstrap的稳定Lasso选择。

    步骤：
    1. 在全训练集上使用LassoCV寻找alpha
    2. 对每次bootstrap，使用该alpha训练Lasso并记录被选中(非0)特征
    3. 计算每个特征的被选中频率，返回频率系列和最终选择列表
    """
    rng = np.random.RandomState(random_state)
    n_samples = X.shape[0]
    scaler = StandardScaler()
    X_scaled_full = scaler.fit_transform(X)

    # 1) 用全量数据做 LassoCV 查找 alpha
    try:
        lcv = LassoCV(cv=5, n_jobs=-1, random_state=random_state, max_iter=5000)
        lcv.fit(X_scaled_full, y)
        alpha = float(lcv.alpha_)
    except Exception:
        alpha = 1e-3

    selection_counts = np.zeros(len(feature_names), dtype=int)
    coefs_accum = np.zeros(len(feature_names), dtype=float)

    for i in range(n_bootstraps):
        idx = resample(np.arange(n_samples), replace=False, n_samples=int(sample_frac * n_samples), random_state=rng.randint(0, 2 ** 31))
        Xb = X[idx]
        yb = y[idx]
        # scale based on bootstrap sample
        scaler_b = StandardScaler()
        Xb_scaled = scaler_b.fit_transform(Xb)
        try:
            model = Lasso(alpha=alpha, max_iter=5000)
            model.fit(Xb_scaled, yb)
            coef = model.coef_
            selected = np.abs(coef) > 1e-8
            selection_counts += selected.astype(int)
            # align coefficients to full-feature space by using scaler_b on full? we just accumulate raw coef on scaled bootstrap basis
            # for stability frequency we only need selection_counts
            coefs_accum += coef
        except Exception:
            continue

    freq = selection_counts / float(n_bootstraps)
    freq_series = pd.Series(freq, index=feature_names).sort_values(ascending=False)
    selected_features = freq_series[freq_series >= selection_threshold].index.tolist()
    return freq_series, selected_features


def run_stable_lasso(
    train_csv: str,
    val_csv: str,
    feature_start: int = 17,
    label_col_index: int = -5,
    output_dir: str = 'visualisation/selection',
    p_thresh: float = 0.05,
    d_thresh: float = 0.5,
    n_bootstraps: int = 100,
    selection_threshold: float = 0.6,
    random_state: int = 0
):
    """主运行函数：读取 CSV、分析批次敏感性、保留方向一致的特征、运行稳定Lasso并保存结果。

    参数说明：
    - `feature_start`：特征列起始索引（0-based），默认与之前代码一致为17
    - `label_col_index`：标签列索引，使用负数定位（如-5）
    """
    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    # 解析列范围
    if label_col_index < 0:
        label_idx = train_df.shape[1] + label_col_index
    else:
        label_idx = label_col_index
    feature_cols = train_df.columns[feature_start:label_idx].tolist()
    label_col = train_df.columns[label_idx]

    # batch & direction analysis
    stats_df = analyze_batch_and_direction(train_df, val_df, feature_cols, label_col)
    stats_df.to_csv(os.path.join(output_dir, 'batch_stats.csv'))

    kept, removed = filter_features_by_batch_and_direction(stats_df, p_thresh=p_thresh, d_thresh=d_thresh)

    # 保存被移除和保留清单
    pd.Series(kept).to_csv(os.path.join(output_dir, 'kept_features_after_batch_filter.csv'), index=False)
    pd.Series(removed).to_csv(os.path.join(output_dir, 'removed_features_due_to_batch_or_direction.csv'), index=False)

    if len(kept) == 0:
        raise ValueError('No features left after batch-direction filtering. 调整 p_thresh/d_thresh 或放宽方向一致性要求。')

    # 构建训练矩阵
    X_train = train_df[kept].values
    y_train = train_df[label_col].values

    freq_series, selected_features = stable_lasso_selection(
        X_train, y_train, list(kept), n_bootstraps=n_bootstraps, selection_threshold=selection_threshold, random_state=random_state
    )

    freq_series.to_csv(os.path.join(output_dir, 'selection_frequency.csv'), header=['frequency'])
    pd.Series(selected_features).to_csv(os.path.join(output_dir, 'selected_features.csv'), index=False)

    # 返回结果以便进一步处理
    return {
        'batch_stats': stats_df,
        'kept_features': kept,
        'removed_features': removed,
        'selection_frequency': freq_series,
        'selected_features': selected_features,
        'output_dir': output_dir
    }


if __name__ == '__main__':
    # 简易命令行示例（便于调试）
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/train.csv')
    parser.add_argument('--val', default='data/val.csv')
    parser.add_argument('--out', default='visualisation/selection')
    parser.add_argument('--boots', type=int, default=100)
    parser.add_argument('--threshold', type=float, default=0.6)
    args = parser.parse_args()

    run_stable_lasso(args.train, args.val, output_dir=args.out, n_bootstraps=args.boots, selection_threshold=args.threshold)

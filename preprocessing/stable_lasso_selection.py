"""
Stable Lasso Selection (preprocessing)

Recreates the stable Lasso selection module used earlier.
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
    pooled = np.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled == 0:
        return 0.0
    return (np.nanmean(x) - np.nanmean(y)) / pooled


def analyze_batch_and_direction(train_df: pd.DataFrame, val_df: pd.DataFrame, feature_cols: List[str], label_col: str) -> pd.DataFrame:
    rows = []
    for feat in feature_cols:
        x = train_df[feat].values
        y = val_df[feat].values
        try:
            tstat, pval = stats.ttest_ind(x, y, equal_var=False, nan_policy='omit')
        except Exception:
            pval = 1.0
        d = cohen_d(x, y)
        try:
            rtr, ptr = stats.pearsonr(train_df[feat].fillna(0).values, train_df[label_col].fillna(0).values)
        except Exception:
            rtr, ptr = 0.0, 1.0
        try:
            rva, pva = stats.pearsonr(val_df[feat].fillna(0).values, val_df[label_col].fillna(0).values)
        except Exception:
            rva, pva = 0.0, 1.0
        rows.append({'feature': feat, 'mean_train': np.nanmean(x), 'mean_val': np.nanmean(y), 'p_value': pval, 'cohens_d': d, 'r_train': rtr, 'p_r_train': ptr, 'r_val': rva, 'p_r_val': pva})
    stats_df = pd.DataFrame(rows).set_index('feature')
    return stats_df


def filter_features_by_batch_and_direction(stats_df: pd.DataFrame, p_thresh: float = 0.05, d_thresh: float = 0.5, require_direction_consistent: bool = True) -> Tuple[pd.Index, pd.Index]:
    batch_sensitive = (stats_df['p_value'] < p_thresh) | (stats_df['cohens_d'].abs() > d_thresh)
    if require_direction_consistent:
        direction_consistent = (stats_df['r_train'] * stats_df['r_val']) > 0
    else:
        direction_consistent = pd.Series(True, index=stats_df.index)
    keep_mask = (~batch_sensitive) & (direction_consistent)
    kept = stats_df.index[keep_mask].tolist()
    removed = stats_df.index[~keep_mask].tolist()
    return pd.Index(kept), pd.Index(removed)


def stable_lasso_selection(X: np.ndarray, y: np.ndarray, feature_names: List[str], n_bootstraps: int = 100, sample_frac: float = 0.8, selection_threshold: float = 0.6, random_state: int = 0) -> Tuple[pd.Series, List[str]]:
    rng = np.random.RandomState(random_state)
    n_samples = X.shape[0]
    scaler = StandardScaler()
    X_scaled_full = scaler.fit_transform(X)
    try:
        lcv = LassoCV(cv=5, n_jobs=-1, random_state=random_state, max_iter=5000)
        lcv.fit(X_scaled_full, y)
        alpha = float(lcv.alpha_)
    except Exception:
        alpha = 1e-3
    selection_counts = np.zeros(len(feature_names), dtype=int)
    for i in range(n_bootstraps):
        idx = resample(np.arange(n_samples), replace=False, n_samples=int(sample_frac * n_samples), random_state=rng.randint(0, 2 ** 31))
        Xb = X[idx]
        yb = y[idx]
        scaler_b = StandardScaler()
        Xb_scaled = scaler_b.fit_transform(Xb)
        try:
            model = Lasso(alpha=alpha, max_iter=5000)
            model.fit(Xb_scaled, yb)
            coef = model.coef_
            selected = np.abs(coef) > 1e-8
            selection_counts += selected.astype(int)
        except Exception:
            continue
    freq = selection_counts / float(n_bootstraps)
    freq_series = pd.Series(freq, index=feature_names).sort_values(ascending=False)
    selected_features = freq_series[freq_series >= selection_threshold].index.tolist()
    return freq_series, selected_features


def run_stable_lasso(train_csv: str, val_csv: str, feature_start: int = 17, label_col_index: int = -5, output_dir: str = 'visualisation/selection', p_thresh: float = 0.05, d_thresh: float = 0.5, n_bootstraps: int = 100, selection_threshold: float = 0.6, random_state: int = 0):
    os.makedirs(output_dir, exist_ok=True)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    if label_col_index < 0:
        label_idx = train_df.shape[1] + label_col_index
    else:
        label_idx = label_col_index
    feature_cols = train_df.columns[feature_start:label_idx].tolist()
    label_col = train_df.columns[label_idx]
    stats_df = analyze_batch_and_direction(train_df, val_df, feature_cols, label_col)
    stats_df.to_csv(os.path.join(output_dir, 'batch_stats.csv'))
    kept, removed = filter_features_by_batch_and_direction(stats_df, p_thresh=p_thresh, d_thresh=d_thresh)
    pd.Series(kept).to_csv(os.path.join(output_dir, 'kept_features_after_batch_filter.csv'), index=False)
    pd.Series(removed).to_csv(os.path.join(output_dir, 'removed_features_due_to_batch_or_direction.csv'), index=False)
    if len(kept) == 0:
        raise ValueError('No features left after batch-direction filtering. 调整 p_thresh/d_thresh 或放宽方向一致性要求。')
    X_train = train_df[kept].values
    y_train = train_df[label_col].values
    freq_series, selected_features = stable_lasso_selection(X_train, y_train, list(kept), n_bootstraps=n_bootstraps, selection_threshold=selection_threshold, random_state=random_state)
    freq_series.to_csv(os.path.join(output_dir, 'selection_frequency.csv'), header=['frequency'])
    pd.Series(selected_features).to_csv(os.path.join(output_dir, 'selected_features.csv'), index=False)
    return {'batch_stats': stats_df, 'kept_features': kept, 'removed_features': removed, 'selection_frequency': freq_series, 'selected_features': selected_features, 'output_dir': output_dir}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/train.csv')
    parser.add_argument('--val', default='data/val.csv')
    parser.add_argument('--out', default='visualisation/selection')
    parser.add_argument('--boots', type=int, default=100)
    parser.add_argument('--threshold', type=float, default=0.6)
    args = parser.parse_args()
    run_stable_lasso(args.train, args.val, output_dir=args.out, n_bootstraps=args.boots, selection_threshold=args.threshold)

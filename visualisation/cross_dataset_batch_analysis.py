"""
Minimal cross-dataset batch analysis: per-feature t-test and effect size.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats


def cohen_d(x, y):
    x = np.asarray(x); y = np.asarray(y)
    nx = len(x); ny = len(y)
    sx = np.nanstd(x, ddof=1); sy = np.nanstd(y, ddof=1)
    pooled = np.sqrt(((nx-1)*sx**2 + (ny-1)*sy**2)/(nx+ny-2)) if nx+ny>2 else np.nan
    if pooled == 0 or np.isnan(pooled):
        return 0.0
    return (np.nanmean(x)-np.nanmean(y))/pooled


def analyze_tiantan_vs_opendb(train_csv='data/train.csv', val_csv='data/val.csv', feature_start=17, label_index=-5, out_dir='visualisation/cross_dataset_analysis_variance', n_features=12):
    os.makedirs(out_dir, exist_ok=True)
    tr = pd.read_csv(train_csv); va = pd.read_csv(val_csv)
    if label_index<0:
        label_idx = tr.shape[1]+label_index
    else:
        label_idx = label_index
    features = tr.columns[feature_start:label_idx]
    rows = []
    for f in features:
        x = tr[f].values; y = va[f].values
        try:
            t, p = stats.ttest_ind(x,y, equal_var=False, nan_policy='omit')
        except Exception:
            p = 1.0
        d = cohen_d(x,y)
        rows.append({'feature':f, 'mean_train':np.nanmean(x), 'mean_val':np.nanmean(y), 'p':p, 'cohens_d':d})
    df = pd.DataFrame(rows).set_index('feature')
    df.to_csv(os.path.join(out_dir,'cross_dataset_statistics.csv'))
    return df

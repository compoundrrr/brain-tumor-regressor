"""
Minimal label distribution and feature-label correlation analysis.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


def analyze_label_and_correlations(csv_path='data/train.csv', feature_start=17, label_index=-5, out_dir='visualisation/label_analysis_train', n_top_features=10):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    if label_index<0:
        label_idx = df.shape[1]+label_index
    else:
        label_idx = label_index
    features = df.columns[feature_start:label_idx]
    label = df.iloc[:,label_idx].values
    # distribution plot
    plt.figure(figsize=(6,4))
    plt.hist(label, bins=30)
    plt.title('Label histogram')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir,'label_distribution.png'))
    plt.close()
    # correlations
    rows = []
    for f in features:
        try:
            r,p = stats.pearsonr(df[f].fillna(0).values, df.iloc[:,label_idx].fillna(0).values)
        except Exception:
            r,p = 0.0,1.0
        rows.append({'feature':f,'r':r,'p':p})
    corr_df = pd.DataFrame(rows).set_index('feature').sort_values('r',ascending=False)
    corr_df.to_csv(os.path.join(out_dir,'feature_label_correlation_pearson.csv'))
    # top scatterplots
    top = corr_df.head(n_top_features).index.tolist()
    fig, axs = plt.subplots(n_top_features,1,figsize=(6,2*n_top_features))
    for i,f in enumerate(top):
        axs[i].scatter(df[f].values, label, s=10)
        axs[i].set_ylabel('label')
        axs[i].set_xlabel(f)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir,'top{}_feature_label_scatterplots.png'.format(n_top_features)))
    plt.close()
    return {'corr':corr_df, 'top':top}

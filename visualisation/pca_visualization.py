"""
Minimal PCA visualization utilities.
"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def _prepare_pca(df, feature_start=17, label_index=-5, n_components=3):
    if label_index < 0:
        label_idx = df.shape[1] + label_index
    else:
        label_idx = label_index
    X = df.iloc[:, feature_start:label_idx].values
    y = df.iloc[:, label_idx].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(Xs)
    return pcs, pca.explained_variance_ratio_, y


def visualize_pca(csv_path, out_dir='visualisation', feature_start=17, label_index=-5, n_components=3):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    pcs, var_ratio, y = _prepare_pca(df, feature_start, label_index, n_components)
    # 2D
    plt.figure(figsize=(6,5))
    plt.scatter(pcs[:,0], pcs[:,1], c='C0', s=20)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA 2D')
    plt.tight_layout()
    p2 = os.path.join(out_dir, os.path.basename(csv_path).replace('.csv','')+ '_pca_2d.png')
    plt.savefig(p2)
    plt.close()
    # variance
    plt.figure(figsize=(6,3))
    plt.bar(np.arange(len(var_ratio))+1, var_ratio*100)
    plt.xlabel('PC')
    plt.ylabel('Variance (%)')
    plt.tight_layout()
    pvar = os.path.join(out_dir, os.path.basename(csv_path).replace('.csv','')+ '_pca_variance.png')
    plt.savefig(pvar)
    plt.close()
    return {'pcs':pcs, 'var_ratio':var_ratio, 'images':[p2,pvar]}


def compare_train_val_distribution(train_csv='data/train.csv', val_csv='data/val.csv', out_dir='visualisation/comparison'):
    os.makedirs(out_dir, exist_ok=True)
    tr = pd.read_csv(train_csv)
    va = pd.read_csv(val_csv)
    p_tr = visualize_pca(train_csv, out_dir=out_dir)
    p_va = visualize_pca(val_csv, out_dir=out_dir)
    return {'train':p_tr,'val':p_va}

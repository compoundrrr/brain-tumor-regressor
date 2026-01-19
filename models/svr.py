"""
Simple SVR training/evaluation module that accepts feature lists produced by the Lasso selection step.

Usage from Python API:
  from models.svr import train_and_evaluate_svr
  train_and_evaluate_svr(...)

This file also provides a CLI wrapper via `run_svr.py`.
"""
from typing import List, Optional, Tuple
import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _read_selected_features(path: str) -> List[str]:
    df = pd.read_csv(path, header=None)
    vals = df[0].astype(str).tolist()
    # Drop any sentinel '0' first row or empty rows
    features = [v.strip() for v in vals if v and v.strip() and v.strip() != '0']
    return features


def _infer_label_column(df: pd.DataFrame, label_col: Optional[str], label_col_index: int, feature_start: int) -> str:
    if label_col:
        if label_col not in df.columns:
            raise ValueError(f"Specified label column '{label_col}' not found in data columns.")
        return label_col
    # fallback to index rule used in stable_lasso_selection: negative index relative to end
    if label_col_index < 0:
        label_idx = df.shape[1] + label_col_index
    else:
        label_idx = label_col_index
    return df.columns[label_idx]


def train_and_evaluate_svr(train_csv: str,
                           val_csv: str,
                           selected_features_csv: str,
                           out_dir: str = 'models/out',
                           label_col: Optional[str] = None,
                           feature_start: int = 17,
                           label_col_index: int = -5,
                           kernel: str = 'rbf',
                           C: float = 1.0,
                           epsilon: float = 0.1,
                           gamma: str = 'scale',
                           cv_folds: int = 5,
                           save_model: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    features = _read_selected_features(selected_features_csv)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    label_name = _infer_label_column(train_df, label_col, label_col_index, feature_start)

    # ensure features exist in the data
    present = [f for f in features if f in train_df.columns]
    missing = [f for f in features if f not in train_df.columns]
    if len(present) == 0:
        raise ValueError('None of the selected features are present in training CSV columns.')

    X_train = train_df[present].values
    y_train = train_df[label_name].values
    X_val = val_df[present].values
    y_val = val_df[label_name].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    svr = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)

    # cross-validated score on training set (negative MSE for scoring -> convert)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=0)
    neg_mse_scores = cross_val_score(svr, X_train_scaled, y_train, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    cv_mse = -float(np.mean(neg_mse_scores))

    # fit on full training set
    svr.fit(X_train_scaled, y_train)

    # predictions and metrics
    y_pred_train = svr.predict(X_train_scaled)
    y_pred_val = svr.predict(X_val_scaled)

    metrics = {
        'cv_mse_train': cv_mse,
        'train_mae': float(mean_absolute_error(y_train, y_pred_train)),
        'train_mse': float(mean_squared_error(y_train, y_pred_train)),
        'train_r2': float(r2_score(y_train, y_pred_train)),
        'val_mae': float(mean_absolute_error(y_val, y_pred_val)),
        'val_mse': float(mean_squared_error(y_val, y_pred_val)),
        'val_r2': float(r2_score(y_val, y_pred_val)),
    }
    # pearson r on predictions vs true for val
    try:
        r_val, p_val = stats.pearsonr(y_val, y_pred_val)
        metrics['val_pearson_r'] = float(r_val)
        metrics['val_pearson_p'] = float(p_val)
    except Exception:
        metrics['val_pearson_r'] = None
        metrics['val_pearson_p'] = None

    # save artifacts
    with open(os.path.join(out_dir, 'svr_metrics.json'), 'w') as fh:
        json.dump({'metrics': metrics, 'used_features': present, 'missing_features': missing}, fh, indent=2)

    # save model + scaler
    if save_model:
        joblib.dump({'model': svr, 'scaler': scaler, 'features': present, 'label': label_name}, os.path.join(out_dir, 'svr_model.joblib'))

    return {'metrics': metrics, 'model_artifact': os.path.join(out_dir, 'svr_model.joblib') if save_model else None,
            'metrics_file': os.path.join(out_dir, 'svr_metrics.json'), 'used_features': present, 'missing_features': missing}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train and evaluate SVR using Lasso-selected features')
    parser.add_argument('--train', default='data/train.csv')
    parser.add_argument('--val', default='data/val.csv')
    parser.add_argument('--selected', default='visualisation/selection/selected_features.csv')
    parser.add_argument('--out', default='models/out')
    parser.add_argument('--label', default=None)
    parser.add_argument('--feature-start', type=int, default=17)
    parser.add_argument('--label-index', type=int, default=-5)
    parser.add_argument('--kernel', default='rbf')
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--epsilon', type=float, default=0.1)
    parser.add_argument('--gamma', default='scale')
    parser.add_argument('--cv', type=int, default=5)
    parser.add_argument('--no-save-model', action='store_true')
    args = parser.parse_args()
    res = train_and_evaluate_svr(args.train, args.val, args.selected, out_dir=args.out, label_col=args.label, feature_start=args.feature_start, label_col_index=args.label_index, kernel=args.kernel, C=args.C, epsilon=args.epsilon, gamma=args.gamma, cv_folds=args.cv, save_model=(not args.no_save_model))
    print('SVR run complete. Metrics saved to', res['metrics_file'])

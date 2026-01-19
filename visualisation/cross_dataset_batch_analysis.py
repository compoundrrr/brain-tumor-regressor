"""
跨数据集批次效应分析
比较训练集(天坛医院)和验证集(开源基因库)之间的特征分布差异
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats


class CrossDatasetBatchAnalyzer:
    """跨数据集批次分析器"""
    
    def __init__(self, train_path, val_path, feature_start_col=17, feature_end_col=-5):
        """
        初始化分析器
        
        Parameters:
        -----------
        train_path : str
            训练集路径(天坛医院)
        val_path : str
            验证集路径(开源基因库)
        feature_start_col : int
            特征起始列
        feature_end_col : int
            特征结束列
        """
        print("正在读取数据...")
        
        # 读取训练集
        self.train_data = pd.read_csv(train_path)
        print(f"训练集(天坛医院): {self.train_data.shape}")
        
        # 读取验证集
        self.val_data = pd.read_csv(val_path)
        print(f"验证集(开源基因库): {self.val_data.shape}")
        
        # 提取特征
        self.train_features = self.train_data.iloc[:, feature_start_col:feature_end_col]
        self.val_features = self.val_data.iloc[:, feature_start_col:feature_end_col]
        
        self.feature_names = self.train_features.columns.tolist()
        self.n_features = len(self.feature_names)
        
        print(f"特征数量: {self.n_features}")
    
    def select_features(self, method='variance', n_features=12):
        """
        选择要分析的特征
        
        Parameters:
        -----------
        method : str
            选择方法: 'variance'(高方差), 'random'(随机), 'differential'(差异最大)
        n_features : int
            选择数量
        
        Returns:
        --------
        selected_features : list
            选中的特征列表
        """
        if method == 'variance':
            # 选择高方差特征(基于训练集)
            variances = self.train_features.var()
            top_features = variances.nlargest(n_features)
            selected_features = top_features.index.tolist()
            
            print(f"\n选择的 {n_features} 个高变异特征:")
            for i, (feat, var) in enumerate(top_features.items(), 1):
                print(f"  {i}. {feat}: variance = {var:.4f}")
        
        elif method == 'random':
            # 随机选择
            np.random.seed(42)
            selected_features = np.random.choice(
                self.feature_names, 
                size=min(n_features, self.n_features), 
                replace=False
            ).tolist()
            
            print(f"\n随机选择的 {n_features} 个特征")
        
        elif method == 'differential':
            # 选择两个数据集差异最大的特征
            mean_diffs = []
            for feat in self.feature_names:
                train_mean = self.train_features[feat].mean()
                val_mean = self.val_features[feat].mean()
                train_std = self.train_features[feat].std()
                
                # 标准化的均值差异
                diff = abs(val_mean - train_mean) / (train_std + 1e-10)
                mean_diffs.append((feat, diff))
            
            mean_diffs.sort(key=lambda x: x[1], reverse=True)
            selected_features = [feat for feat, _ in mean_diffs[:n_features]]
            
            print(f"\n选择的 {n_features} 个差异最大的特征:")
            for i, (feat, diff) in enumerate(mean_diffs[:n_features], 1):
                print(f"  {i}. {feat}: normalized_diff = {diff:.4f}")
        
        return selected_features
    
    def plot_distribution_comparison(
        self,
        features,
        plot_type='both',
        n_cols=3,
        figsize_per_plot=(6, 4),
        output_path=None
    ):
        """
        绘制特征分布对比图
        
        Parameters:
        -----------
        features : list
            要绘制的特征列表
        plot_type : str
            'hist', 'kde', 'both'
        n_cols : int
            每行子图数量
        figsize_per_plot : tuple
            每个子图大小
        output_path : str
            保存路径
        """
        n_features = len(features)
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows)
        )
        
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        # 颜色
        color_train = '#3498db'  # 蓝色 - 天坛医院
        color_val = '#e74c3c'    # 红色 - 开源基因库
        
        stats_data = []
        
        for idx, feature in enumerate(features):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            # 获取数据
            train_values = self.train_features[feature].dropna().values
            val_values = self.val_features[feature].dropna().values
            
            # 绘制直方图
            if plot_type in ['hist', 'both']:
                ax.hist(train_values, bins=30, alpha=0.4, color=color_train, 
                       label='Tiantan Hospital', density=True)
                ax.hist(val_values, bins=30, alpha=0.4, color=color_val, 
                       label='Open Database', density=True)
            
            # 绘制密度曲线
            if plot_type in ['kde', 'both']:
                try:
                    kde_train = stats.gaussian_kde(train_values)
                    xs_train = np.linspace(train_values.min(), train_values.max(), 200)
                    ax.plot(xs_train, kde_train(xs_train), color=color_train, 
                           linewidth=2.5, label='Tiantan Hospital' if plot_type == 'kde' else '')
                    
                    kde_val = stats.gaussian_kde(val_values)
                    xs_val = np.linspace(val_values.min(), val_values.max(), 200)
                    ax.plot(xs_val, kde_val(xs_val), color=color_val, 
                           linewidth=2.5, label='Open Database' if plot_type == 'kde' else '')
                except:
                    pass
            
            # 标注均值线
            mean_train = np.mean(train_values)
            mean_val = np.mean(val_values)
            ax.axvline(mean_train, color=color_train, linestyle='--', alpha=0.8, linewidth=2)
            ax.axvline(mean_val, color=color_val, linestyle='--', alpha=0.8, linewidth=2)
            
            # 计算统计量
            t_stat, p_value = stats.ttest_ind(train_values, val_values)
            
            stats_data.append({
                'Feature': feature,
                'Tiantan_Mean': mean_train,
                'Tiantan_Std': np.std(train_values),
                'Tiantan_N': len(train_values),
                'OpenDB_Mean': mean_val,
                'OpenDB_Std': np.std(val_values),
                'OpenDB_N': len(val_values),
                'Mean_Diff': mean_val - mean_train,
                'Std_Diff': np.std(val_values) - np.std(train_values),
                'T_Statistic': t_stat,
                'P_Value': p_value,
                'Significant': '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else ''
            })
            
            # 设置标题和标签
            sig_marker = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else ''
            ax.set_title(f'{feature}\np={p_value:.4f} {sig_marker}', fontsize=9, fontweight='bold')
            ax.set_xlabel('Feature Value', fontsize=8)
            ax.set_ylabel('Density', fontsize=8)
            ax.legend(fontsize=7, loc='best')
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
        
        # 隐藏多余子图
        for idx in range(n_features, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.suptitle('Feature Distribution Comparison: Tiantan Hospital vs Open Database',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"已保存: {output_path}")
        
        plt.close()
        
        return pd.DataFrame(stats_data)
    
    def plot_batch_effect_heatmap(self, stats_df, output_path):
        """绘制批次效应热图"""
        
        # 计算标准化的差异
        mean_diff = stats_df['Mean_Diff'].values
        std_diff = stats_df['Std_Diff'].values
        
        # 标准化
        mean_diff_norm = (mean_diff - mean_diff.mean()) / (mean_diff.std() + 1e-10)
        std_diff_norm = (std_diff - std_diff.mean()) / (std_diff.std() + 1e-10)
        
        # 创建热图数据
        heatmap_data = pd.DataFrame({
            'Mean Shift': mean_diff_norm,
            'Std Shift': std_diff_norm
        }, index=stats_df['Feature'])
        
        # 绘制
        fig, ax = plt.subplots(figsize=(8, max(6, len(stats_df) * 0.4)))
        
        sns.heatmap(
            heatmap_data,
            cmap='RdBu_r',
            center=0,
            annot=True,
            fmt='.2f',
            cbar_kws={'label': 'Normalized Difference'},
            linewidths=0.5,
            ax=ax
        )
        
        ax.set_title('Batch Effect Heatmap\n(Open Database - Tiantan Hospital)',
                    fontsize=13, fontweight='bold', pad=15)
        ax.set_xlabel('Effect Type', fontsize=11)
        ax.set_ylabel('Feature', fontsize=11)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"已保存: {output_path}")
    
    def plot_effect_size_analysis(self, stats_df, output_path):
        """绘制效应量分析图"""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 均值差异条形图
        ax1 = axes[0, 0]
        colors = ['red' if p < 0.05 else 'gray' for p in stats_df['P_Value']]
        ax1.barh(range(len(stats_df)), stats_df['Mean_Diff'], color=colors, alpha=0.7)
        ax1.set_yticks(range(len(stats_df)))
        ax1.set_yticklabels(stats_df['Feature'], fontsize=8)
        ax1.set_xlabel('Mean Difference (OpenDB - Tiantan)', fontsize=10)
        ax1.set_title('Mean Shift per Feature', fontsize=11, fontweight='bold')
        ax1.axvline(0, color='black', linestyle='--', linewidth=1)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # 2. 标准差差异条形图
        ax2 = axes[0, 1]
        ax2.barh(range(len(stats_df)), stats_df['Std_Diff'], color=colors, alpha=0.7)
        ax2.set_yticks(range(len(stats_df)))
        ax2.set_yticklabels(stats_df['Feature'], fontsize=8)
        ax2.set_xlabel('Std Difference (OpenDB - Tiantan)', fontsize=10)
        ax2.set_title('Variance Shift per Feature', fontsize=11, fontweight='bold')
        ax2.axvline(0, color='black', linestyle='--', linewidth=1)
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. P值分布
        ax3 = axes[1, 0]
        ax3.hist(stats_df['P_Value'], bins=20, color='steelblue', alpha=0.7, edgecolor='black')
        ax3.axvline(0.05, color='red', linestyle='--', linewidth=2, label='p=0.05')
        ax3.axvline(0.01, color='darkred', linestyle='--', linewidth=2, label='p=0.01')
        ax3.set_xlabel('P-Value', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('P-Value Distribution', fontsize=11, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 显著性统计
        ax4 = axes[1, 1]
        sig_counts = {
            'p < 0.001\n(***)': (stats_df['P_Value'] < 0.001).sum(),
            'p < 0.01\n(**)': ((stats_df['P_Value'] >= 0.001) & (stats_df['P_Value'] < 0.01)).sum(),
            'p < 0.05\n(*)': ((stats_df['P_Value'] >= 0.01) & (stats_df['P_Value'] < 0.05)).sum(),
            'p >= 0.05\n(ns)': (stats_df['P_Value'] >= 0.05).sum()
        }
        
        colors_sig = ['darkred', 'red', 'orange', 'lightgray']
        ax4.bar(range(len(sig_counts)), list(sig_counts.values()), color=colors_sig, alpha=0.7, edgecolor='black')
        ax4.set_xticks(range(len(sig_counts)))
        ax4.set_xticklabels(list(sig_counts.keys()), fontsize=9)
        ax4.set_ylabel('Number of Features', fontsize=10)
        ax4.set_title('Significance Level Distribution', fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 在柱子上标注数值
        for i, (label, count) in enumerate(sig_counts.items()):
            ax4.text(i, count + 0.3, str(count), ha='center', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"已保存: {output_path}")
    
    def analyze_batch_effects(self, n_features=12, method='variance', output_dir='visualisation/cross_dataset_analysis'):
        """
        完整的跨数据集批次效应分析
        
        Parameters:
        -----------
        n_features : int
            分析的特征数量
        method : str
            特征选择方法: 'variance', 'random', 'differential'
        output_dir : str
            输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "=" * 70)
        print("跨数据集批次效应分析")
        print("天坛医院 vs 开源基因库")
        print("=" * 70)
        
        # 选择特征
        features = self.select_features(method=method, n_features=n_features)
        
        # 1. 绘制分布对比图 (both)
        print("\n正在绘制分布对比图 (直方图+密度图)...")
        stats_df = self.plot_distribution_comparison(
            features=features,
            plot_type='both',
            n_cols=3,
            output_path=output_path / 'cross_dataset_distributions_both.png'
        )
        
        # 2. 绘制纯密度图
        print("\n正在绘制密度对比图...")
        self.plot_distribution_comparison(
            features=features,
            plot_type='kde',
            n_cols=3,
            output_path=output_path / 'cross_dataset_distributions_kde.png'
        )
        
        # 3. 保存统计信息
        stats_path = output_path / 'cross_dataset_statistics.csv'
        stats_df.to_csv(stats_path, index=False)
        print(f"\n已保存统计信息: {stats_path}")
        
        # 4. 绘制批次效应热图
        print("\n正在绘制批次效应热图...")
        self.plot_batch_effect_heatmap(
            stats_df,
            output_path / 'cross_dataset_heatmap.png'
        )
        
        # 5. 绘制效应量分析图
        print("\n正在绘制效应量分析图...")
        self.plot_effect_size_analysis(
            stats_df,
            output_path / 'cross_dataset_effect_sizes.png'
        )
        
        # 6. 统计分析报告
        print("\n" + "=" * 70)
        print("批次效应统计报告")
        print("=" * 70)
        
        print(f"\n数据规模:")
        print(f"  天坛医院(训练集): {len(self.train_data)} 样本")
        print(f"  开源基因库(验证集): {len(self.val_data)} 样本")
        print(f"  分析特征数: {len(features)}")
        
        # 显著性统计
        n_sig_001 = (stats_df['P_Value'] < 0.001).sum()
        n_sig_01 = (stats_df['P_Value'] < 0.01).sum()
        n_sig_05 = (stats_df['P_Value'] < 0.05).sum()
        
        print(f"\n显著性统计:")
        print(f"  p < 0.001 (***): {n_sig_001}/{len(features)} ({n_sig_001/len(features)*100:.1f}%)")
        print(f"  p < 0.01  (**) : {n_sig_01}/{len(features)} ({n_sig_01/len(features)*100:.1f}%)")
        print(f"  p < 0.05  (*)  : {n_sig_05}/{len(features)} ({n_sig_05/len(features)*100:.1f}%)")
        
        # 最显著的特征
        print(f"\n最显著的批次效应特征 (Top 5):")
        top5 = stats_df.nsmallest(5, 'P_Value')
        for i, row in top5.iterrows():
            print(f"  {row['Feature']}")
            print(f"    天坛医院: mean={row['Tiantan_Mean']:.2f}, std={row['Tiantan_Std']:.2f}")
            print(f"    开源基因库: mean={row['OpenDB_Mean']:.2f}, std={row['OpenDB_Std']:.2f}")
            print(f"    p-value: {row['P_Value']:.6f} {row['Significant']}")
        
        # 均值和方差偏移
        mean_shift_positive = (stats_df['Mean_Diff'] > 0).sum()
        std_shift_positive = (stats_df['Std_Diff'] > 0).sum()
        
        print(f"\n系统性偏移分析:")
        print(f"  均值偏移方向:")
        print(f"    开源基因库 > 天坛医院: {mean_shift_positive}/{len(features)} ({mean_shift_positive/len(features)*100:.1f}%)")
        print(f"    开源基因库 < 天坛医院: {len(features)-mean_shift_positive}/{len(features)} ({(len(features)-mean_shift_positive)/len(features)*100:.1f}%)")
        print(f"  方差偏移方向:")
        print(f"    开源基因库 > 天坛医院: {std_shift_positive}/{len(features)} ({std_shift_positive/len(features)*100:.1f}%)")
        print(f"    开源基因库 < 天坛医院: {len(features)-std_shift_positive}/{len(features)} ({(len(features)-std_shift_positive)/len(features)*100:.1f}%)")
        
        print("\n" + "=" * 70)
        print(f"分析完成! 结果已保存至 {output_path}")
        print("=" * 70)
        
        return stats_df


def analyze_tiantan_vs_opendb(
    train_path='data/train.csv',
    val_path='data/val.csv',
    n_features=12,
    method='variance',
    output_dir='visualisation/cross_dataset_analysis'
):
    """
    便捷函数: 分析天坛医院与开源基因库的批次效应
    
    Parameters:
    -----------
    train_path : str
        训练集路径(天坛医院)
    val_path : str
        验证集路径(开源基因库)
    n_features : int
        分析的特征数量
    method : str
        特征选择方法: 'variance'(高变异), 'differential'(差异最大)
    output_dir : str
        输出目录
    """
    analyzer = CrossDatasetBatchAnalyzer(train_path, val_path)
    stats_df = analyzer.analyze_batch_effects(
        n_features=n_features,
        method=method,
        output_dir=output_dir
    )
    return analyzer, stats_df


if __name__ == '__main__':
    # 执行分析
    analyzer, stats_df = analyze_tiantan_vs_opendb(
        n_features=12,
        method='variance'
    )

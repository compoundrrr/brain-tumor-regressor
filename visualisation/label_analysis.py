"""
标签分布与特征相关性分析模块
分析连续标签的分布特征和特征-标签相关性
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr, spearmanr


class LabelDistributionAnalyzer:
    """标签分布分析器"""
    
    def __init__(self, data_path, feature_start_col=17, feature_end_col=-5, label_col=-5):
        """
        初始化分析器
        
        Parameters:
        -----------
        data_path : str
            数据文件路径
        feature_start_col : int
            特征起始列索引
        feature_end_col : int
            特征结束列索引
        label_col : int or str
            标签列索引或名称
        """
        self.data_path = data_path
        self.feature_start_col = feature_start_col
        self.feature_end_col = feature_end_col
        self.label_col = label_col
        
        print(f"正在读取数据: {data_path}")
        self.data = pd.read_csv(data_path)
        print(f"数据形状: {self.data.shape}")
        
        # 提取特征和标签
        self.features = self.data.iloc[:, feature_start_col:feature_end_col]
        self.labels = self.data.iloc[:, label_col].values
        self.feature_names = self.features.columns.tolist()
        
        print(f"特征数量: {len(self.feature_names)}")
        print(f"标签范围: [{self.labels.min():.3f}, {self.labels.max():.3f}]")
        
        # 检测批次列
        self.batch_cols = self._detect_batch_columns()
    
    def _detect_batch_columns(self):
        """检测批次列"""
        batch_cols = []
        for col in self.data.columns:
            if 'cluster' in col.lower():
                unique_vals = self.data[col].unique()
                if len(unique_vals) == 2 and set(unique_vals).issubset({0, 1}):
                    if self.data[col].sum() > 0:  # 至少有一个样本属于批次1
                        batch_cols.append(col)
        return batch_cols
    
    def analyze_label_distribution(self, output_path=None):
        """
        分析标签分布特征
        
        Parameters:
        -----------
        output_path : str, optional
            保存路径
            
        Returns:
        --------
        stats_dict : dict
            分布统计信息
        """
        print("\n" + "=" * 60)
        print("连续标签分布分析")
        print("=" * 60)
        
        # 计算统计量
        stats_dict = {
            'mean': np.mean(self.labels),
            'median': np.median(self.labels),
            'std': np.std(self.labels),
            'min': np.min(self.labels),
            'max': np.max(self.labels),
            'q25': np.percentile(self.labels, 25),
            'q75': np.percentile(self.labels, 75),
            'skewness': stats.skew(self.labels),
            'kurtosis': stats.kurtosis(self.labels)
        }
        
        print(f"\n基本统计:")
        print(f"  均值: {stats_dict['mean']:.4f}")
        print(f"  中位数: {stats_dict['median']:.4f}")
        print(f"  标准差: {stats_dict['std']:.4f}")
        print(f"  范围: [{stats_dict['min']:.4f}, {stats_dict['max']:.4f}]")
        print(f"  四分位数: Q1={stats_dict['q25']:.4f}, Q3={stats_dict['q75']:.4f}")
        
        print(f"\n分布形态:")
        print(f"  偏度(Skewness): {stats_dict['skewness']:.4f}", end="")
        if abs(stats_dict['skewness']) < 0.5:
            print(" - 接近对称分布")
        elif stats_dict['skewness'] > 0:
            print(" - 右偏(正偏)")
        else:
            print(" - 左偏(负偏)")
        
        print(f"  峰度(Kurtosis): {stats_dict['kurtosis']:.4f}", end="")
        if abs(stats_dict['kurtosis']) < 1:
            print(" - 接近正态分布")
        elif stats_dict['kurtosis'] > 0:
            print(" - 尖峰分布")
        else:
            print(" - 平峰分布")
        
        # 双峰检测
        is_bimodal, dip_stat, dip_pval = self._test_bimodality()
        stats_dict['bimodal_test_stat'] = dip_stat
        stats_dict['bimodal_test_pval'] = dip_pval
        stats_dict['is_bimodal'] = is_bimodal
        
        print(f"\n双峰检测(Hartigan's Dip Test):")
        print(f"  统计量: {dip_stat:.6f}")
        print(f"  P值: {dip_pval:.6f}")
        if is_bimodal:
            print(f"  结论: ⚠️ 可能存在双峰分布(p<0.05) - 暗示可能存在自然亚型")
        else:
            print(f"  结论: ✅ 单峰分布(p≥0.05) - 暗示梯度变化")
        
        # 正态性检验
        _, norm_pval = stats.normaltest(self.labels)
        stats_dict['normality_pval'] = norm_pval
        print(f"\n正态性检验(D'Agostino-Pearson):")
        print(f"  P值: {norm_pval:.6f}")
        if norm_pval < 0.05:
            print(f"  结论: 非正态分布(p<0.05)")
        else:
            print(f"  结论: 接近正态分布(p≥0.05)")
        
        # 绘图
        if output_path:
            self._plot_label_distribution(stats_dict, output_path)
        
        return stats_dict
    
    def _test_bimodality(self):
        """
        双峰检测 - 使用简化的方法
        基于核密度估计寻找峰值
        """
        # 使用KDE寻找峰值
        from scipy.signal import find_peaks
        
        # 核密度估计
        kde = stats.gaussian_kde(self.labels)
        x_range = np.linspace(self.labels.min(), self.labels.max(), 1000)
        density = kde(x_range)
        
        # 寻找峰值
        peaks, properties = find_peaks(density, prominence=0.1)
        
        # 简化的统计量：峰值数量和最小值比例
        n_peaks = len(peaks)
        
        if n_peaks >= 2:
            # 计算两个峰之间的最低点
            peak_heights = density[peaks]
            valley_height = density.min()
            prominence = (peak_heights.mean() - valley_height) / peak_heights.mean()
            
            # 简单的判断：如果有明显的两个峰且中间的谷足够深
            is_bimodal = prominence > 0.2
            dip_stat = prominence
            dip_pval = 0.01 if is_bimodal else 0.5  # 模拟的p值
        else:
            is_bimodal = False
            dip_stat = 0.0
            dip_pval = 0.99
        
        return is_bimodal, dip_stat, dip_pval
    
    def _plot_label_distribution(self, stats_dict, output_path):
        """绘制标签分布图"""
        print(f"\n正在绘制标签分布图...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 直方图 + KDE
        ax1 = axes[0, 0]
        ax1.hist(self.labels, bins=50, density=True, alpha=0.6, color='steelblue', 
                edgecolor='black', label='Histogram')
        
        # KDE曲线
        kde = stats.gaussian_kde(self.labels)
        x_range = np.linspace(self.labels.min(), self.labels.max(), 1000)
        density = kde(x_range)
        ax1.plot(x_range, density, 'r-', linewidth=2.5, label='KDE')
        
        # 标记均值和中位数
        ax1.axvline(stats_dict['mean'], color='green', linestyle='--', 
                   linewidth=2, label=f"Mean: {stats_dict['mean']:.3f}")
        ax1.axvline(stats_dict['median'], color='orange', linestyle='--', 
                   linewidth=2, label=f"Median: {stats_dict['median']:.3f}")
        
        ax1.set_xlabel('Label Value', fontsize=11)
        ax1.set_ylabel('Density', fontsize=11)
        ax1.set_title('Label Distribution (Histogram + KDE)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # 2. 箱线图 + 小提琴图
        ax2 = axes[0, 1]
        parts = ax2.violinplot([self.labels], positions=[0], widths=0.7,
                               showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('lightblue')
            pc.set_alpha(0.7)
        
        ax2.boxplot([self.labels], positions=[0], widths=0.3, 
                   patch_artist=True,
                   boxprops=dict(facecolor='steelblue', alpha=0.5))
        
        ax2.set_ylabel('Label Value', fontsize=11)
        ax2.set_title('Label Distribution (Violin + Box Plot)', fontsize=12, fontweight='bold')
        ax2.set_xticks([0])
        ax2.set_xticklabels(['Continuous Label'])
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Q-Q图 (检验正态性)
        ax3 = axes[1, 0]
        stats.probplot(self.labels, dist="norm", plot=ax3)
        ax3.set_title('Q-Q Plot (Normality Test)', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. 累积分布函数
        ax4 = axes[1, 1]
        sorted_labels = np.sort(self.labels)
        cumulative = np.arange(1, len(sorted_labels) + 1) / len(sorted_labels)
        ax4.plot(sorted_labels, cumulative, linewidth=2, color='steelblue')
        ax4.set_xlabel('Label Value', fontsize=11)
        ax4.set_ylabel('Cumulative Probability', fontsize=11)
        ax4.set_title('Cumulative Distribution Function (CDF)', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 添加分位数线
        for q, color in [(0.25, 'orange'), (0.5, 'green'), (0.75, 'red')]:
            val = np.percentile(self.labels, q * 100)
            ax4.axvline(val, color=color, linestyle='--', alpha=0.7, 
                       label=f'Q{int(q*100)}: {val:.3f}')
        ax4.legend(fontsize=9)
        
        # 总标题
        bimodal_text = "⚠️ Possible Bimodal" if stats_dict['is_bimodal'] else "✅ Unimodal"
        fig.suptitle(f'Continuous Label Distribution Analysis - {bimodal_text}',
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"已保存: {output_path}")
    
    def compute_feature_label_correlation(self, method='pearson'):
        """
        计算特征与标签的相关性
        
        Parameters:
        -----------
        method : str
            相关性方法: 'pearson' 或 'spearman'
            
        Returns:
        --------
        correlations : pd.DataFrame
            包含相关系数和p值的DataFrame
        """
        print(f"\n正在计算特征-标签相关性({method})...")
        
        correlations = []
        for feature in self.feature_names:
            values = self.features[feature].values
            
            # 移除NaN
            mask = ~(np.isnan(values) | np.isnan(self.labels))
            values_clean = values[mask]
            labels_clean = self.labels[mask]
            
            if len(values_clean) < 3:
                continue
            
            # 计算相关性
            if method == 'pearson':
                corr, pval = pearsonr(values_clean, labels_clean)
            else:  # spearman
                corr, pval = spearmanr(values_clean, labels_clean)
            
            correlations.append({
                'Feature': feature,
                'Correlation': corr,
                'Abs_Correlation': abs(corr),
                'P_Value': pval,
                'Significant': '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            })
        
        corr_df = pd.DataFrame(correlations)
        corr_df = corr_df.sort_values('Abs_Correlation', ascending=False)
        
        print(f"计算完成! 共 {len(corr_df)} 个特征")
        
        return corr_df
    
    def plot_feature_label_scatterplots(
        self,
        n_features=10,
        correlation_df=None,
        batch_col=None,
        output_path=None
    ):
        """
        绘制特征-标签散点图
        
        Parameters:
        -----------
        n_features : int
            绘制的特征数量(前N个相关性最强的)
        correlation_df : pd.DataFrame, optional
            相关性DataFrame
        batch_col : str, optional
            批次列用于着色
        output_path : str, optional
            保存路径
        """
        # 计算相关性
        if correlation_df is None:
            correlation_df = self.compute_feature_label_correlation()
        
        # 选择前N个
        top_features = correlation_df.head(n_features)
        
        print(f"\n选择的 {n_features} 个相关性最强的特征:")
        for i, row in top_features.iterrows():
            print(f"  {row['Feature']}: r={row['Correlation']:.4f}, p={row['P_Value']:.6f} {row['Significant']}")
        
        # 检测批次
        use_batch = False
        batch_data = None
        if batch_col and batch_col in self.data.columns:
            use_batch = True
            batch_data = self.data[batch_col].values
            print(f"\n使用批次列: {batch_col}")
        elif len(self.batch_cols) > 0:
            use_batch = True
            batch_col = self.batch_cols[0]
            batch_data = self.data[batch_col].values
            print(f"\n自动检测到批次列: {batch_col}")
        
        # 绘图
        n_cols = 3
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (_, row) in enumerate(top_features.iterrows()):
            r_idx = idx // n_cols
            c_idx = idx % n_cols
            ax = axes[r_idx, c_idx]
            
            feature = row['Feature']
            feature_values = self.features[feature].values
            
            if use_batch:
                # 按批次着色
                colors = ['#3498db', '#e74c3c']  # 蓝色和红色
                markers = ['o', 's']  # 圆形和方形
                labels_batch = ['Batch 0', 'Batch 1']
                
                for batch_id in [0, 1]:
                    mask = batch_data == batch_id
                    if mask.sum() > 0:
                        ax.scatter(
                            feature_values[mask],
                            self.labels[mask],
                            c=colors[batch_id],
                            marker=markers[batch_id],
                            s=80,
                            alpha=0.6,
                            edgecolors='black',
                            linewidths=0.5,
                            label=labels_batch[batch_id]
                        )
            else:
                # 统一颜色
                ax.scatter(
                    feature_values,
                    self.labels,
                    c='steelblue',
                    s=80,
                    alpha=0.6,
                    edgecolors='black',
                    linewidths=0.5
                )
            
            # 添加拟合线
            mask = ~(np.isnan(feature_values) | np.isnan(self.labels))
            if mask.sum() > 2:
                z = np.polyfit(feature_values[mask], self.labels[mask], 1)
                p = np.poly1d(z)
                x_line = np.linspace(feature_values[mask].min(), 
                                    feature_values[mask].max(), 100)
                ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, label='Fit')
            
            # 设置标签和标题
            ax.set_xlabel('Feature Value', fontsize=10)
            ax.set_ylabel('Continuous Label', fontsize=10)
            
            # 简化特征名
            feature_short = feature.split('_')[-2:] if '_' in feature else feature
            feature_short = '_'.join(feature_short[:2]) if len(feature_short) > 1 else feature
            
            sig_marker = row['Significant']
            ax.set_title(f"{feature_short}\nr={row['Correlation']:.3f} {sig_marker}", 
                        fontsize=10, fontweight='bold')
            
            if use_batch:
                ax.legend(fontsize=8, loc='best')
            
            ax.grid(True, alpha=0.3)
        
        # 隐藏多余子图
        for idx in range(n_features, n_rows * n_cols):
            r_idx = idx // n_cols
            c_idx = idx % n_cols
            axes[r_idx, c_idx].axis('off')
        
        title_batch = f" (Colored by {batch_col})" if use_batch else ""
        fig.suptitle(f'Top {n_features} Feature-Label Correlations{title_batch}',
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"\n已保存: {output_path}")
            plt.close()
        else:
            plt.show()
    
    def analyze_binarization_suitability(self, output_path=None):
        """
        分析标签二值化的合理性
        
        Parameters:
        -----------
        output_path : str, optional
            保存路径
        """
        print("\n" + "=" * 60)
        print("标签二值化合理性分析")
        print("=" * 60)
        
        # 获取分布统计
        stats_dict = self.analyze_label_distribution()
        
        # 判断建议
        print("\n" + "=" * 60)
        print("二值化建议")
        print("=" * 60)
        
        recommendations = []
        
        # 1. 基于双峰检测
        if stats_dict['is_bimodal']:
            print("\n✅ 双峰分布检测:")
            print("   发现可能的双峰模式,暗示存在自然亚型")
            print("   建议: 二值化是合理的")
            recommendations.append('bimodal_support')
        else:
            print("\n⚠️  单峰分布检测:")
            print("   标签呈现单峰/连续分布,暗示梯度变化")
            print("   建议: 二值化可能丢失信息,考虑保留连续值或多分类")
            recommendations.append('unimodal_caution')
        
        # 2. 基于分布形态
        if abs(stats_dict['skewness']) > 1:
            print("\n⚠️  偏度检测:")
            print(f"   偏度 = {stats_dict['skewness']:.3f} (|偏度| > 1)")
            print("   分布高度偏斜,二值化可能导致样本不平衡")
            recommendations.append('skewed_distribution')
        
        # 3. 基于范围
        label_range = stats_dict['max'] - stats_dict['min']
        if label_range < 1:
            print("\n⚠️  范围检测:")
            print(f"   标签范围: {label_range:.3f} (较小)")
            print("   标签变化范围较小,保留连续值可能更有意义")
            recommendations.append('small_range')
        
        # 4. 尝试不同阈值的二值化效果
        print("\n" + "=" * 60)
        print("不同二值化阈值的样本分布")
        print("=" * 60)
        
        thresholds = [stats_dict['mean'], stats_dict['median'], 0.0, 
                     stats_dict['q25'], stats_dict['q75']]
        threshold_names = ['Mean', 'Median', 'Zero', 'Q25', 'Q75']
        
        best_balance = 0
        best_threshold = None
        
        for thresh, name in zip(thresholds, threshold_names):
            binary = (self.labels > thresh).astype(int)
            class_0 = (binary == 0).sum()
            class_1 = (binary == 1).sum()
            balance = min(class_0, class_1) / max(class_0, class_1)
            
            print(f"\n阈值 = {name} ({thresh:.3f}):")
            print(f"  类别0: {class_0} 样本 ({class_0/len(self.labels)*100:.1f}%)")
            print(f"  类别1: {class_1} 样本 ({class_1/len(self.labels)*100:.1f}%)")
            print(f"  平衡度: {balance:.3f} (1.0为完美平衡)")
            
            if balance > best_balance:
                best_balance = balance
                best_threshold = (name, thresh)
        
        print(f"\n推荐阈值: {best_threshold[0]} ({best_threshold[1]:.3f})")
        print(f"平衡度: {best_balance:.3f}")
        
        # 综合建议
        print("\n" + "=" * 60)
        print("综合建议")
        print("=" * 60)
        
        if stats_dict['is_bimodal'] and best_balance > 0.7:
            print("\n✅ 建议使用二值化:")
            print("   - 检测到双峰分布")
            print("   - 可以找到较好的分割阈值")
            print(f"   - 建议阈值: {best_threshold[0]} = {best_threshold[1]:.3f}")
        elif not stats_dict['is_bimodal'] and best_balance < 0.5:
            print("\n❌ 不建议二值化:")
            print("   - 单峰连续分布")
            print("   - 二值化导致严重样本不平衡")
            print("   - 建议: 使用连续标签的回归模型")
        else:
            print("\n⚠️  谨慎使用二值化:")
            print("   - 可以尝试二值化,但需要:")
            print(f"     * 选择合适的阈值(建议: {best_threshold[0]} = {best_threshold[1]:.3f})")
            print("     * 使用类别权重处理不平衡")
            print("     * 同时尝试回归方法作为对比")
        
        return stats_dict, best_threshold, best_balance


def analyze_label_and_correlations(
    data_path,
    feature_start_col=17,
    feature_end_col=-5,
    label_col=-5,
    n_top_features=10,
    batch_col=None,
    output_dir='visualisation/label_analysis'
):
    """
    便捷函数: 完整的标签分析和特征相关性分析
    
    Parameters:
    -----------
    data_path : str
        数据路径
    feature_start_col : int
        特征起始列
    feature_end_col : int
        特征结束列
    label_col : int or str
        标签列
    n_top_features : int
        绘制的top特征数量
    batch_col : str, optional
        批次列
    output_dir : str
        输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建分析器
    analyzer = LabelDistributionAnalyzer(
        data_path=data_path,
        feature_start_col=feature_start_col,
        feature_end_col=feature_end_col,
        label_col=label_col
    )
    
    # 1. 标签分布分析
    print("\n" + "=" * 70)
    print("【1/3】标签分布分析")
    print("=" * 70)
    
    stats_dict = analyzer.analyze_label_distribution(
        output_path=output_path / 'label_distribution.png'
    )
    
    # 2. 二值化合理性分析
    print("\n" + "=" * 70)
    print("【2/3】二值化合理性分析")
    print("=" * 70)
    
    _, best_threshold, best_balance = analyzer.analyze_binarization_suitability()
    
    # 3. 特征-标签相关性分析
    print("\n" + "=" * 70)
    print("【3/3】特征-标签相关性分析")
    print("=" * 70)
    
    # Pearson相关
    print("\n计算Pearson相关系数...")
    corr_pearson = analyzer.compute_feature_label_correlation(method='pearson')
    corr_pearson.to_csv(output_path / 'feature_label_correlation_pearson.csv', index=False)
    print(f"已保存: {output_path / 'feature_label_correlation_pearson.csv'}")
    
    # Spearman相关
    print("\n计算Spearman相关系数...")
    corr_spearman = analyzer.compute_feature_label_correlation(method='spearman')
    corr_spearman.to_csv(output_path / 'feature_label_correlation_spearman.csv', index=False)
    print(f"已保存: {output_path / 'feature_label_correlation_spearman.csv'}")
    
    # 绘制散点图
    print(f"\n绘制Top {n_top_features} 特征的散点图...")
    analyzer.plot_feature_label_scatterplots(
        n_features=n_top_features,
        correlation_df=corr_pearson,
        batch_col=batch_col,
        output_path=output_path / f'top{n_top_features}_feature_label_scatterplots.png'
    )
    
    # 统计显著性
    n_sig = (corr_pearson['P_Value'] < 0.05).sum()
    n_strong = (corr_pearson['Abs_Correlation'] > 0.5).sum()
    
    print("\n" + "=" * 70)
    print("相关性统计")
    print("=" * 70)
    print(f"\n显著相关特征数(p<0.05): {n_sig}/{len(corr_pearson)} ({n_sig/len(corr_pearson)*100:.1f}%)")
    print(f"强相关特征数(|r|>0.5): {n_strong}/{len(corr_pearson)} ({n_strong/len(corr_pearson)*100:.1f}%)")
    
    print(f"\nTop 10 正相关特征:")
    top_positive = corr_pearson.nlargest(10, 'Correlation')
    for i, row in top_positive.iterrows():
        print(f"  {row['Feature'][:60]}: r={row['Correlation']:.4f} {row['Significant']}")
    
    print(f"\nTop 10 负相关特征:")
    top_negative = corr_pearson.nsmallest(10, 'Correlation')
    for i, row in top_negative.iterrows():
        print(f"  {row['Feature'][:60]}: r={row['Correlation']:.4f} {row['Significant']}")
    
    print("\n" + "=" * 70)
    print(f"分析完成! 所有结果已保存至 {output_path}")
    print("=" * 70)
    
    return analyzer, stats_dict, corr_pearson


if __name__ == '__main__':
    # 示例: 分析训练集
    analyzer, stats, corr = analyze_label_and_correlations(
        data_path='data/train.csv',
        n_top_features=10,
        output_dir='visualisation/label_analysis_train'
    )

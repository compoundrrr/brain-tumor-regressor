"""
PCA可视化模块
实现对高维特征数据的主成分分析和可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from pathlib import Path


class PCAVisualizer:
    """PCA可视化器"""
    
    def __init__(self, n_components=3, random_state=42):
        """
        初始化PCA可视化器
        
        Parameters:
        -----------
        n_components : int, default=3
            主成分数量,默认3个
        random_state : int, default=42
            随机种子
        """
        self.n_components = n_components
        self.random_state = random_state
        self.pca = None
        self.scaler = StandardScaler()
        self.pca_data = None
        
    def fit_transform(self, data, feature_start_col=17, feature_end_col=-5):
        """
        对数据进行PCA降维
        
        Parameters:
        -----------
        data : pd.DataFrame
            输入数据
        feature_start_col : int, default=17
            特征起始列索引(第18列,index=17)
        feature_end_col : int, default=-5
            特征结束列索引(倒数第5列)
            
        Returns:
        --------
        pca_result : np.ndarray
            降维后的数据
        """
        # 提取特征列
        features = data.iloc[:, feature_start_col:feature_end_col]
        
        # 标准化
        features_scaled = self.scaler.fit_transform(features)
        
        # PCA降维
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        pca_result = self.pca.fit_transform(features_scaled)
        
        # 保存结果
        self.pca_data = pd.DataFrame(
            pca_result,
            columns=[f'PC{i+1}' for i in range(self.n_components)]
        )
        
        return pca_result
    
    def get_explained_variance(self):
        """获取解释方差比例"""
        if self.pca is None:
            raise ValueError("请先调用fit_transform方法")
        return self.pca.explained_variance_ratio_
    
    def plot_2d(self, data, label_col=-5, batch_col=None, 
                save_path=None, figsize=(12, 8), title='PCA 2D可视化'):
        """
        绘制2D PCA可视化图
        
        Parameters:
        -----------
        data : pd.DataFrame
            原始数据
        label_col : int or str, default=-5
            标签列(倒数第5列,连续值[-1,1])
        batch_col : str, optional
            批次列名,用于着色
        save_path : str, optional
            保存路径
        figsize : tuple, default=(12, 8)
            图形大小
        title : str
            图标题
        """
        if self.pca_data is None:
            raise ValueError("请先调用fit_transform方法")
        
        # 获取标签
        if isinstance(label_col, int):
            labels = data.iloc[:, label_col].values
        else:
            labels = data[label_col].values
        
        # 根据连续标签离散化为不同形状
        # 将[-1, 1]区间分成3个区间: [-1, -0.33), [-0.33, 0.33), [0.33, 1]
        label_bins = [-np.inf, -0.33, 0.33, np.inf]
        label_categories = pd.cut(labels, bins=label_bins, labels=['Low', 'Medium', 'High'])
        
        # 形状映射
        marker_map = {'Low': 'o', 'Medium': 's', 'High': '^'}
        
        # 获取批次信息
        if batch_col is not None:
            batches = data[batch_col].values
        else:
            # 如果没有指定批次列,使用聚类标签或创建单一批次
            cluster_cols = [col for col in data.columns if 'cluster' in col.lower()]
            if cluster_cols:
                # 选择第一个非零聚类作为批次
                for col in cluster_cols:
                    if data[col].sum() > 0:
                        batches = data[col].values
                        batch_col = col
                        break
                else:
                    batches = np.ones(len(data))
                    batch_col = 'batch'
            else:
                batches = np.ones(len(data))
                batch_col = 'batch'
        
        # 创建图形
        fig, ax = plt.subplots(figsize=figsize)
        
        # 获取解释方差
        var_ratio = self.get_explained_variance()
        
        # 绘制散点图
        unique_batches = np.unique(batches)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_batches)))
        
        for i, batch in enumerate(unique_batches):
            batch_mask = batches == batch
            
            for label_cat in ['Low', 'Medium', 'High']:
                label_mask = label_categories == label_cat
                mask = batch_mask & label_mask
                
                if mask.sum() > 0:
                    ax.scatter(
                        self.pca_data.loc[mask, 'PC1'],
                        self.pca_data.loc[mask, 'PC2'],
                        c=[colors[i]],
                        marker=marker_map[label_cat],
                        s=100,
                        alpha=0.6,
                        label=f'{batch_col}={batch}, Label={label_cat}',
                        edgecolors='black',
                        linewidth=0.5
                    )
        
        # 设置标签和标题
        ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.2f}%)', fontsize=12)
        ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.2f}%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 图例
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                 frameon=True, fancybox=True, shadow=True)
        
        # 网格
        ax.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图形已保存至: {save_path}")
        
        plt.show()
        
    def plot_3d(self, data, label_col=-5, batch_col=None,
                save_path=None, figsize=(14, 10), title='PCA 3D可视化'):
        """
        绘制3D PCA可视化图
        
        Parameters:
        -----------
        data : pd.DataFrame
            原始数据
        label_col : int or str, default=-5
            标签列(倒数第5列,连续值[-1,1])
        batch_col : str, optional
            批次列名,用于着色
        save_path : str, optional
            保存路径
        figsize : tuple, default=(14, 10)
            图形大小
        title : str
            图标题
        """
        if self.pca_data is None or self.n_components < 3:
            raise ValueError("请先调用fit_transform方法并确保n_components>=3")
        
        from mpl_toolkits.mplot3d import Axes3D
        
        # 获取标签
        if isinstance(label_col, int):
            labels = data.iloc[:, label_col].values
        else:
            labels = data[label_col].values
        
        # 根据连续标签离散化为不同形状
        label_bins = [-np.inf, -0.33, 0.33, np.inf]
        label_categories = pd.cut(labels, bins=label_bins, labels=['Low', 'Medium', 'High'])
        
        # 形状映射
        marker_map = {'Low': 'o', 'Medium': 's', 'High': '^'}
        
        # 获取批次信息
        if batch_col is not None:
            batches = data[batch_col].values
        else:
            cluster_cols = [col for col in data.columns if 'cluster' in col.lower()]
            if cluster_cols:
                for col in cluster_cols:
                    if data[col].sum() > 0:
                        batches = data[col].values
                        batch_col = col
                        break
                else:
                    batches = np.ones(len(data))
                    batch_col = 'batch'
            else:
                batches = np.ones(len(data))
                batch_col = 'batch'
        
        # 创建3D图形
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # 获取解释方差
        var_ratio = self.get_explained_variance()
        
        # 绘制3D散点图
        unique_batches = np.unique(batches)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_batches)))
        
        for i, batch in enumerate(unique_batches):
            batch_mask = batches == batch
            
            for label_cat in ['Low', 'Medium', 'High']:
                label_mask = label_categories == label_cat
                mask = batch_mask & label_mask
                
                if mask.sum() > 0:
                    ax.scatter(
                        self.pca_data.loc[mask, 'PC1'],
                        self.pca_data.loc[mask, 'PC2'],
                        self.pca_data.loc[mask, 'PC3'],
                        c=[colors[i]],
                        marker=marker_map[label_cat],
                        s=100,
                        alpha=0.6,
                        label=f'{batch_col}={batch}, Label={label_cat}',
                        edgecolors='black',
                        linewidth=0.5
                    )
        
        # 设置标签和标题
        ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.2f}%)', fontsize=12)
        ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.2f}%)', fontsize=12)
        ax.set_zlabel(f'PC3 ({var_ratio[2]*100:.2f}%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 图例
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
                 frameon=True, fancybox=True, shadow=True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图形已保存至: {save_path}")
        
        plt.show()
    
    def plot_variance_explained(self, save_path=None, figsize=(10, 6)):
        """
        绘制累积解释方差图
        
        Parameters:
        -----------
        save_path : str, optional
            保存路径
        figsize : tuple, default=(10, 6)
            图形大小
        """
        if self.pca is None:
            raise ValueError("请先调用fit_transform方法")
        
        var_ratio = self.pca.explained_variance_ratio_
        cumsum_var = np.cumsum(var_ratio)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 解释方差柱状图
        ax1.bar(range(1, len(var_ratio) + 1), var_ratio * 100, alpha=0.7, color='steelblue')
        ax1.set_xlabel('主成分', fontsize=12)
        ax1.set_ylabel('解释方差比例 (%)', fontsize=12)
        ax1.set_title('各主成分解释方差', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # 累积解释方差折线图
        ax2.plot(range(1, len(cumsum_var) + 1), cumsum_var * 100, 
                marker='o', linestyle='-', linewidth=2, markersize=8, color='coral')
        ax2.axhline(y=90, color='red', linestyle='--', alpha=0.7, label='90%')
        ax2.set_xlabel('主成分数量', fontsize=12)
        ax2.set_ylabel('累积解释方差 (%)', fontsize=12)
        ax2.set_title('累积解释方差', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图形已保存至: {save_path}")
        
        plt.show()


def visualize_pca(data_path, label_col=-5, batch_col=None, 
                  n_components=3, output_dir='visualisation'):
    """
    完整的PCA可视化流程
    
    Parameters:
    -----------
    data_path : str
        数据文件路径
    label_col : int or str, default=-5
        标签列
    batch_col : str, optional
        批次列名
    n_components : int, default=3
        主成分数量
    output_dir : str, default='visualisation'
        输出目录
    """
    # 读取数据
    print(f"正在读取数据: {data_path}")
    data = pd.read_csv(data_path)
    print(f"数据形状: {data.shape}")
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 初始化可视化器
    visualizer = PCAVisualizer(n_components=n_components)
    
    # PCA降维
    print("\n正在进行PCA降维...")
    visualizer.fit_transform(data, feature_start_col=17, feature_end_col=-5)
    
    # 打印解释方差
    var_ratio = visualizer.get_explained_variance()
    print(f"\n主成分解释方差比例:")
    for i, ratio in enumerate(var_ratio):
        print(f"  PC{i+1}: {ratio*100:.2f}%")
    print(f"  累计: {sum(var_ratio)*100:.2f}%")
    
    # 绘制解释方差图
    print("\n正在绘制解释方差图...")
    visualizer.plot_variance_explained(
        save_path=output_path / 'pca_variance_explained.png'
    )
    
    # 绘制2D可视化
    print("\n正在绘制2D PCA可视化...")
    visualizer.plot_2d(
        data,
        label_col=label_col,
        batch_col=batch_col,
        save_path=output_path / 'pca_2d_visualization.png',
        title='PCA 2D可视化 (按批次着色,按标签分形状)'
    )
    
    # 绘制3D可视化
    if n_components >= 3:
        print("\n正在绘制3D PCA可视化...")
        visualizer.plot_3d(
            data,
            label_col=label_col,
            batch_col=batch_col,
            save_path=output_path / 'pca_3d_visualization.png',
            title='PCA 3D可视化 (按批次着色,按标签分形状)'
        )
    
    print(f"\n可视化完成!结果已保存至 {output_path}")
    
    return visualizer


def compare_train_val_distribution(
    train_path='data/train.csv',
    val_path='data/val.csv',
    label_col=-5,
    batch_col=None,
    n_components=3,
    output_dir='visualisation/comparison'
):
    """
    对比训练集和验证集的PCA分布
    
    Parameters:
    -----------
    train_path : str
        训练集数据路径
    val_path : str
        验证集数据路径
    label_col : int or str
        标签列索引或名称
    batch_col : str, optional
        批次列名称,如果为None则自动检测
    n_components : int, default=3
        主成分数量
    output_dir : str
        输出目录
    """
    print("=" * 60)
    print("训练集 vs 验证集 PCA分布对比")
    print("=" * 60)
    
    # 读取数据
    print(f"\n正在读取训练集: {train_path}")
    train_data = pd.read_csv(train_path)
    print(f"训练集形状: {train_data.shape}")
    
    print(f"\n正在读取验证集: {val_path}")
    val_data = pd.read_csv(val_path)
    print(f"验证集形状: {val_data.shape}")
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 使用训练集拟合PCA
    print("\n正在使用训练集拟合PCA...")
    visualizer = PCAVisualizer(n_components=n_components)
    train_pca = visualizer.fit_transform(train_data, feature_start_col=17, feature_end_col=-5)
    
    # 打印训练集解释方差
    var_ratio = visualizer.get_explained_variance()
    print(f"\n训练集主成分解释方差比例:")
    for i, ratio in enumerate(var_ratio):
        print(f"  PC{i+1}: {ratio*100:.2f}%")
    print(f"  累计: {sum(var_ratio)*100:.2f}%")
    
    # 使用相同的PCA转换验证集
    print("\n正在转换验证集...")
    val_features = val_data.iloc[:, 17:-5].values
    val_features_scaled = visualizer.scaler.transform(val_features)
    val_pca = visualizer.pca.transform(val_features_scaled)
    
    # 获取标签
    train_labels = train_data.iloc[:, label_col].values
    val_labels = val_data.iloc[:, label_col].values
    
    # 标签离散化
    label_bins = [-1, -0.33, 0.33, 1]
    label_names = ['Low', 'Medium', 'High']
    train_label_cat = pd.cut(train_labels, bins=label_bins, labels=label_names, include_lowest=True)
    val_label_cat = pd.cut(val_labels, bins=label_bins, labels=label_names, include_lowest=True)
    
    # 标记形状映射
    markers = {'Low': 'o', 'Medium': 's', 'High': '^'}
    
    # 1. 绘制2D对比图
    print("\n正在绘制2D PCA对比图...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # 子图1: 训练集
    ax1 = axes[0]
    for label_type in label_names:
        mask = train_label_cat == label_type
        ax1.scatter(
            train_pca[mask, 0], train_pca[mask, 1],
            marker=markers[label_type],
            alpha=0.6,
            s=100,
            label=f'Train-{label_type}',
            edgecolors='black',
            linewidths=0.5
        )
    ax1.set_xlabel(f'PC1 ({var_ratio[0]*100:.2f}%)', fontsize=12)
    ax1.set_ylabel(f'PC2 ({var_ratio[1]*100:.2f}%)', fontsize=12)
    ax1.set_title('Training Set', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 验证集
    ax2 = axes[1]
    for label_type in label_names:
        mask = val_label_cat == label_type
        ax2.scatter(
            val_pca[mask, 0], val_pca[mask, 1],
            marker=markers[label_type],
            alpha=0.6,
            s=100,
            label=f'Val-{label_type}',
            edgecolors='black',
            linewidths=0.5
        )
    ax2.set_xlabel(f'PC1 ({var_ratio[0]*100:.2f}%)', fontsize=12)
    ax2.set_ylabel(f'PC2 ({var_ratio[1]*100:.2f}%)', fontsize=12)
    ax2.set_title('Validation Set', fontsize=14, fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 子图3: 叠加对比
    ax3 = axes[2]
    for label_type in label_names:
        mask_train = train_label_cat == label_type
        mask_val = val_label_cat == label_type
        ax3.scatter(
            train_pca[mask_train, 0], train_pca[mask_train, 1],
            marker=markers[label_type],
            alpha=0.4,
            s=100,
            label=f'Train-{label_type}',
            edgecolors='blue',
            linewidths=1.5,
            c='lightblue'
        )
        ax3.scatter(
            val_pca[mask_val, 0], val_pca[mask_val, 1],
            marker=markers[label_type],
            alpha=0.4,
            s=100,
            label=f'Val-{label_type}',
            edgecolors='red',
            linewidths=1.5,
            c='lightcoral'
        )
    ax3.set_xlabel(f'PC1 ({var_ratio[0]*100:.2f}%)', fontsize=12)
    ax3.set_ylabel(f'PC2 ({var_ratio[1]*100:.2f}%)', fontsize=12)
    ax3.set_title('Train vs Val Overlay', fontsize=14, fontweight='bold')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = output_path / 'comparison_2d_pca.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")
    
    # 2. 绘制分布密度对比
    print("\n正在绘制分布密度对比图...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # PC1分布
    axes[0, 0].hist(train_pca[:, 0], bins=30, alpha=0.5, label='Train', color='blue', density=True)
    axes[0, 0].hist(val_pca[:, 0], bins=30, alpha=0.5, label='Val', color='red', density=True)
    axes[0, 0].set_xlabel('PC1', fontsize=12)
    axes[0, 0].set_ylabel('Density', fontsize=12)
    axes[0, 0].set_title('PC1 Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # PC2分布
    axes[0, 1].hist(train_pca[:, 1], bins=30, alpha=0.5, label='Train', color='blue', density=True)
    axes[0, 1].hist(val_pca[:, 1], bins=30, alpha=0.5, label='Val', color='red', density=True)
    axes[0, 1].set_xlabel('PC2', fontsize=12)
    axes[0, 1].set_ylabel('Density', fontsize=12)
    axes[0, 1].set_title('PC2 Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # PC3分布
    if n_components >= 3:
        axes[1, 0].hist(train_pca[:, 2], bins=30, alpha=0.5, label='Train', color='blue', density=True)
        axes[1, 0].hist(val_pca[:, 2], bins=30, alpha=0.5, label='Val', color='red', density=True)
        axes[1, 0].set_xlabel('PC3', fontsize=12)
        axes[1, 0].set_ylabel('Density', fontsize=12)
        axes[1, 0].set_title('PC3 Distribution', fontsize=13, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 标签分布
    train_label_counts = pd.Series(train_label_cat).value_counts()
    val_label_counts = pd.Series(val_label_cat).value_counts()
    
    x = np.arange(len(label_names))
    width = 0.35
    
    axes[1, 1].bar(x - width/2, [train_label_counts.get(l, 0) for l in label_names], 
                   width, label='Train', color='blue', alpha=0.7)
    axes[1, 1].bar(x + width/2, [val_label_counts.get(l, 0) for l in label_names], 
                   width, label='Val', color='red', alpha=0.7)
    axes[1, 1].set_xlabel('Label Category', fontsize=12)
    axes[1, 1].set_ylabel('Count', fontsize=12)
    axes[1, 1].set_title('Label Distribution', fontsize=13, fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(label_names)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = output_path / 'comparison_distributions.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")
    
    # 3. 统计信息对比
    print("\n" + "=" * 60)
    print("统计信息对比")
    print("=" * 60)
    
    stats_data = []
    for i in range(min(3, n_components)):
        stats_data.append({
            'Component': f'PC{i+1}',
            'Train_Mean': f'{train_pca[:, i].mean():.4f}',
            'Train_Std': f'{train_pca[:, i].std():.4f}',
            'Val_Mean': f'{val_pca[:, i].mean():.4f}',
            'Val_Std': f'{val_pca[:, i].std():.4f}',
        })
    
    stats_df = pd.DataFrame(stats_data)
    print("\n主成分统计:")
    print(stats_df.to_string(index=False))
    
    # 保存统计信息
    stats_df.to_csv(output_path / 'comparison_statistics.csv', index=False)
    print(f"\n统计信息已保存至: {output_path / 'comparison_statistics.csv'}")
    
    # 4. 绘制3D对比图
    if n_components >= 3:
        print("\n正在绘制3D PCA对比图...")
        fig = plt.figure(figsize=(20, 6))
        
        # 训练集3D
        ax1 = fig.add_subplot(131, projection='3d')
        for label_type in label_names:
            mask = train_label_cat == label_type
            ax1.scatter(
                train_pca[mask, 0], train_pca[mask, 1], train_pca[mask, 2],
                marker=markers[label_type],
                alpha=0.6,
                s=80,
                label=f'Train-{label_type}',
                edgecolors='black',
                linewidths=0.5
            )
        ax1.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=10)
        ax1.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=10)
        ax1.set_zlabel(f'PC3 ({var_ratio[2]*100:.1f}%)', fontsize=10)
        ax1.set_title('Training Set', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=8)
        
        # 验证集3D
        ax2 = fig.add_subplot(132, projection='3d')
        for label_type in label_names:
            mask = val_label_cat == label_type
            ax2.scatter(
                val_pca[mask, 0], val_pca[mask, 1], val_pca[mask, 2],
                marker=markers[label_type],
                alpha=0.6,
                s=80,
                label=f'Val-{label_type}',
                edgecolors='black',
                linewidths=0.5
            )
        ax2.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=10)
        ax2.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=10)
        ax2.set_zlabel(f'PC3 ({var_ratio[2]*100:.1f}%)', fontsize=10)
        ax2.set_title('Validation Set', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=8)
        
        # 叠加3D
        ax3 = fig.add_subplot(133, projection='3d')
        for label_type in label_names:
            mask_train = train_label_cat == label_type
            mask_val = val_label_cat == label_type
            ax3.scatter(
                train_pca[mask_train, 0], train_pca[mask_train, 1], train_pca[mask_train, 2],
                marker=markers[label_type],
                alpha=0.4,
                s=80,
                label=f'Train-{label_type}',
                edgecolors='blue',
                linewidths=1,
                c='lightblue'
            )
            ax3.scatter(
                val_pca[mask_val, 0], val_pca[mask_val, 1], val_pca[mask_val, 2],
                marker=markers[label_type],
                alpha=0.4,
                s=80,
                label=f'Val-{label_type}',
                edgecolors='red',
                linewidths=1,
                c='lightcoral'
            )
        ax3.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=10)
        ax3.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=10)
        ax3.set_zlabel(f'PC3 ({var_ratio[2]*100:.1f}%)', fontsize=10)
        ax3.set_title('Train vs Val Overlay', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=7)
        
        plt.tight_layout()
        save_path = output_path / 'comparison_3d_pca.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"已保存: {save_path}")
    
    print("\n" + "=" * 60)
    print(f"对比分析完成!所有结果已保存至 {output_path}")
    print("=" * 60)
    
    return visualizer, train_pca, val_pca


if __name__ == '__main__':
    # 示例用法
    import sys
    
    # 训练集可视化
    train_path = 'data/train.csv'
    print("=" * 50)
    print("训练集PCA可视化")
    print("=" * 50)
    visualizer_train = visualize_pca(
        data_path=train_path,
        label_col=-5,  # 倒数第5列
        batch_col=None,  # 自动检测批次列
        n_components=3,
        output_dir='visualisation/train'
    )
    
    # 验证集可视化
    val_path = 'data/val.csv'
    print("\n" + "=" * 50)
    print("验证集PCA可视化")
    print("=" * 50)
    visualizer_val = visualize_pca(
        data_path=val_path,
        label_col=-5,
        batch_col=None,
        n_components=3,
        output_dir='visualisation/val'
    )

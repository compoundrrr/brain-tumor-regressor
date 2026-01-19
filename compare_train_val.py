"""
训练集和验证集数据分布对比脚本
"""

from visualisation.pca_visualization import compare_train_val_distribution


def main():
    """执行训练集和验证集的对比分析"""
    
    # 对比训练集和验证集的PCA分布
    visualizer, train_pca, val_pca = compare_train_val_distribution(
        train_path='data/train.csv',
        val_path='data/val.csv',
        label_col=-5,
        batch_col=None,  # 自动检测批次列
        n_components=3,
        output_dir='visualisation/comparison'
    )
    
    print("\n" + "=" * 60)
    print("对比分析总结:")
    print("=" * 60)
    print(f"训练集样本数: {train_pca.shape[0]}")
    print(f"验证集样本数: {val_pca.shape[0]}")
    print(f"主成分数量: {train_pca.shape[1]}")
    print("\n生成的可视化文件:")
    print("  1. comparison_2d_pca.png - 2D PCA对比图(训练集/验证集/叠加)")
    print("  2. comparison_distributions.png - 各主成分分布密度对比")
    print("  3. comparison_3d_pca.png - 3D PCA对比图")
    print("  4. comparison_statistics.csv - 统计信息对比表")
    print("\n分析要点:")
    print("  - 蓝色边框/浅蓝色填充: 训练集样本")
    print("  - 红色边框/浅红色填充: 验证集样本")
    print("  - 圆形(o): 低标签值 (Low: -1 to -0.33)")
    print("  - 方形(s): 中标签值 (Medium: -0.33 to 0.33)")
    print("  - 三角形(^): 高标签值 (High: 0.33 to 1)")
    print("=" * 60)


if __name__ == '__main__':
    main()

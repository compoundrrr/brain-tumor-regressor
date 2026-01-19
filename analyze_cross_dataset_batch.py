"""
跨数据集批次效应分析脚本
分析天坛医院与开源基因库数据之间的系统性差异
"""

from visualisation.cross_dataset_batch_analysis import analyze_tiantan_vs_opendb


def main():
    """执行跨数据集批次效应分析"""
    
    print("=" * 70)
    print("跨数据集批次效应分析")
    print("=" * 70)
    print("\n背景:")
    print("  - 训练集: 天坛医院采集的数据")
    print("  - 验证集: 开源基因库数据")
    print("  - 目标: 检测两个数据源之间的系统性差异(批次效应)")
    print("\n分析内容:")
    print("  1. 选择高变异或差异最大的特征")
    print("  2. 对比特征在两个数据集中的分布")
    print("  3. 统计检验(t检验)评估差异显著性")
    print("  4. 量化均值偏移和方差变化")
    print("=" * 70)
    
    # 方法1: 基于高变异特征的分析
    print("\n" + "=" * 70)
    print("【方法1】基于高变异特征的批次效应分析")
    print("=" * 70)
    
    analyzer1, stats1 = analyze_tiantan_vs_opendb(
        train_path='data/train.csv',
        val_path='data/val.csv',
        n_features=12,
        method='variance',  # 选择高变异特征
        output_dir='visualisation/cross_dataset_analysis_variance'
    )
    
    # 方法2: 基于差异最大特征的分析
    print("\n" + "=" * 70)
    print("【方法2】基于差异最大特征的批次效应分析")
    print("=" * 70)
    
    analyzer2, stats2 = analyze_tiantan_vs_opendb(
        train_path='data/train.csv',
        val_path='data/val.csv',
        n_features=12,
        method='differential',  # 选择两个数据集差异最大的特征
        output_dir='visualisation/cross_dataset_analysis_differential'
    )
    
    # 总结
    print("\n" + "=" * 70)
    print("分析总结")
    print("=" * 70)
    
    print("\n生成的文件:")
    
    print("\n方法1: 高变异特征分析 (visualisation/cross_dataset_analysis_variance/)")
    print("  ├── cross_dataset_distributions_both.png  - 直方图+密度图")
    print("  ├── cross_dataset_distributions_kde.png   - 纯密度对比图")
    print("  ├── cross_dataset_heatmap.png             - 批次效应热图")
    print("  ├── cross_dataset_effect_sizes.png        - 效应量分析图")
    print("  └── cross_dataset_statistics.csv          - 详细统计表")
    
    print("\n方法2: 差异最大特征分析 (visualisation/cross_dataset_analysis_differential/)")
    print("  └── (相同结构)")
    
    print("\n" + "=" * 70)
    print("解读指南")
    print("=" * 70)
    
    print("\n1. 分布图解读:")
    print("   🔵 蓝色曲线/柱形: 天坛医院数据")
    print("   🔴 红色曲线/柱形: 开源基因库数据")
    print("   虚线: 各数据集的均值位置")
    print("   标题中显示p值: p < 0.05表示差异显著")
    
    print("\n2. 批次效应评估:")
    print("   *** (p<0.001): 强烈批次效应 - 两个数据集差异极显著")
    print("   **  (p<0.01):  显著批次效应 - 存在明显的系统性差异")
    print("   *   (p<0.05):  一般批次效应 - 有统计显著差异")
    print("   ns  (p≥0.05):  无显著差异")
    
    print("\n3. 系统性偏移:")
    print("   均值偏移(Mean Shift): 分布中心位置的变化")
    print("     - 正值: 开源基因库特征值更高")
    print("     - 负值: 天坛医院特征值更高")
    print("   方差偏移(Std Shift): 分布宽度的变化")
    print("     - 正值: 开源基因库数据更分散")
    print("     - 负值: 天坛医院数据更分散")
    
    print("\n4. 热图解读:")
    print("   🔴 红色: 开源基因库相对更高/更分散")
    print("   🔵 蓝色: 天坛医院相对更高/更分散")
    print("   ⚪ 白色: 无明显差异")
    
    print("\n5. 建议:")
    n_sig_variance = (stats1['P_Value'] < 0.05).sum()
    n_sig_diff = (stats2['P_Value'] < 0.05).sum()
    
    print(f"   高变异特征中有 {n_sig_variance}/12 个特征存在显著批次效应")
    print(f"   差异最大特征中有 {n_sig_diff}/12 个特征存在显著批次效应")
    
    if n_sig_variance > 6 or n_sig_diff > 6:
        print("\n   ⚠️  批次效应较强! 建议:")
        print("      - 使用批次校正方法(如ComBat)")
        print("      - 在模型中加入域适应技术")
        print("      - 使用鲁棒的特征选择方法")
        print("      - 评估模型在跨数据集上的泛化能力")
    else:
        print("\n   ✅ 批次效应在可接受范围内")
        print("      - 可以直接使用当前数据训练")
        print("      - 建议增加模型正则化")
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)


if __name__ == '__main__':
    main()

"""
标签分布与特征相关性分析脚本
分析连续标签的分布特征和特征-标签相关性
"""

from visualisation.label_analysis import analyze_label_and_correlations


def main():
    """执行标签分析和特征相关性分析"""
    
    print("=" * 70)
    print("标签分布与特征相关性分析")
    print("=" * 70)
    print("\n分析目标:")
    print("  1. 连续标签的分布形态(单峰/双峰/均匀)")
    print("  2. 评估标签二值化的合理性")
    print("  3. 识别与标签相关性最强的特征")
    print("  4. 绘制特征-标签散点图(按批次着色)")
    print("=" * 70)
    
    # 分析训练集
    print("\n" + "=" * 70)
    print("【1/2】训练集标签分析")
    print("=" * 70)
    
    analyzer_train, stats_train, corr_train = analyze_label_and_correlations(
        data_path='data/train.csv',
        feature_start_col=17,
        feature_end_col=-5,
        label_col=-5,
        n_top_features=10,
        batch_col=None,  # 训练集无批次列
        output_dir='visualisation/label_analysis_train'
    )
    
    # 分析验证集
    print("\n" + "=" * 70)
    print("【2/2】验证集标签分析")
    print("=" * 70)
    
    analyzer_val, stats_val, corr_val = analyze_label_and_correlations(
        data_path='data/val.csv',
        feature_start_col=17,
        feature_end_col=-5,
        label_col=-5,
        n_top_features=10,
        batch_col=None,  # 验证集无批次列
        output_dir='visualisation/label_analysis_val'
    )
    
    # 对比总结
    print("\n" + "=" * 70)
    print("训练集 vs 验证集对比")
    print("=" * 70)
    
    print("\n标签分布对比:")
    print(f"  训练集: 均值={stats_train['mean']:.3f}, 标准差={stats_train['std']:.3f}, 范围=[{stats_train['min']:.3f}, {stats_train['max']:.3f}]")
    print(f"  验证集: 均值={stats_val['mean']:.3f}, 标准差={stats_val['std']:.3f}, 范围=[{stats_val['min']:.3f}, {stats_val['max']:.3f}]")
    
    print("\n分布形态对比:")
    train_modality = "双峰" if stats_train['is_bimodal'] else "单峰"
    val_modality = "双峰" if stats_val['is_bimodal'] else "单峰"
    print(f"  训练集: {train_modality} (p={stats_train['bimodal_test_pval']:.4f})")
    print(f"  验证集: {val_modality} (p={stats_val['bimodal_test_pval']:.4f})")
    
    print("\n相关性对比:")
    train_sig = (corr_train['P_Value'] < 0.05).sum()
    val_sig = (corr_val['P_Value'] < 0.05).sum()
    print(f"  训练集显著相关特征: {train_sig}/{len(corr_train)} ({train_sig/len(corr_train)*100:.1f}%)")
    print(f"  验证集显著相关特征: {val_sig}/{len(corr_val)} ({val_sig/len(corr_val)*100:.1f}%)")
    
    # 共同高相关特征
    print("\n两个数据集共同的高相关特征:")
    top10_train = set(corr_train.head(20)['Feature'])
    top10_val = set(corr_val.head(20)['Feature'])
    common_features = top10_train & top10_val
    
    if len(common_features) > 0:
        print(f"  共有 {len(common_features)} 个特征在两个数据集的Top20中都出现:")
        for feat in list(common_features)[:10]:
            train_corr = corr_train[corr_train['Feature'] == feat]['Correlation'].values[0]
            val_corr = corr_val[corr_val['Feature'] == feat]['Correlation'].values[0]
            print(f"    {feat[:60]}")
            print(f"      训练集: r={train_corr:.4f}, 验证集: r={val_corr:.4f}")
    else:
        print("  ⚠️ 训练集和验证集的高相关特征不一致!")
    
    # 最终建议
    print("\n" + "=" * 70)
    print("建模建议")
    print("=" * 70)
    
    # 二值化建议
    if stats_train['is_bimodal'] and stats_val['is_bimodal']:
        print("\n✅ 标签二值化建议:")
        print("  - 训练集和验证集都呈现双峰分布")
        print("  - 二值化是合理的选择")
        print("  - 建议使用中位数或均值作为阈值")
    elif not stats_train['is_bimodal'] and not stats_val['is_bimodal']:
        print("\n⚠️  标签二值化建议:")
        print("  - 训练集和验证集都呈现单峰连续分布")
        print("  - 二值化可能丢失信息")
        print("  - 建议:")
        print("    1. 优先考虑回归模型(SVR)")
        print("    2. 如必须分类,使用3分类(低/中/高)")
        print("    3. 二值化需谨慎选择阈值并使用类别权重")
    else:
        print("\n⚠️  标签二值化建议:")
        print("  - 训练集和验证集的分布形态不一致")
        print("  - 需要进一步检查数据质量")
        print("  - 建议使用鲁棒的建模方法")
    
    # 特征选择建议
    print("\n📊 特征选择建议:")
    if len(common_features) > 5:
        print("  ✅ 优先使用两个数据集共同的高相关特征")
        print(f"     共有 {len(common_features)} 个特征一致性好")
    else:
        print("  ⚠️  训练集和验证集的特征-标签关系不一致")
        print("     建议:")
        print("       - 使用稳健的特征选择方法")
        print("       - 增加交叉验证")
        print("       - 考虑使用集成学习")
    
    # 相关性强度建议
    max_corr_train = corr_train['Abs_Correlation'].max()
    max_corr_val = corr_val['Abs_Correlation'].max()
    
    print(f"\n🔗 相关性强度:")
    print(f"  训练集最大相关性: {max_corr_train:.4f}")
    print(f"  验证集最大相关性: {max_corr_val:.4f}")
    
    if max_corr_train > 0.7 or max_corr_val > 0.7:
        print("  ✅ 存在强相关特征,有利于预测")
    elif max_corr_train > 0.5 or max_corr_val > 0.5:
        print("  ⚠️  中等相关性,建议使用多特征组合")
    else:
        print("  ⚠️  相关性较弱,预测可能较困难")
        print("     建议:")
        print("       - 考虑非线性模型(RBF核SVM)")
        print("       - 使用特征工程")
        print("       - 尝试深度学习方法")
    
    # 生成文件总结
    print("\n" + "=" * 70)
    print("生成的文件")
    print("=" * 70)
    
    print("\n训练集 (visualisation/label_analysis_train/):")
    print("  ├── label_distribution.png                     - 标签分布4图")
    print("  ├── top10_feature_label_scatterplots.png       - Top10特征散点图")
    print("  ├── feature_label_correlation_pearson.csv      - Pearson相关系数")
    print("  └── feature_label_correlation_spearman.csv     - Spearman相关系数")
    
    print("\n验证集 (visualisation/label_analysis_val/):")
    print("  └── (相同结构)")
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)


if __name__ == '__main__':
    main()

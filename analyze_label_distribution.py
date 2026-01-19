from visualisation.label_analysis import analyze_label_and_correlations

if __name__=='__main__':
    analyze_label_and_correlations('data/train.csv', out_dir='visualisation/label_analysis_train')
    analyze_label_and_correlations('data/val.csv', out_dir='visualisation/label_analysis_val')
    print('Label analysis outputs saved.')

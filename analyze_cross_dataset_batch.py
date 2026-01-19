from visualisation.cross_dataset_batch_analysis import analyze_tiantan_vs_opendb

if __name__=='__main__':
    df = analyze_tiantan_vs_opendb()
    print('Cross-dataset batch stats saved.')

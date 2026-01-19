from visualisation.pca_visualization import visualize_pca

if __name__=='__main__':
    visualize_pca('data/train.csv', out_dir='visualisation/train')
    visualize_pca('data/val.csv', out_dir='visualisation/val')
    print('PCA visualizations saved.')

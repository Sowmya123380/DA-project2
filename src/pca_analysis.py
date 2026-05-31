from sklearn.decomposition import PCA

def perform_pca(data):

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(data)

    return pca_data
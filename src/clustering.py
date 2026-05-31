from sklearn.cluster import KMeans

def perform_clustering(data):

    inertia = []

    for k in range(1, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(data)

        inertia.append(model.inertia_)

    optimal_clusters = 5

    final_model = KMeans(
        n_clusters=optimal_clusters,
        random_state=42,
        n_init=10
    )

    labels = final_model.fit_predict(data)

    return labels, inertia
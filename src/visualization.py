import matplotlib.pyplot as plt


def plot_elbow(inertia):

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, 11),
        inertia,
        marker="o"
    )

    plt.title("Elbow Method")

    plt.xlabel("Clusters")

    plt.ylabel("Inertia")

    plt.savefig("outputs/elbow_method.png")

    plt.close()


def plot_customer_clusters(df):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        c=df["Cluster"]
    )

    plt.xlabel("Annual Income")

    plt.ylabel("Spending Score")

    plt.title("Customer Segmentation")

    plt.savefig(
        "outputs/customer_clusters.png"
    )

    plt.close()


def plot_pca_clusters(pca_data, labels):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        pca_data[:, 0],
        pca_data[:, 1],
        c=labels
    )

    plt.xlabel("PCA 1")

    plt.ylabel("PCA 2")

    plt.title("PCA Clusters")

    plt.savefig(
        "outputs/pca_clusters.png"
    )

    plt.close()

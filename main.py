from src.data_preprocessing import preprocess_data
from src.rfm_analysis import create_rfm
from src.pca_analysis import perform_pca
from src.clustering import perform_clustering

from src.visualization import (
    plot_elbow,
    plot_customer_clusters,
    plot_pca_clusters
)


def main():

    file_path = "dataset/Mall_Customers.csv"

    print("Loading Dataset...")

    df, scaled_data = preprocess_data(file_path)

    print("Creating RFM Analysis...")

    rfm = create_rfm(df)

    print(rfm.head())

    print("Applying PCA...")

    pca_data = perform_pca(scaled_data)

    print("Performing Clustering...")

    labels, inertia = perform_clustering(
        scaled_data
    )

    df["Cluster"] = labels

    plot_elbow(inertia)

    plot_customer_clusters(df)

    plot_pca_clusters(
        pca_data,
        labels
    )

    cluster_report = df.groupby(
        "Cluster"
    ).mean(numeric_only=True)

    cluster_report.to_csv(
        "outputs/cluster_report.csv"
    )

    print("\nCluster Report")
    print(cluster_report)

    print(
        "\nProject Completed Successfully"
    )


if __name__ == "__main__":
    main()

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================
# Create Output Folder
# ==========================
os.makedirs("outputs", exist_ok=True)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("dataset/Mall_Customers.csv")

print("Dataset Loaded Successfully\n")
print(df.head())

# ==========================
# Convert Gender to Numeric
# ==========================
df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})

# ==========================
# Select Features
# ==========================
X = df[
    [
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

# ==========================
# Scale Data
# ==========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================
# Elbow Method
# ==========================
inertia = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid(True)

plt.savefig("outputs/elbow_method.png")
plt.show()
plt.close()

# ==========================
# K-Means Clustering
# ==========================
optimal_clusters = 5

kmeans = KMeans(
    n_clusters=optimal_clusters,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# ==========================
# PCA
# ==========================
pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)

# ==========================
# PCA Cluster Plot
# ==========================
plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    pca_data[:, 0],
    pca_data[:, 1],
    c=clusters
)

plt.title("Customer Segmentation using PCA")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

plt.savefig("outputs/pca_clusters.png")
plt.show()
plt.close()

# ==========================
# Customer Cluster Plot
# ==========================
plt.figure(figsize=(8, 6))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"]
)

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")

plt.savefig("outputs/customer_clusters.png")
plt.show()
plt.close()

# ==========================
# Cluster Report
# ==========================
cluster_report = df.groupby(
    "Cluster"
).mean(numeric_only=True)

print("\nCluster Report:")
print(cluster_report)

cluster_report.to_csv(
    "outputs/cluster_report.csv"
)

print("\nProject Completed Successfully")
print("\nFiles Generated:")
print("- outputs/elbow_method.png")
print("- outputs/customer_clusters.png")
print("- outputs/pca_clusters.png")
print("- outputs/cluster_report.csv")
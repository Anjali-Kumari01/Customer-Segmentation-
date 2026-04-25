# ==========================================
# CUSTOMER SEGMENTATION USING MULTIPLE ML MODELS
# ==========================================

# 1. IMPORT LIBRARIES
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

# 2. LOAD DATASET
df = pd.read_csv(r"C:\Users\ASUS\OneDrive\Desktop\Mall_Customers.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 3. VISUALIZE ORIGINAL DATA
plt.figure()
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=df)
plt.title("Original Data Distribution")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()

# 4. SELECT FEATURES
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# ==========================================
# 5. K-MEANS CLUSTERING
# ==========================================
print("\nApplying K-Means...")

wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method (K-Means)")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply KMeans (K=5)
kmeans = KMeans(n_clusters=5, random_state=42)
df['KMeans_Cluster'] = kmeans.fit_predict(X)

# Plot KMeans
plt.figure()
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c=df['KMeans_Cluster'])
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=200, marker='X')
plt.title("K-Means Clustering")
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.show()

# ==========================================
# 6. HIERARCHICAL CLUSTERING
# ==========================================
print("\nApplying Hierarchical Clustering...")

hc = AgglomerativeClustering(n_clusters=5)
df['HC_Cluster'] = hc.fit_predict(X)

plt.figure()
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c=df['HC_Cluster'])
plt.title("Hierarchical Clustering")
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.show()

# ==========================================
# 7. DBSCAN CLUSTERING
# ==========================================
print("\nApplying DBSCAN...")

db = DBSCAN(eps=3, min_samples=5)
df['DBSCAN_Cluster'] = db.fit_predict(X)

plt.figure()
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c=df['DBSCAN_Cluster'])
plt.title("DBSCAN Clustering")
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.show()

# ==========================================
# 8. CLUSTER ANALYSIS
# ==========================================
print("\nK-Means Cluster Summary:")
print(df.groupby('KMeans_Cluster').mean())

print("\nHierarchical Cluster Summary:")
print(df.groupby('HC_Cluster').mean())

print("\nDBSCAN Cluster Summary:")
print(df.groupby('DBSCAN_Cluster').mean())

# ==========================================
# 9. SAVE OUTPUT
# ==========================================
df.to_csv("Customer_Segmentation_Final_Output.csv", index=False)

print("\nProject Completed Successfully!")

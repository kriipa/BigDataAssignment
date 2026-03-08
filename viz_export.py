from pyspark.sql import SparkSession
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("DataCoSupplyChainViz") \
    .getOrCreate()

# Load results
df_clf = spark.read.parquet("/home/ubuntu/dataset/results_clf.parquet")
df_reg = spark.read.parquet("/home/ubuntu/dataset/results_reg.parquet")
df_clust = spark.read.parquet("/home/ubuntu/dataset/results_clust.parquet")
df_cleaned = spark.read.parquet("/home/ubuntu/dataset/cleaned_dataco.parquet")

# 1. Exporting CSVs for Tableau
print("Exporting CSVs for Tableau...")
# Sampling or taking a subset if necessary, but 180k is fine for Tableau
df_cleaned.limit(50000).toPandas().to_csv("/home/ubuntu/dataset/tableau_main.csv", index=False)
df_clust.toPandas().to_csv("/home/ubuntu/dataset/tableau_clusters.csv", index=False)

# 2. Generating Python-based visualizations for the report (as a fallback/preview)
print("Generating visualization previews...")
os.makedirs("/home/ubuntu/visuals", exist_ok=True)

# A. Cluster Visualization
pdf_clust = df_clust.toPandas()
plt.figure(figsize=(10, 6))
sns.scatterplot(data=pdf_clust, x="Total_Sales", y="Total_Profit", hue="Cluster", palette="viridis")
plt.title("Customer Segmentation Clusters")
plt.savefig("/home/ubuntu/visuals/customer_clusters.png")
plt.close()

# B. Delivery Status Distribution
pdf_status = df_cleaned.groupBy("Delivery Status").count().toPandas()
plt.figure(figsize=(10, 6))
sns.barplot(data=pdf_status, x="Delivery Status", y="count")
plt.title("Delivery Status Distribution")
plt.savefig("/home/ubuntu/visuals/delivery_status.png")
plt.close()

# C. Actual vs Predicted Shipping Days (Regression)
pdf_reg = df_reg.limit(1000).toPandas()
plt.figure(figsize=(10, 6))
plt.scatter(pdf_reg["Days for shipping (real)"], pdf_reg["prediction"], alpha=0.5)
plt.plot([0, 6], [0, 6], color='red', linestyle='--')
plt.xlabel("Actual Days")
plt.ylabel("Predicted Days")
plt.title("Regression: Actual vs Predicted Shipping Days")
plt.savefig("/home/ubuntu/visuals/regression_results.png")
plt.close()

print("Visualizations saved in /home/ubuntu/visuals/")
spark.stop()

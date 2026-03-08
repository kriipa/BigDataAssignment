from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import LinearRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml import Pipeline
import os

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("DataCoSupplyChainML") \
    .getOrCreate()

# Load the cleaned dataset
df = spark.read.parquet("/home/ubuntu/dataset/cleaned_dataco.parquet")

# --- 1. Classification: Predict Late_delivery_risk ---
print("\n--- 1. Classification: Predicting Late_delivery_risk ---")
# Feature selection for classification
cat_cols = ["Type", "Customer Segment", "Market", "Order Region", "Shipping Mode"]
num_cols = ["Sales", "Benefit per order", "Order Item Discount", "Order Item Quantity"]

indexers = [StringIndexer(inputCol=c, outputCol=c+"_indexed", handleInvalid="keep") for c in cat_cols]
assembler_clf = VectorAssembler(inputCols=[c+"_indexed" for c in cat_cols] + num_cols, outputCol="features")

rf = RandomForestClassifier(labelCol="Late_delivery_risk", featuresCol="features", numTrees=50)
pipeline_clf = Pipeline(stages=indexers + [assembler_clf, rf])

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
model_clf = pipeline_clf.fit(train_df)
predictions_clf = model_clf.transform(test_df)

evaluator_clf = MulticlassClassificationEvaluator(labelCol="Late_delivery_risk", metricName="accuracy")
accuracy = evaluator_clf.evaluate(predictions_clf)
print(f"Classification Accuracy: {accuracy:.4f}")

# --- 2. Regression: Forecast Actual Shipping Days ---
print("\n--- 2. Regression: Forecasting Days for shipping (real) ---")
# Using scheduled days and other factors to predict real shipping days
num_cols_reg = ["Days for shipment (scheduled)", "Sales", "Order Item Discount"]
assembler_reg = VectorAssembler(inputCols=num_cols_reg, outputCol="features_reg")
lr = LinearRegression(labelCol="Days for shipping (real)", featuresCol="features_reg")

pipeline_reg = Pipeline(stages=[assembler_reg, lr])
model_reg = pipeline_reg.fit(train_df)
predictions_reg = model_reg.transform(test_df)

evaluator_reg = RegressionEvaluator(labelCol="Days for shipping (real)", metricName="rmse")
rmse = evaluator_reg.evaluate(predictions_reg)
print(f"Regression RMSE: {rmse:.4f}")

# --- 3. Clustering: Segmenting Customers by Sales and Profit ---
print("\n--- 3. Clustering: Customer Segmentation ---")
# Aggregating by customer to find segments
customer_df = df.groupBy("Customer Id").agg({"Sales": "sum", "Benefit per order": "sum"}) \
    .withColumnRenamed("sum(Sales)", "Total_Sales") \
    .withColumnRenamed("sum(Benefit per order)", "Total_Profit")

assembler_clust = VectorAssembler(inputCols=["Total_Sales", "Total_Profit"], outputCol="features_unscaled")
scaler = StandardScaler(inputCol="features_unscaled", outputCol="features_clust")
kmeans = KMeans(k=3, featuresCol="features_clust", predictionCol="Cluster")

pipeline_clust = Pipeline(stages=[assembler_clust, scaler, kmeans])
model_clust = pipeline_clust.fit(customer_df)
predictions_clust = model_clust.transform(customer_df)

print("Customer Clusters Sample:")
predictions_clust.select("Customer Id", "Total_Sales", "Total_Profit", "Cluster").show(10)

# Save results for visualization
predictions_clf.select("Order Id", "Late_delivery_risk", "prediction").write.mode("overwrite").parquet("/home/ubuntu/dataset/results_clf.parquet")
predictions_reg.select("Order Id", "Days for shipping (real)", "prediction").write.mode("overwrite").parquet("/home/ubuntu/dataset/results_reg.parquet")
predictions_clust.write.mode("overwrite").parquet("/home/ubuntu/dataset/results_clust.parquet")

print("\nML results saved.")
spark.stop()

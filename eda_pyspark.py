from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, isnull, isnan
from pyspark.sql.types import DoubleType, FloatType, IntegerType, LongType
import os

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("DataCoSupplyChainEDA") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

# Load the dataset
dataset_path = "/home/ubuntu/dataset/DataCoSupplyChainDataset.csv"
df = spark.read.csv(dataset_path, header=True, inferSchema=True, encoding='ISO-8859-1')

# 1. Basic Information
print("Dataset Schema:")
df.printSchema()

print(f"Total rows: {df.count()}")
print(f"Total columns: {len(df.columns)}")

# 2. Check for missing values
print("\nChecking for missing values...")
# Separate numeric and non-numeric columns for NaN check
numeric_types = [DoubleType, FloatType, IntegerType, LongType]
numeric_cols = [c.name for c in df.schema.fields if isinstance(c.dataType, tuple(numeric_types))]
non_numeric_cols = [c.name for c in df.schema.fields if not isinstance(c.dataType, tuple(numeric_types))]

# Check nulls for all columns, and NaNs only for numeric columns
null_exprs = [count(when(isnull(c), c)).alias(c) for c in df.columns]
nan_exprs = [count(when(isnan(c), c)).alias(c + "_nan") for c in numeric_cols]

null_counts = df.select(null_exprs).collect()[0].asDict()
nan_counts = df.select(nan_exprs).collect()[0].asDict() if nan_exprs else {}

print("\nMissing values (Nulls):")
for col_name, count_val in null_counts.items():
    if count_val > 0:
        print(f"{col_name}: {count_val}")

if nan_counts:
    print("\nNaN values (Numeric only):")
    for col_name, count_val in nan_counts.items():
        if count_val > 0:
            print(f"{col_name}: {count_val}")

# 3. Summary Statistics for key numerical columns
print("\nSummary Statistics for key columns:")
df.select("Sales", "Benefit per order", "Days for shipping (real)", "Days for shipment (scheduled)").describe().show()

# 4. Data Cleaning
# Dropping columns with too many nulls or irrelevant for our tasks
cols_to_drop = ["Product Description", "Order Zipcode"]
df_cleaned = df.drop(*cols_to_drop)

# Fill or drop remaining nulls
df_cleaned = df_cleaned.fillna({'Customer Lname': 'Unknown'})

# 5. Exploratory Analysis - Delivery Status Distribution
print("\nDelivery Status Distribution:")
df_cleaned.groupBy("Delivery Status").count().show()

# 6. Save the cleaned data for next steps
output_path = "/home/ubuntu/dataset/cleaned_dataco.parquet"
df_cleaned.write.mode("overwrite").parquet(output_path)
print(f"\nCleaned data saved to {output_path}")

spark.stop()

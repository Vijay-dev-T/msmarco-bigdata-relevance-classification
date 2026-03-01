from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("MSMARCO_Read_Test").getOrCreate()

path = "/Volumes/MyDrive/msmarco_data/parquet/msmarco_v2.1_train"
df = spark.read.parquet(path)

print("Columns:", len(df.columns))
print("Row count:", df.count())
df.printSchema()
df.show(3, truncate=80)

spark.stop()

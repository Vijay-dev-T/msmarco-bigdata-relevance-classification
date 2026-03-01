import os
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("Read_TFIDF_Check").master("local[*]").getOrCreate()

base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_features_tfidf")

df = spark.read.parquet(path)
print("Rows (sampled count estimate using limit):", df.limit(1000).count())
df.show(5, truncate=False)

spark.stop()
print("OK ")

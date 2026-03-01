import os
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("Export_Label_Distribution").getOrCreate()

base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_flat")

df = spark.read.parquet(path)

label_df = df.groupBy("label").count().toPandas()

out_path = os.path.join(base, "results", "label_distribution.csv")
label_df.to_csv(out_path, index=False)

print("Saved:", out_path)

spark.stop()

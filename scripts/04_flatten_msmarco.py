import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def build_spark():
   
    return (
        SparkSession.builder
        .appName("Flatten_MSMARCO_Safe")
        .master("local[*]")
        .config("spark.driver.memory", "6g")          
        .config("spark.executor.memory", "6g")        
        .config("spark.sql.shuffle.partitions", "50") 
        .config("spark.default.parallelism", "50")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.files.maxPartitionBytes", "134217728")  
        .getOrCreate()
    )

def flatten_and_write(spark, in_file: str, out_dir: str, sample_fraction: float = 1.0):
    print(f"Reading: {in_file}")
    df = spark.read.parquet(in_file)

    print("Schema:")
    df.printSchema()

 
    if sample_fraction < 1.0:
        print(f"Sampling input: {sample_fraction*100:.1f}%")
        df = df.sample(withReplacement=False, fraction=sample_fraction, seed=42)

    cols = set(df.columns)
    query_id_col = "query_id" if "query_id" in cols else ("queryid" if "queryid" in cols else None)
    query_col = "query" if "query" in cols else ("query_text" if "query_text" in cols else None)

    if query_id_col is None or query_col is None or "passages" not in cols:
        raise ValueError(f"Unexpected columns. Found: {df.columns}")

    zipped = F.arrays_zip(
        F.col("passages.passage_text").alias("passage_text"),
        F.col("passages.is_selected").alias("is_selected"),
        F.col("passages.url").alias("url"),
    )

    flat = (
        df.select(
            F.col(query_id_col).alias("query_id"),
            F.col(query_col).alias("query"),
            F.explode(zipped).alias("p")
        )
        .select(
            "query_id",
            "query",
            F.col("p.passage_text").alias("passage_text"),
            F.col("p.is_selected").cast("int").alias("label"),
            F.col("p.url").alias("url"),
        )
        .filter(F.col("passage_text").isNotNull())
    )

   
    print(f"Writing Spark parquet to: {out_dir}")
    (
        flat
        .repartition(50)  
        .write.mode("overwrite")
        .partitionBy("label")
        .parquet(out_dir)
    )
    print("Write complete ")


    out_df = spark.read.parquet(out_dir)
    print("Preview rows:")
    out_df.select("query_id", "query", "passage_text", "label").show(5, truncate=80)

    print("Label distribution (approx from 1% sample):")
    out_df.sample(False, 0.01, 42).groupBy("label").count().orderBy("label").show()

def main():
    base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
    in_file = os.path.join(base, "parquet", "msmarco_v2.1_train.parquet")
    out_dir = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_flat")

    os.makedirs(os.path.join(base, "spark_parquet"), exist_ok=True)

    sample_fraction = float(os.environ.get("MSMARCO_SAMPLE_FRACTION", "0.05"))

    spark = build_spark()
    try:
        flatten_and_write(spark, in_file, out_dir, sample_fraction=sample_fraction)
    finally:
        try:
            spark.stop()
        except Exception:
            pass

if __name__ == "__main__":
    main()
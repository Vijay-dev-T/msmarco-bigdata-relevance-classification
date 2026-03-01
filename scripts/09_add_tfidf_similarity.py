import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF, VectorAssembler
from pyspark.ml.linalg import DenseVector, SparseVector
from pyspark.sql.types import DoubleType

def build_spark():
    return (
        SparkSession.builder
        .appName("MSMARCO_TFIDF_Similarity")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "50")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

def cosine_sim(v1, v2):
    if v1 is None or v2 is None:
        return 0.0


    if isinstance(v1, SparseVector):
        v1 = v1.toArray()
    elif isinstance(v1, DenseVector):
        v1 = v1.values

    if isinstance(v2, SparseVector):
        v2 = v2.toArray()
    elif isinstance(v2, DenseVector):
        v2 = v2.values


    dot = float((v1 * v2).sum())
    n1 = float((v1 * v1).sum()) ** 0.5
    n2 = float((v2 * v2).sum()) ** 0.5
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)

cosine_sim_udf = F.udf(cosine_sim, DoubleType())

def main():
    base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
    in_path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_flat")
    out_path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_features_tfidf")

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print("Reading flattened data:", in_path)
    df = spark.read.parquet(in_path).select("query_id", "query", "passage_text", "label")

   
    df = df.withColumn("query", F.trim(F.col("query"))) \
           .withColumn("passage_text", F.trim(F.col("passage_text")))

    df = df.withColumn("query_char_len", F.length("query").cast("double")) \
           .withColumn("passage_char_len", F.length("passage_text").cast("double"))

    q_tok = RegexTokenizer(inputCol="query", outputCol="q_tokens", pattern="\\W+")
    p_tok = RegexTokenizer(inputCol="passage_text", outputCol="p_tokens", pattern="\\W+")

    sw = StopWordsRemover(inputCol="q_tokens", outputCol="q_clean")
    sw2 = StopWordsRemover(inputCol="p_tokens", outputCol="p_clean")

    
    q_tf = HashingTF(inputCol="q_clean", outputCol="q_tf", numFeatures=1 << 16)
    p_tf = HashingTF(inputCol="p_clean", outputCol="p_tf", numFeatures=1 << 16)

    q_idf = IDF(inputCol="q_tf", outputCol="q_tfidf")
    p_idf = IDF(inputCol="p_tf", outputCol="p_tfidf")

    pipeline = Pipeline(stages=[q_tok, p_tok, sw, sw2, q_tf, p_tf, q_idf, p_idf])
    model = pipeline.fit(df)

    vec_df = model.transform(df)


    vec_df = vec_df.withColumn("tfidf_cosine", cosine_sim_udf(F.col("q_tfidf"), F.col("p_tfidf")))

    feature_cols = ["query_char_len", "passage_char_len", "tfidf_cosine"]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    final_df = assembler.transform(vec_df).select("query_id", "label", "features")

    print("Preview TF-IDF features dataset:")
    final_df.show(5, truncate=False)

    print("Writing dataset to:", out_path)
    final_df.write.mode("overwrite").parquet(out_path)

    print("Done ")
    spark.stop()

if __name__ == "__main__":
    main()

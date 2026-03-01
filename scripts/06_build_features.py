import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler

def build_spark():
    return (
        SparkSession.builder
        .appName("MSMARCO_Features_NoUDF")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "50")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

def main():
    base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
    in_path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_flat")
    out_path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_features")

    spark = build_spark()
    print("Reading flattened data:", in_path)
    df = spark.read.parquet(in_path).select("query_id", "query", "passage_text", "label")

    df = df.withColumn("query", F.trim(F.col("query"))) \
           .withColumn("passage_text", F.trim(F.col("passage_text")))

    df = df.withColumn(
        "q_tokens",
        F.split(F.lower(F.regexp_replace("query", r"[^A-Za-z0-9 ]", " ")), r"\s+")
    ).withColumn(
        "p_tokens",
        F.split(F.lower(F.regexp_replace("passage_text", r"[^A-Za-z0-9 ]", " ")), r"\s+")
    )

    df = df.withColumn("q_tokens", F.expr("filter(q_tokens, x -> x != '')")) \
           .withColumn("p_tokens", F.expr("filter(p_tokens, x -> x != '')"))

    df = df.withColumn("query_char_len", F.length("query").cast("double")) \
           .withColumn("passage_char_len", F.length("passage_text").cast("double")) \
           .withColumn("query_word_count", F.size("q_tokens").cast("double")) \
           .withColumn("passage_word_count", F.size("p_tokens").cast("double"))

    df = df.withColumn(
        "char_len_ratio",
        F.when(F.col("query_char_len") > 0, F.col("passage_char_len") / F.col("query_char_len")).otherwise(0.0)
    ).withColumn(
        "word_len_ratio",
        F.when(F.col("query_word_count") > 0, F.col("passage_word_count") / F.col("query_word_count")).otherwise(0.0)
    )

    df = df.withColumn("q_set", F.array_distinct("q_tokens")) \
           .withColumn("p_set", F.array_distinct("p_tokens")) \
           .withColumn("overlap", F.array_intersect("q_set", "p_set")) \
           .withColumn("union", F.array_union("q_set", "p_set"))

    df = df.withColumn("overlap_count", F.size("overlap").cast("double")) \
           .withColumn(
                "jaccard_similarity",
                F.when(F.size("union") > 0, (F.size("overlap") / F.size("union")).cast("double")).otherwise(0.0)
            )


    stopwords = [
        "a","an","and","are","as","at","be","but","by","for","if","in","into","is","it","no","not",
        "of","on","or","such","that","the","their","then","there","these","they","this","to","was","will","with","you","your"
    ]
    sw = ",".join([f"'{w}'" for w in stopwords])

    df = df.withColumn(
        "q_sw_count",
        F.expr(f"size(filter(q_tokens, x -> array_contains(array({sw}), x)))").cast("double")
    ).withColumn(
        "p_sw_count",
        F.expr(f"size(filter(p_tokens, x -> array_contains(array({sw}), x)))").cast("double")
    )

    df = df.withColumn(
        "query_stopword_ratio",
        F.when(F.col("query_word_count") > 0, F.col("q_sw_count") / F.col("query_word_count")).otherwise(0.0)
    ).withColumn(
        "passage_stopword_ratio",
        F.when(F.col("passage_word_count") > 0, F.col("p_sw_count") / F.col("passage_word_count")).otherwise(0.0)
    )

    df = df.withColumn(
        "query_digit_ratio",
        F.when(
            F.length("query") > 0,
            (F.length("query") - F.length(F.regexp_replace("query", r"[0-9]", ""))).cast("double") / F.length("query")
        ).otherwise(0.0)
    ).withColumn(
        "passage_digit_ratio",
        F.when(
            F.length("passage_text") > 0,
            (F.length("passage_text") - F.length(F.regexp_replace("passage_text", r"[0-9]", ""))).cast("double") / F.length("passage_text")
        ).otherwise(0.0)
    )

    feature_cols = [
        "query_char_len",
        "passage_char_len",
        "query_word_count",
        "passage_word_count",
        "char_len_ratio",
        "word_len_ratio",
        "overlap_count",
        "jaccard_similarity",
        "query_stopword_ratio",
        "passage_stopword_ratio",
        "query_digit_ratio",
        "passage_digit_ratio",
    ]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    final_df = assembler.transform(df).select("query_id", "label", "features")

    print("Preview final ML dataset:")
    final_df.show(5, truncate=False)

    print("Writing features dataset to:", out_path)
    final_df.write.mode("overwrite").parquet(out_path)

    print("Done")
    spark.stop()

if __name__ == "__main__":
    main()

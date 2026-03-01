import os
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel

from pyspark.ml.classification import LogisticRegression, LinearSVC, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

def build_spark():
   
    return (
        SparkSession.builder
        .appName("MSMARCO_Train_Models_Safe")
        .master("local[*]")
        .config("spark.driver.memory", "8g")       
        .config("spark.executor.memory", "8g")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.default.parallelism", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.memory.fraction", "0.6")
        .getOrCreate()
    )

def compute_metrics(pred_df, label_col="label", pred_col="prediction", raw_col="rawPrediction"):
   
    acc_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="accuracy")
    f1_eval  = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="f1")
    prec_eval= MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="weightedRecall")


    roc_eval = BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol=raw_col, metricName="areaUnderROC")
    pr_eval  = BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol=raw_col, metricName="areaUnderPR")

   
    cm = (
        pred_df.groupBy(label_col, pred_col).count()
        .orderBy(label_col, pred_col)
        .toPandas()
        .to_dict(orient="records")
    )

    return {
        "accuracy": float(acc_eval.evaluate(pred_df)),
        "precision_weighted": float(prec_eval.evaluate(pred_df)),
        "recall_weighted": float(rec_eval.evaluate(pred_df)),
        "f1": float(f1_eval.evaluate(pred_df)),
        "roc_auc": float(roc_eval.evaluate(pred_df)),
        "pr_auc": float(pr_eval.evaluate(pred_df)),
        "confusion_counts": cm
    }

def downsample_majority(train_df, label_col="label", majority_label=0, majority_fraction=0.15):
 
    maj = train_df.filter(F.col(label_col) == majority_label).sample(False, majority_fraction, seed=42)
    mino = train_df.filter(F.col(label_col) != majority_label)
    out = maj.unionByName(mino)
    return out

def main():
    base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))
    in_path = os.path.join(base, "spark_parquet", "msmarco_v2.1_train_features")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base, "results", f"run_{run_id}")
    os.makedirs(out_dir, exist_ok=True)

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print("Reading features:", in_path)
    df = spark.read.parquet(in_path).select("query_id", "label", "features")

    
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)


    train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
    test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)


    majority_fraction = float(os.environ.get("MAJ_FRAC", "0.15")) 
    train_small = downsample_majority(train_df, majority_fraction=majority_fraction)
    train_small = train_small.persist(StorageLevel.MEMORY_AND_DISK)

    print("Train count:", train_df.count())
    print("Train after downsample:", train_small.count())
    print("Test count:", test_df.count())

   
    print("Train label distribution (downsampled):")
    train_small.groupBy("label").count().orderBy("label").show()

    print("Test label distribution:")
    test_df.groupBy("label").count().orderBy("label").show()

    models = [
        ("LogisticRegression",
         LogisticRegression(featuresCol="features", labelCol="label", maxIter=30, regParam=0.01)),
        ("LinearSVC",
         LinearSVC(featuresCol="features", labelCol="label", maxIter=30, regParam=0.1)),
    
        ("RandomForest",
         RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=6, maxBins=32)),
        ("GBTClassifier",
         GBTClassifier(featuresCol="features", labelCol="label", maxIter=30, maxDepth=4))
    ]

    results_rows = []
    cm_rows = []

    for name, model in models:
        print("\n==============================")
        print("Training:", name)
        print("==============================")

        fitted = model.fit(train_small)

        preds = fitted.transform(test_df)

        metrics = compute_metrics(preds)
        row = {
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "majority_fraction": majority_fraction
        }
        results_rows.append(row)

        for entry in metrics["confusion_counts"]:
            entry2 = dict(entry)
            entry2["model"] = name
            entry2["majority_fraction"] = majority_fraction
            cm_rows.append(entry2)

      
        model_path = os.path.join(out_dir, f"model_{name}")
        fitted.write().overwrite().save(model_path)
        print("Saved model:", model_path)
        print("Metrics:", row)
        print("Confusion counts:", metrics["confusion_counts"])

 
    import pandas as pd
    metrics_csv = os.path.join(out_dir, "metrics.csv")
    cm_csv = os.path.join(out_dir, "confusion_counts.csv")
    pd.DataFrame(results_rows).to_csv(metrics_csv, index=False)
    pd.DataFrame(cm_rows).to_csv(cm_csv, index=False)

    print("\n Done")
    print("Saved:", metrics_csv)
    print("Saved:", cm_csv)


    train_small.unpersist()
    train_df.unpersist()
    test_df.unpersist()
    spark.stop()

if __name__ == "__main__":
    main()
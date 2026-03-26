from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array


def train_churn_model(
    spark: SparkSession,
    processed_root: str,
    churn_output_root: str,
) -> None:
    user_features = spark.read.parquet(f"{processed_root}/user_features")

    churn_df = user_features.withColumn(
        "churn_label",
        (col("last_active_days") > 30).cast("int"),
    )

    feature_cols = [
        "watch_frequency",
        "total_watch_time",
        "last_active_days",
        "avg_rating",
    ]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    model_input = assembler.transform(churn_df).select(
        "user_id", "features", col("churn_label").alias("label")
    )

    train_df, test_df = model_input.randomSplit([0.8, 0.2], seed=42)

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=50,
        regParam=0.05,
        elasticNetParam=0.0,
    )

    model = lr.fit(train_df)
    predictions = model.transform(test_df)

    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    auc = evaluator.evaluate(predictions)
    print(f"Churn model AUC: {auc:.4f}")

    scored_all = model.transform(model_input).withColumn(
        "churn_probability",
        vector_to_array(col("probability"))[1],
    )

    result = scored_all.select(
        "user_id",
        "label",
        "prediction",
        "churn_probability",
    )

    result.write.mode("overwrite").parquet(churn_output_root)

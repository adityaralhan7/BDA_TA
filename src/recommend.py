from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS


def train_recommendation_model(
    spark: SparkSession,
    processed_root: str,
    recommendations_output_root: str,
    rank: int = 20,
    max_iter: int = 10,
    reg_param: float = 0.1,
) -> None:
    ratings = spark.read.parquet(f"{processed_root}/ratings").select(
        col("user_id").cast("int"),
        col("movie_id").cast("int"),
        col("rating").cast("float"),
    )

    train_df, test_df = ratings.randomSplit([0.8, 0.2], seed=42)

    als = ALS(
        userCol="user_id",
        itemCol="movie_id",
        ratingCol="rating",
        rank=rank,
        maxIter=max_iter,
        regParam=reg_param,
        implicitPrefs=False,
        coldStartStrategy="drop",
        nonnegative=True,
    )

    model = als.fit(train_df)

    predictions = model.transform(test_df)
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction",
    )
    rmse = evaluator.evaluate(predictions)
    print(f"ALS RMSE: {rmse:.4f}")

    top_5 = model.recommendForAllUsers(5)

    flattened = top_5.select(
        "user_id",
        explode(col("recommendations")).alias("rec"),
    ).select(
        col("user_id"),
        col("rec.movie_id").alias("recommended_movie_id"),
        col("rec.rating").alias("predicted_rating"),
    )

    flattened.write.mode("overwrite").parquet(recommendations_output_root)

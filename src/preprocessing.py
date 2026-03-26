from typing import Tuple

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    avg,
    coalesce,
    col,
    count,
    current_date,
    datediff,
    desc,
    explode,
    from_json,
    max as spark_max,
    regexp_replace,
    row_number,
    split,
    sum as spark_sum,
    to_timestamp,
    trim,
    when,
)
from pyspark.sql.types import ArrayType, StringType
from pyspark.sql.window import Window


def _load_raw_datasets(spark: SparkSession, raw_data_root: str) -> Tuple[DataFrame, DataFrame, DataFrame]:
    users = spark.read.option("header", True).option("inferSchema", True).csv(
        f"{raw_data_root}/users.csv"
    )

    movies_raw = spark.read.option("header", True).option("inferSchema", True).csv(
        f"{raw_data_root}/movies.csv"
    )

    interactions = spark.read.option("header", True).option("inferSchema", True).csv(
        f"{raw_data_root}/interactions.csv"
    )

    movie_schema = ArrayType(StringType())
    movies = movies_raw.withColumn(
        "genre",
        coalesce(
            from_json(col("genre"), movie_schema),
            split(
                regexp_replace(regexp_replace(col("genre"), r"[\\[\\]\"]", ""), r"\\s+", ""),
                ",",
            ),
        ),
    )

    return users, movies, interactions


def _build_favorite_genre(interactions: DataFrame, movies: DataFrame) -> DataFrame:
    user_genre_counts = (
        interactions.join(movies.select("movie_id", "genre"), on="movie_id", how="left")
        .withColumn("genre_item", explode(col("genre")))
        .groupBy("user_id", "genre_item")
        .agg(count("*").alias("genre_watch_count"))
    )

    ranking_window = Window.partitionBy("user_id").orderBy(desc("genre_watch_count"), col("genre_item"))

    favorite_genre = (
        user_genre_counts.withColumn("rn", row_number().over(ranking_window))
        .filter(col("rn") == 1)
        .select("user_id", trim(col("genre_item")).alias("favorite_genre"))
    )

    return favorite_genre


def preprocess_data(spark: SparkSession, raw_data_root: str, processed_root: str) -> None:
    users, movies, interactions = _load_raw_datasets(spark, raw_data_root)

    interactions_clean = (
        interactions.fillna({"watch_time": 0, "rating": 3, "device_type": "mobile"})
        .withColumn("watch_time", when(col("watch_time") < 0, 0).otherwise(col("watch_time")))
        .withColumn("rating", when(col("rating").isNull(), 3).otherwise(col("rating")))
        .withColumn("timestamp", to_timestamp(col("timestamp")))
    )

    interactions_clean = interactions_clean.persist(StorageLevel.MEMORY_AND_DISK)
    interactions_clean.count()

    user_metrics = interactions_clean.groupBy("user_id").agg(
        spark_sum("watch_time").alias("total_watch_time"),
        avg("rating").alias("avg_rating"),
        count("*").alias("number_of_sessions"),
        spark_max("timestamp").alias("last_active_ts"),
    )

    favorite_genre = _build_favorite_genre(interactions_clean, movies)

    user_features = (
        users.join(user_metrics, on="user_id", how="left")
        .join(favorite_genre, on="user_id", how="left")
        .fillna(
            {
                "total_watch_time": 0.0,
                "avg_rating": 0.0,
                "number_of_sessions": 0,
                "favorite_genre": "Unknown",
            }
        )
        .withColumn("last_active_days", datediff(current_date(), col("last_active_ts")))
        .fillna({"last_active_days": 999})
        .withColumn(
            "watch_frequency",
            col("number_of_sessions") / (col("last_active_days") + 1.0),
        )
    )

    ratings_for_als = interactions_clean.select(
        col("user_id").cast("int"),
        col("movie_id").cast("int"),
        col("rating").cast("float"),
    )

    user_features.write.mode("overwrite").parquet(f"{processed_root}/user_features")
    ratings_for_als.write.mode("overwrite").parquet(f"{processed_root}/ratings")

    interactions_clean.unpersist()

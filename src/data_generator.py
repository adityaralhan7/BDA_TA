from typing import List

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    array,
    broadcast,
    col,
    concat,
    element_at,
    floor,
    from_unixtime,
    lit,
    pmod,
    pow,
    rand,
    round,
    split,
    to_json,
    trim,
    unix_timestamp,
    when,
)


GENRES: List[str] = [
    "Action",
    "Drama",
    "Comedy",
    "Sci-Fi",
    "Romance",
    "Thriller",
    "Documentary",
    "Animation",
    "Horror",
    "Fantasy",
]

COUNTRIES: List[str] = [
    "US",
    "IN",
    "UK",
    "CA",
    "DE",
    "FR",
    "BR",
    "AU",
    "JP",
    "KR",
]


def generate_users(spark: SparkSession, num_users: int) -> DataFrame:
    genre_count = len(GENRES)
    country_count = len(COUNTRIES)

    users = (
        spark.range(1, num_users + 1)
        .withColumnRenamed("id", "user_id")
        .withColumn("age", (lit(18) + floor((rand(7) * rand(11)) * 53)).cast("int"))
        .withColumn(
            "country",
            element_at(
                array(*[lit(country) for country in COUNTRIES]),
                (floor(rand(17) * country_count) + 1).cast("int"),
            ),
        )
        .withColumn(
            "preferred_genre",
            element_at(
                array(*[lit(genre) for genre in GENRES]),
                (pmod(col("user_id"), lit(genre_count)) + 1).cast("int"),
            ),
        )
    )

    return users


def generate_movies(spark: SparkSession, num_movies: int) -> DataFrame:
    genre_count = len(GENRES)
    global_hit_cutoff = max(1, int(num_movies * 0.03))

    movies = (
        spark.range(1, num_movies + 1)
        .withColumnRenamed("id", "movie_id")
        .withColumn(
            "primary_genre",
            element_at(
                array(*[lit(genre) for genre in GENRES]),
                (floor(rand(23) * genre_count) + 1).cast("int"),
            ),
        )
        .withColumn(
            "secondary_genre",
            when(
                rand(29) > 0.45,
                element_at(
                    array(*[lit(genre) for genre in GENRES]),
                    (floor(rand(31) * genre_count) + 1).cast("int"),
                ),
            ),
        )
        .withColumn(
            "genre",
            split(
                trim(
                    when(
                        col("secondary_genre").isNotNull(),
                        concat(col("primary_genre"), lit(","), col("secondary_genre")),
                    ).otherwise(col("primary_genre"))
                ),
                ",",
            ),
        )
        .withColumn("release_year", (lit(1980) + floor(rand(37) * 45)).cast("int"))
        .withColumn(
            "is_global_hit",
            when(col("movie_id") <= lit(global_hit_cutoff), lit(1)).otherwise(lit(0)),
        )
    )

    return movies


def generate_interactions(
    spark: SparkSession,
    users: DataFrame,
    movies: DataFrame,
    num_interactions: int,
    inactive_user_ratio: float = 0.2,
) -> DataFrame:
    user_count = users.selectExpr("max(user_id) as m").collect()[0]["m"]
    movie_count = movies.selectExpr("max(movie_id) as m").collect()[0]["m"]
    active_cutoff = int(user_count * (1.0 - inactive_user_ratio))

    interactions_seed = (
        spark.range(1, num_interactions + 1)
        .withColumnRenamed("id", "event_id")
        .withColumn(
            "user_id",
            when(
                rand(43) < 0.9,
                (floor(rand(47) * active_cutoff) + 1).cast("int"),
            ).otherwise(
                (floor(rand(53) * (user_count - active_cutoff)) + active_cutoff + 1).cast(
                    "int"
                )
            ),
        )
        .withColumn(
            "movie_id",
            when(
                rand(59) < 0.35,
                (floor(pow(rand(61), lit(3.0)) * lit(movie_count)) + 1).cast("int"),
            ).otherwise((floor(rand(67) * lit(movie_count)) + 1).cast("int")),
        )
    )

    interactions = (
        interactions_seed
        .join(users.select("user_id", "age", "preferred_genre"), on="user_id")
        .join(
            broadcast(movies.select("movie_id", "primary_genre", "is_global_hit")),
            on="movie_id",
        )
        .withColumn(
            "genre_match",
            when(col("preferred_genre") == col("primary_genre"), lit(1)).otherwise(lit(0)),
        )
        .withColumn(
            "watch_time",
            (
                when(col("age") <= 24, lit(60))
                .when(col("age") <= 40, lit(45))
                .otherwise(lit(30))
                + floor(rand(73) * 40)
                + col("genre_match") * 20
                + col("is_global_hit") * 10
            ).cast("int"),
        )
        .withColumn(
            "rating",
            (
                when(col("genre_match") == 1, lit(3.4)).otherwise(lit(2.4))
                + col("is_global_hit") * 0.8
                + rand(79) * 1.4
            ),
        )
        .withColumn("rating", when(col("rating") < 1.0, lit(1.0)).otherwise(col("rating")))
        .withColumn("rating", when(col("rating") > 5.0, lit(5.0)).otherwise(col("rating")))
        .withColumn("rating", round(col("rating")).cast("int"))
        .withColumn(
            "days_ago",
            when(col("user_id") <= active_cutoff, floor(rand(83) * 20)).otherwise(
                floor(rand(89) * 120) + 31
            ),
        )
        .withColumn(
            "timestamp",
            from_unixtime(
                unix_timestamp() - (col("days_ago").cast("int") * lit(86400))
            ).cast("timestamp"),
        )
        .withColumn(
            "device_type",
            element_at(
                array(lit("mobile"), lit("TV"), lit("laptop")),
                (floor(rand(97) * 3) + 1).cast("int"),
            ),
        )
        .select(
            "user_id",
            "movie_id",
            "watch_time",
            "rating",
            "timestamp",
            "device_type",
        )
        .drop("event_id")
    )

    return interactions


def save_raw_data(
    users: DataFrame,
    movies: DataFrame,
    interactions: DataFrame,
    output_root: str,
    users_partitions: int = 20,
    movies_partitions: int = 10,
    interactions_partitions: int = 200,
) -> None:
    users_out = f"{output_root}/users.csv"
    movies_out = f"{output_root}/movies.csv"
    interactions_out = f"{output_root}/interactions.csv"

    users.select("user_id", "age", "country").repartition(users_partitions).write.mode(
        "overwrite"
    ).option("header", True).csv(users_out)

    movies_out_df = movies.select("movie_id", to_json(col("genre")).alias("genre"), "release_year")
    movies_out_df.repartition(movies_partitions).write.mode("overwrite").option(
        "header", True
    ).csv(movies_out)

    interactions.repartition(interactions_partitions, "device_type").write.mode("overwrite").option(
        "header", True
    ).partitionBy("device_type").csv(interactions_out)


def generate_synthetic_data(
    spark: SparkSession,
    raw_data_root: str,
    num_users: int = 1_000_000,
    num_movies: int = 10_000,
    num_interactions: int = 10_000_000,
) -> None:
    users = generate_users(spark, num_users).persist(StorageLevel.MEMORY_AND_DISK)
    movies = generate_movies(spark, num_movies).persist(StorageLevel.MEMORY_AND_DISK)

    # Materialize caches before interaction generation to avoid repeated lineage execution.
    users.count()
    movies.count()

    interactions = generate_interactions(
        spark=spark,
        users=users,
        movies=movies,
        num_interactions=num_interactions,
    ).persist(StorageLevel.MEMORY_AND_DISK)
    interactions.count()

    save_raw_data(users, movies, interactions, raw_data_root)

    users.unpersist()
    movies.unpersist()
    interactions.unpersist()

import argparse
import os

from pyspark.sql import SparkSession

from churn_model import train_churn_model
from data_generator import generate_synthetic_data
from preprocessing import preprocess_data
from recommend import train_recommendation_model


def build_spark(app_name: str = "netflix-bigdata-churn-analysis") -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.hadoop.io.native.lib.available", "false")
        .getOrCreate()
    )
    return spark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end Netflix big data analytics simulation")

    parser.add_argument(
        "--base-dir",
        default=".",
        help="Project root directory. Defaults to current directory.",
    )
    parser.add_argument(
        "--num-users",
        type=int,
        default=1_000_000,
        help="Number of synthetic users to generate.",
    )
    parser.add_argument(
        "--num-movies",
        type=int,
        default=10_000,
        help="Number of synthetic movies to generate.",
    )
    parser.add_argument(
        "--num-interactions",
        type=int,
        default=10_000_000,
        help="Number of synthetic interactions to generate.",
    )

    return parser.parse_args()


def ensure_directories(base_dir: str) -> dict[str, str]:
    paths = {
        "raw": os.path.join(base_dir, "data", "raw"),
        "processed": os.path.join(base_dir, "data", "processed"),
        "recommendations": os.path.join(base_dir, "results", "recommendations"),
        "churn": os.path.join(base_dir, "results", "churn"),
    }

    for path in paths.values():
        os.makedirs(path, exist_ok=True)

    return paths


def run_pipeline(args: argparse.Namespace) -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    paths = ensure_directories(args.base_dir)

    try:
        print("Step 1/4: Generating synthetic big data...")
        generate_synthetic_data(
            spark=spark,
            raw_data_root=paths["raw"],
            num_users=args.num_users,
            num_movies=args.num_movies,
            num_interactions=args.num_interactions,
        )

        print("Step 2/4: Preprocessing and feature engineering...")
        preprocess_data(
            spark=spark,
            raw_data_root=paths["raw"],
            processed_root=paths["processed"],
        )

        print("Step 3/4: Training recommender system...")
        train_recommendation_model(
            spark=spark,
            processed_root=paths["processed"],
            recommendations_output_root=paths["recommendations"],
        )

        print("Step 4/4: Training churn prediction model...")
        train_churn_model(
            spark=spark,
            processed_root=paths["processed"],
            churn_output_root=paths["churn"],
        )

        print("Pipeline completed successfully.")
    finally:
        spark.stop()


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()

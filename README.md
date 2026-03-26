# Netflix Big Data Churn Analysis

## Objective

Simulate how Netflix predicts user preferences and reduces churn using Big Data Analytics. The project generates large-scale synthetic streaming behavior, builds recommendation models, and predicts churn risk using distributed machine learning with PySpark.

## Technologies

- PySpark
- Spark MLlib
- Apache Hadoop
- HDFS (storage layer)
- YARN (cluster resource manager)
- Hive support (optional Spark integration)
- Machine Learning (ALS, Logistic Regression)

## Dataset

Synthetic dataset generated using PySpark simulating:

- 1,000,000 users
- 10,000 movies
- 10,000,000 interactions

The generated data captures realistic behavior patterns:

- Genre preference by user
- Higher watch time among younger users
- Globally popular movies with higher engagement
- Inactive users for churn simulation

## Architecture

Data Generation -> Processing -> Recommendation -> Churn Prediction

1. Data Generation ([src/data_generator.py](src/data_generator.py))

- Creates user, movie, and interaction data at scale using Spark DataFrames.
- Applies behavioral logic for preferences, popularity, and inactivity patterns.
- Saves raw CSV data to [data/raw](data/raw).

2. Preprocessing ([src/preprocessing.py](src/preprocessing.py))

- Loads raw datasets and handles missing values.
- Builds user-level features:
  - total_watch_time
  - avg_rating
  - number_of_sessions
  - favorite_genre
  - last_active_days
  - watch_frequency
- Saves processed datasets to [data/processed](data/processed).

3. Recommendation Engine ([src/recommend.py](src/recommend.py))

- Trains Spark MLlib ALS collaborative filtering model.
- Uses user_id, movie_id, rating interactions.
- Produces top 5 recommendations per user.
- Saves output to [results/recommendations](results/recommendations).

4. Churn Prediction ([src/churn_model.py](src/churn_model.py))

- Defines churn as users inactive for more than 30 days.
- Trains Spark MLlib Logistic Regression classifier.
- Uses watch_frequency, total_watch_time, last_active_days, avg_rating.
- Outputs churn probability per user.
- Saves output to [results/churn](results/churn).

5. Pipeline Orchestration ([src/main.py](src/main.py))

- Runs the full end-to-end workflow in sequence.

## Project Structure

```text
netflix-bigdata-churn-analysis/
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- src/
|   |-- data_generator.py
|   |-- preprocessing.py
|   |-- recommend.py
|   |-- churn_model.py
|   `-- main.py
|
|-- results/
|   |-- recommendations/
|   `-- churn/
|
|-- requirements.txt
`-- README.md
```

## How To Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the full pipeline with production-sized synthetic data:

```bash
python src/main.py --base-dir . --num-users 1000000 --num-movies 10000 --num-interactions 10000000
```

3. Run locally with reduced scale for quick validation:

```bash
python src/main.py --base-dir . --num-users 10000 --num-movies 1000 --num-interactions 100000
```

## Hadoop Integration

The project can run with Hadoop storage and resource management.

### A) Use HDFS as storage backend

Run with a distributed storage root URI:

```bash
python src/main.py \
  --spark-master local[*] \
  --storage-root hdfs://namenode:8020/netflix-bigdata-churn-analysis \
  --num-users 1000000 --num-movies 10000 --num-interactions 10000000
```

This writes datasets to HDFS paths:

- `hdfs://namenode:8020/netflix-bigdata-churn-analysis/data/raw`
- `hdfs://namenode:8020/netflix-bigdata-churn-analysis/data/processed`
- `hdfs://namenode:8020/netflix-bigdata-churn-analysis/results/recommendations`
- `hdfs://namenode:8020/netflix-bigdata-churn-analysis/results/churn`

### B) Run Spark on YARN

Use `spark-submit` with Hadoop cluster resource management:

```bash
spark-submit \
  --master yarn \
  --deploy-mode cluster \
  src/main.py \
  --spark-master yarn \
  --storage-root hdfs://namenode:8020/netflix-bigdata-churn-analysis \
  --num-users 1000000 --num-movies 10000 --num-interactions 10000000
```

### C) Optional Hive support

Enable Hive metastore integration in SparkSession:

```bash
python src/main.py --enable-hive --base-dir . --num-users 10000 --num-movies 1000 --num-interactions 100000
```

### New CLI options

- `--storage-root`: root URI for distributed/local storage, e.g. `hdfs://...`.
- `--spark-master`: Spark master endpoint (`local[*]`, `yarn`, `spark://...`).
- `--enable-hive`: enable Hive support in Spark.

## Scalability Notes

- Uses Spark DataFrame transformations and Spark MLlib for distributed computation.
- Persists key datasets to avoid recomputation in long lineage plans.
- Writes partitioned raw interaction data by device_type.
- Designed to scale on cluster environments by tuning Spark partitions and executor resources.

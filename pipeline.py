"""PySpark feature pipeline for the Gym Members Exercise dataset."""
import re

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

CATEGORICAL = ["gender", "workout_type"]
PARTITION_COLUMN = "workout_type"

# Proxy only: the source has no retention label. Two is the lowest value recorded.
LOW_ENGAGEMENT_MAX_DAYS = 2

# Source column order. Declaring the schema avoids a second pass over the file
# and stops a malformed value from silently turning a numeric column into text.
SCHEMA = """
    `Age` DOUBLE, `Gender` STRING, `Weight (kg)` DOUBLE, `Height (m)` DOUBLE,
    `Max_BPM` DOUBLE, `Avg_BPM` DOUBLE, `Resting_BPM` DOUBLE,
    `Session_Duration (hours)` DOUBLE, `Calories_Burned` DOUBLE,
    `Workout_Type` STRING, `Fat_Percentage` DOUBLE,
    `Water_Intake (liters)` DOUBLE, `Workout_Frequency (days/week)` DOUBLE,
    `Experience_Level` DOUBLE, `BMI` DOUBLE
"""


def clean_name(name: str) -> str:
    """'Workout_Frequency (days/week)' -> 'workout_frequency_days_week'."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def read_members(spark: SparkSession, path: str) -> DataFrame:
    df = spark.read.csv(path, header=True, schema=SCHEMA)
    return df.toDF(*[clean_name(c) for c in df.columns])


def missing_counts(df: DataFrame) -> dict:
    """Null count per column.

    sum(), not count(): count() counts every non-null input, and isNull() is
    never null, so count(isNull(...)) returns the row count.
    """
    return df.select(
        [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    ).first().asDict()


def numeric_columns(df: DataFrame) -> list:
    return [c for c, dtype in df.dtypes if dtype == "double"]


def build_pipeline(numeric: list) -> Pipeline:
    """Impute, index, one-hot encode, scale, then assemble one feature vector."""
    imputed = [f"{c}_imputed" for c in numeric]
    indexed = [f"{c}_index" for c in CATEGORICAL]
    encoded = [f"{c}_ohe" for c in CATEGORICAL]
    return Pipeline(stages=[
        Imputer(strategy="mean", inputCols=numeric, outputCols=imputed),
        StringIndexer(inputCols=CATEGORICAL, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded),
        VectorAssembler(inputCols=imputed, outputCol="numeric_vector"),
        StandardScaler(inputCol="numeric_vector", outputCol="scaled_numeric",
                       withMean=True, withStd=True),
        VectorAssembler(inputCols=["scaled_numeric", *encoded], outputCol="features"),
    ])


def transform(df: DataFrame) -> DataFrame:
    numeric = numeric_columns(df)
    model = build_pipeline(numeric).fit(df)
    return model.transform(df).select(*df.columns, "features")


def write_delta(df: DataFrame, table: str) -> None:
    (df.write.format("delta").mode("overwrite")
       .option("overwriteSchema", "true")
       .partitionBy(PARTITION_COLUMN)
       .saveAsTable(table))


def frequency_by_experience(df: DataFrame) -> DataFrame:
    return (df.groupBy("experience_level")
              .agg(F.count("*").alias("members"),
                   F.round(F.avg("workout_frequency_days_week"), 2).alias("avg_days_per_week"),
                   F.round(F.avg("session_duration_hours"), 2).alias("avg_session_hours"),
                   F.round(F.avg("calories_burned"), 0).alias("avg_calories"))
              .orderBy("experience_level"))


def with_low_engagement(df: DataFrame) -> DataFrame:
    """Flag members who train least often. This is not a churn label."""
    return df.withColumn(
        "low_engagement",
        F.col("workout_frequency_days_week") <= LOW_ENGAGEMENT_MAX_DAYS)


def low_engagement_rate(df: DataFrame, by: str) -> DataFrame:
    flag = F.col("low_engagement").cast("int")
    return (with_low_engagement(df).groupBy(by)
              .agg(F.count("*").alias("members"),
                   F.sum(flag).alias("low_engagement"),
                   F.round(100 * F.avg(flag), 1).alias("rate_pct"))
              .orderBy(by))


def standardised_differences(df: DataFrame, columns: list) -> dict:
    """Low minus other mean, in standard deviations, largest gap first."""
    flagged = with_low_engagement(df)
    low, other = F.col("low_engagement"), ~F.col("low_engagement")
    row = flagged.select([
        ((F.avg(F.when(low, F.col(c))) - F.avg(F.when(other, F.col(c))))
         / F.stddev(c)).alias(c)
        for c in columns
    ]).first().asDict()
    return dict(sorted(row.items(), key=lambda kv: -abs(kv[1])))


def local_spark() -> SparkSession:
    """Local Delta-enabled session. Databricks already provides `spark`."""
    from delta import configure_spark_with_delta_pip

    builder = (SparkSession.builder.master("local[2]").appName("gym-features")
               .config("spark.sql.shuffle.partitions", "4")
               .config("spark.ui.enabled", "false")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    return configure_spark_with_delta_pip(builder).getOrCreate()

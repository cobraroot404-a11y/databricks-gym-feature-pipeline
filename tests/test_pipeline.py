from pathlib import Path

import pytest

import pipeline as p

DATA = (Path(__file__).parents[1] / "data" / "gym_members_exercise_tracking.csv").as_uri()


@pytest.fixture(scope="session")
def spark():
    session = p.local_spark()
    yield session
    session.stop()


@pytest.fixture(scope="session")
def members(spark):
    return p.read_members(spark, DATA).cache()


def test_clean_name():
    assert p.clean_name("Workout_Frequency (days/week)") == "workout_frequency_days_week"


def test_read_keeps_every_row(members):
    assert members.count() == 973
    assert len(members.columns) == 15


def test_source_has_no_missing_values(members):
    assert set(p.missing_counts(members).values()) == {0}


def test_missing_counts_counts_only_nulls(spark):
    df = spark.createDataFrame([(1.0, "a"), (None, "b"), (None, None)], "x double, y string")
    assert p.missing_counts(df) == {"x": 2, "y": 1}


def test_nulls_are_imputed_with_the_mean(spark):
    df = spark.createDataFrame(
        [(1.0, "Male", "Yoga"), (3.0, "Female", "HIIT"), (None, "Male", "Yoga")],
        "x double, gender string, workout_type string")
    rows = p.transform(df).collect()
    # The mean of a standardised column is 0, so the imputed row sits at 0.
    assert rows[2]["features"][0] == pytest.approx(0.0)


def test_numeric_features_are_standardised(members):
    out = p.transform(members)
    n = len(p.numeric_columns(members))
    vectors = [r["features"].toArray()[:n] for r in out.select("features").collect()]
    for i in range(n):
        values = [v[i] for v in vectors]
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        assert mean == pytest.approx(0, abs=1e-6)
        assert var == pytest.approx(1, abs=1e-6)


def test_delta_write_is_partitioned_and_repeatable(spark, members):
    out = p.transform(members)
    for _ in range(2):
        p.write_delta(out, "test_gym_features")
    assert spark.table("test_gym_features").count() == 973
    detail = spark.sql("DESCRIBE DETAIL test_gym_features").first()
    assert detail["format"] == "delta"
    assert detail["partitionColumns"] == ["workout_type"]


def test_low_engagement_is_confined_to_beginners(members):
    rows = {r["experience_level"]: r for r in p.low_engagement_rate(members, "experience_level").collect()}
    assert {k: r["low_engagement"] for k, r in rows.items()} == {1.0: 197, 2.0: 0, 3.0: 0}
    assert rows[1.0]["rate_pct"] == pytest.approx(52.4)


def test_standardised_differences(spark):
    df = spark.createDataFrame([(2.0, 1.0), (2.0, 1.0), (4.0, 3.0), (4.0, 3.0)],
                               "workout_frequency_days_week double, x double")
    assert p.standardised_differences(df, ["x"])["x"] == pytest.approx(-(3 ** 0.5))

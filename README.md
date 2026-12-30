# Databricks Gym Feature Pipeline

[![CI](https://github.com/cobraroot404-a11y/databricks-gym-feature-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/cobraroot404-a11y/databricks-gym-feature-pipeline/actions/workflows/ci.yml)

A PySpark pipeline that turns a raw CSV of 973 gym members into model-ready features and saves them as a partitioned Delta table.

**[View the live Databricks notebook run](https://cobraroot404-a11y.github.io/databricks-gym-feature-pipeline/)** (read-only, no login needed)

It began as a Databricks notebook for a master's course in advanced data processing. This version moves the logic into a tested module, fixes a bug in the missing-value check, and adds the partitioning and chart.

## Pipeline

```mermaid
flowchart LR
    CSV[Raw CSV] --> S[Explicit schema<br/>clean column names]
    S --> Q[Missing-value check]
    Q --> F[Spark ML pipeline<br/>impute, index, one-hot encode, scale]
    F --> D[(Delta table<br/>partitioned by workout type)]
    D --> A[Spark SQL and chart]
```

Open [gym_feature_pipeline.ipynb](gym_feature_pipeline.ipynb) to see it with its output.

| File | Purpose |
|---|---|
| `pipeline.py` | Reading, quality check, feature pipeline and Delta write |
| `gym_feature_pipeline.ipynb` | Walkthrough with results |
| `tests/` | pytest suite that runs against real Spark and Delta |

## What the data shows

- **Low engagement is a beginner issue.** All 197 members who train only two days a week are beginners. That is 52% of beginners and none of the intermediate or expert members.
- **No strong explanation within beginners.** The largest gap is a slightly higher maximum heart rate among those who train less (0.29 standard deviations). Age, body composition, session length and calories differ by 0.15 or less.
- **Suggested next step:** trial a beginner onboarding programme, and record join, visit and cancellation dates so that retention can be measured directly.

## Results on Databricks

Screenshots from the notebook's run on Databricks Free Edition, 30 December 2026. The [full run](https://cobraroot404-a11y.github.io/databricks-gym-feature-pipeline/) is online as a read-only export.

**Low engagement by experience level.** All 197 low-engagement members are beginners.

<img src="docs/screenshots/low-engagement.png" width="760" alt="Databricks output: 197 of 376 beginners are low engagement, and none of the intermediate or expert members. Among beginners, maximum heart rate shows the largest gap at 0.29 standard deviations.">

**Workout frequency.** Average workouts per week rise with experience.

<img src="docs/screenshots/workout-frequency.png" width="760" alt="Databricks bar chart of average workouts per week: beginner 2.48, intermediate 3.53, expert 4.53.">

<details>
<summary><strong>More screenshots:</strong> Delta table, Spark SQL and missing-value check</summary>

**Partitioned Delta table and Spark SQL query**

<img src="docs/screenshots/delta-and-sql.png" width="760" alt="Databricks output: a Delta table partitioned by workout_type with 4 files, and a Spark SQL query of calories burned per hour by workout type.">

**Corrected missing-value check**

<img src="docs/screenshots/missing-values.png" width="760" alt="Databricks output: zero missing values in all 15 columns.">

</details>

## Design choices

- **Explicit schema:** avoids an extra pass over the file, and a malformed value cannot quietly turn a numeric column into text.
- **One Spark ML `Pipeline`:** imputation, encoding and scaling are fitted together, so the same steps can be reapplied to new data.
- **Repeatable writes:** each run overwrites the table, and a test confirms that running twice does not duplicate rows.

## The bug worth knowing about

The original notebook counted missing values like this:

```python
count(col(c).isNull().cast("int"))   # returns the row count
sum(col(c).isNull().cast("int"))     # returns the number of nulls
```

`count` counts every non-null input, and `isNull()` always returns true or false, so the first version reported 973 "missing" values in every column. The correct answer for this file is zero. A test now covers it.

## Limitations

- The dataset has **no retention or dropout column**. Low workout frequency is used as a stand-in for engagement, which is not the same as members leaving.
- At 973 rows, partitioning demonstrates the technique and does not improve speed.
- The Databricks run is a manual check. Automated tests run on open-source Spark 3.5 and Delta Lake 3.2 in GitHub Actions.

## Run it

### On Databricks

Verified on Databricks Free Edition (serverless, environment version 4) on 30 December 2026, with the same results as the open-source run.

1. Import `pipeline.py` and `gym_feature_pipeline.ipynb` into one workspace folder.
2. Add the CSV in a `data` folder beside them.
3. Open the notebook and choose **Run all**. It overwrites a table named `cleaned_gym_members_exercise_data` in your default schema.

Spark ML needs a recent serverless environment. The notebook requests version 4, because the run failed on the older default.

### Locally

Needs Python 3.11 and Java 17, on Linux or macOS (or WSL on Windows).

```bash
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute --inplace gym_feature_pipeline.ipynb
```

## Data and license

Data: [Gym Members Exercise Dataset](https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset) by Vala Khorasani, Apache License 2.0. See [data/README.md](data/README.md).

Code: Copyright (c) 2026 Gautham. All rights reserved. Published for viewing and evaluation; it is not open source.

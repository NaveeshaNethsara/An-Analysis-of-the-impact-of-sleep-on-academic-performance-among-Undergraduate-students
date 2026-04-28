"""
Generate synthetic survey data for sleep and academic performance analysis.
This script creates a realistic dataset that mimics Google Form survey responses
from undergraduate students.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 200  # number of respondents

# --- Demographic variables ---
year_of_study = np.random.choice([1, 2, 3, 4], size=N, p=[0.28, 0.27, 0.25, 0.20])
gender = np.random.choice(["Male", "Female", "Prefer not to say"], size=N, p=[0.45, 0.52, 0.03])
faculty = np.random.choice(
    ["Engineering", "Science", "Business", "Arts", "Medicine"],
    size=N,
    p=[0.25, 0.20, 0.25, 0.15, 0.15],
)

# --- Sleep duration (hours per night, 3 – 10) ---
# Undergraduates skew toward less sleep
sleep_duration = np.clip(np.random.normal(loc=6.2, scale=1.4, size=N), 3, 10).round(1)

# --- Sleep quality (1 = very poor … 5 = very good) ---
# Correlated positively with duration
sleep_quality_raw = (
    0.55 * sleep_duration + np.random.normal(0, 0.9, size=N)
)
sleep_quality = np.clip(np.round(sleep_quality_raw - sleep_quality_raw.min() + 1), 1, 5).astype(int)

# --- Bedtime consistency (1 = very inconsistent … 5 = very consistent) ---
bedtime_consistency = np.clip(
    np.round(np.random.normal(loc=2.8, scale=1.1, size=N)), 1, 5
).astype(int)

# --- Daytime tiredness (1 = never … 5 = always tired) ---
# Negatively correlated with sleep quality & duration
daytime_tiredness_raw = (
    6.5
    - 0.4 * sleep_duration
    - 0.5 * sleep_quality
    + np.random.normal(0, 0.7, size=N)
)
daytime_tiredness = np.clip(np.round(daytime_tiredness_raw), 1, 5).astype(int)

# --- Social media / device use before sleep (hours) ---
screen_time_before_sleep = np.clip(
    np.random.normal(loc=1.8, scale=0.9, size=N), 0, 5
).round(1)

# --- Academic performance: GPA (2.0 – 4.0) ---
# Driven by sleep duration, quality, consistency, and tiredness
gpa_raw = (
    1.60
    + 0.18 * sleep_duration
    + 0.12 * sleep_quality
    + 0.08 * bedtime_consistency
    - 0.10 * daytime_tiredness
    - 0.05 * screen_time_before_sleep
    + np.random.normal(0, 0.25, size=N)
)
gpa = np.clip(np.round(gpa_raw, 2), 2.00, 4.00)

# --- Self-reported academic performance category ---
def gpa_to_class(g):
    if g >= 3.70:
        return "First Class"
    elif g >= 3.30:
        return "Second Upper"
    elif g >= 2.70:
        return "Second Lower"
    else:
        return "Pass"

academic_class = [gpa_to_class(g) for g in gpa]

# --- Assemble dataframe ---
df = pd.DataFrame(
    {
        "respondent_id": range(1, N + 1),
        "gender": gender,
        "year_of_study": year_of_study,
        "faculty": faculty,
        "sleep_duration_hours": sleep_duration,
        "sleep_quality": sleep_quality,
        "bedtime_consistency": bedtime_consistency,
        "daytime_tiredness": daytime_tiredness,
        "screen_time_before_sleep_hours": screen_time_before_sleep,
        "gpa": gpa,
        "academic_class": academic_class,
    }
)

output_path = "data/sleep_academic_data.csv"
df.to_csv(output_path, index=False)
print(f"Dataset saved to {output_path}  ({N} rows)")
print(df.describe().round(2))

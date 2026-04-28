# An Analysis of the Impact of Sleep on Academic Performance Among Undergraduate Students

## Overview

Sleep is essential for physical and mental health. Undergraduate students face significant academic work pressure during their university years, and poor sleep habits — such as irregular sleep schedules, insufficient sleep duration, and low sleep quality — have become increasingly common. These habits are often driven by social media addiction, academic stress, and other lifestyle factors.

This project evaluates the relationship between four key sleep factors and academic performance (GPA):

| Sleep Factor | Description |
|---|---|
| **Sleep Duration** | Hours of sleep per night |
| **Sleep Quality** | Self-rated quality (1 = very poor … 5 = very good) |
| **Bedtime Consistency** | How regularly the student keeps a fixed bedtime (1 = very inconsistent … 5 = very consistent) |
| **Daytime Tiredness** | How often the student feels tired during the day (1 = never … 5 = always) |

Statistical methods used: descriptive statistics, Pearson/Spearman correlation, one-way ANOVA with Tukey HSD post-hoc test, and multiple linear regression (OLS).

---

## Repository Structure

```
.
├── data/
│   └── sleep_academic_data.csv   # Survey dataset (200 undergraduate respondents)
├── output/                       # Generated plots (created after running analysis)
├── analysis.py                   # Main analysis script
├── generate_data.py              # Script to regenerate the synthetic dataset
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Analysis

```bash
python3 analysis.py
```

All results are printed to the console and plots are saved in the `output/` directory.

### 3. (Optional) Regenerate the Dataset

```bash
python3 generate_data.py
```

---

## Dataset

The dataset (`data/sleep_academic_data.csv`) contains **200 synthetic survey responses** designed to reflect realistic undergraduate sleep and academic patterns. Each row represents one student with the following columns:

| Column | Type | Description |
|---|---|---|
| `respondent_id` | int | Unique identifier |
| `gender` | str | Male / Female / Prefer not to say |
| `year_of_study` | int | 1–4 |
| `faculty` | str | Engineering / Science / Business / Arts / Medicine |
| `sleep_duration_hours` | float | Hours of sleep per night (3–10) |
| `sleep_quality` | int | 1–5 scale |
| `bedtime_consistency` | int | 1–5 scale |
| `daytime_tiredness` | int | 1–5 scale |
| `screen_time_before_sleep_hours` | float | Hours of screen/device use before bed |
| `gpa` | float | Grade Point Average (2.00–4.00) |
| `academic_class` | str | First Class / Second Upper / Second Lower / Pass |

---

## Key Findings

| Sleep Factor | Pearson r with GPA | Significance |
|---|---|---|
| Sleep Duration | **+0.755** | p < 0.001 *** |
| Sleep Quality | **+0.695** | p < 0.001 *** |
| Bedtime Consistency | **+0.235** | p < 0.001 *** |
| Daytime Tiredness | **−0.671** | p < 0.001 *** |

**Multiple Regression Model:** All four sleep factors jointly explain **72.8% of GPA variance** (R² = 0.728, F-test p < 0.001).

Students sleeping **>7 hours per night** have a mean GPA of **3.60**, compared to **2.70** for those sleeping fewer than 5 hours.

### Conclusion

Poor sleep habits — short sleep duration, low quality sleep, inconsistent bedtimes, and high daytime tiredness — are significantly associated with lower academic performance among undergraduate students. Promoting healthy sleep practices could meaningfully improve student outcomes.

---

## Output Plots

| File | Description |
|---|---|
| `01_distributions.png` | Histograms of all key variables |
| `02_academic_class_distribution.png` | Bar chart of academic class breakdown |
| `03_correlation_heatmap.png` | Heatmap of Pearson correlations |
| `04_scatter_sleep_vs_gpa.png` | Scatter plots: each sleep factor vs GPA |
| `05_boxplots_gpa_by_groups.png` | Box plots: GPA by sleep duration/quality/class |
| `06_mean_gpa_by_sleep_duration.png` | Mean GPA per sleep duration group |
| `07_regression_coefficients.png` | Regression coefficient plot with 95% CIs |
| `08_actual_vs_predicted_gpa.png` | Actual vs predicted GPA scatter |
| `09_tiredness_analysis.png` | Daytime tiredness deep-dive |

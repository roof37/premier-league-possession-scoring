# Possession and Scoring in the Premier League: A Multi-Class Logistic Regression Analysis

Raouf Halabi · CMPSC 448: Machine Learning · The Pennsylvania State University

Can a Premier League team's average possession percentage predict how many goals it scores in a season? This project splits season goal totals into three classes (Low, Medium, High) and trains a multinomial logistic regression with possession as its only feature.

**[Read the full report (PDF)](Logistic_Regression_Report.pdf)**

![Scatter plot of average possession against goals scored, colored by scoring class, with Manchester City 2017-18, West Brom 2016-17 and Sheffield United 2020-21 labeled](images/possession-vs-goals.png)

*Plot from `hw1.py`, with three team-seasons labeled.*

## Results

| Measure | Value |
| --- | --- |
| Test accuracy | 60.4% (29 of 48) |
| Largest-class baseline (all 240 rows) | 34.2% |
| Training accuracy | 62.5% |
| Correlation between possession and goals (Pearson r) | 0.77 |

| Class | Precision | Recall | F1 | Test cases |
| --- | --- | --- | --- | --- |
| High | 0.69 | 0.75 | 0.72 | 12 |
| Low | 0.61 | 0.74 | 0.67 | 19 |
| Medium | 0.50 | 0.35 | 0.41 | 17 |

Five-fold cross-validation, reported in the paper, gave similar mean accuracy: 61.3% stratified, 60.0% grouped by club and 62.2% grouped by season.

- High and Low scorers are identified reasonably well. No High team in the test set was predicted Low.
- Medium is hard to predict: with one feature, the middle class only wins a narrow range of possession values.
- The relationship is an association, not proof of cause. Possession likely reflects squad quality and tactical style.

## Files

| Path | Contents |
| --- | --- |
| `hw1.py` | Model, test-set metrics and plot |
| `pl_possession_offense_2014-2026.csv` | Merged data read by `hw1.py` |
| `season_data/` | Season tables, 2010–11 to 2025–26 (`10-11.csv` to `25-26.csv`) |
| `images/` | Plot and printed test-set metrics |

## Data

`pl_possession_offense_2014-2026.csv` has 240 team-seasons (35 clubs, 2014–15 to 2025–26), compiled from [Football Reference](https://fbref.com/en/) squad statistics. The season tables in `season_data/` also cover 2010–11 to 2013–14, but their possession column is blank, so the analysis starts at 2014–15. The script that merged the season tables is not included.

The model uses two columns:

| Column | Meaning |
| --- | --- |
| `Poss` | Average possession percentage (the feature) |
| `Gls` | Goals scored in the season (used to build the label) |

Scoring classes come from `pandas.qcut` with three quantile-based bins:

| Class | Goals | Team-seasons |
| --- | --- | --- |
| Low | 19–42 | 82 |
| Medium | 43–56 | 79 |
| High | 57–103 | 79 |

## Run it

```bash
pip install -r requirements.txt
```

```bash
python hw1.py
```

Run the second command from the repository folder. The script prints the test accuracy and per-class report, then opens an interactive plot where hovering over a point shows the team and season.

`hw1.py` covers the train/test split, model and test-set metrics. It does not include the cross-validation checks.

Printed output:

![Terminal output showing 0.604 accuracy and per-class precision, recall and F1](images/performance.png)

## Limitations

- Possession is the only feature; shot volume and quality, squad strength and style likely explain much of the remaining variation.
- The dataset is small and the test set has only 48 rows, so per-class scores are uncertain.
- The train/test split was not stratified, which leaves High scorers underrepresented in the test set.
- Clubs recur across seasons, so team-seasons are not independent.

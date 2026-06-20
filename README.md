# ⚽ Champions League Match Outcome Predictor

Predicting the outcome of UEFA Champions League / European Cup matches —
**home win / draw / away win** — from historical results using an **Elo rating system**,
**recent-form features**, and machine-learning classifiers (Logistic Regression & Random Forest).

Unlike international tournaments (which are largely played on neutral ground), club
football has a clear home/away structure, so **home advantage is a genuine, usable signal**
here. The project is built to **avoid data leakage**: every feature for a match uses only
information available *before* kickoff, and the train/test split is **time-based**
(train on the past, test on the future).

## Data

~6,400 European Cup / Champions League matches from 1955 to 2016, parsed from the open
[`footballcsv/europe-champions-league`](https://github.com/footballcsv/europe-champions-league)
dataset. `download_data.py` fetches every season, cleans the team names, parses dates and
scores, and writes one tidy `data_results.csv`.

## Method

1. **Download & clean** (`download_data.py`) – strip country tags from team names, parse
   dates, split `"2-1"` scores, flag finals as neutral-venue.
2. **Feature engineering** (`features.py`, single chronological pass, leakage-free):
   - **Elo rating** per club, updated after every match, with home-advantage and a
     goal-difference multiplier.
   - **Recent form** – average points, goals scored and conceded over the last 5 matches.
   - Neutral-venue flag (finals) and a club "experience" feature.
3. **Time-based split** – model on the Champions-League era (1992+), train before 2010,
   test on 2010–2016.
4. **Models** – Logistic Regression (scaled) and Random Forest, vs. two baselines
   (always home win; Elo only).
5. **Evaluation** – accuracy, macro-F1, per-class report, confusion matrix, feature importances.

## Results (test set, ~1,100 matches)

| Model | Accuracy | Macro-F1 |
|-------|:--------:|:--------:|
| Baseline (always home win) | 50.3% | 0.223 |
| Baseline (Elo only) | 54.9% | 0.390 |
| Logistic Regression | 54.2% | 0.380 |
| Random Forest | **55.0%** | **0.426** |

**Key findings**
- The home team wins **~50% of matches** even before any modelling — home advantage is
  noticeably stronger in club football than in (mostly neutral-venue) international games.
- **Elo difference is the dominant feature**, with recent form adding a smaller boost.
- Champions League outcomes are **harder to predict than international matches** (~55% vs
  ~60% accuracy in a sister project). The reason is intuitive: only elite clubs qualify, so
  games are more evenly matched, whereas international football has frequent large mismatches.
- **Draws remain hard to predict** (low recall) — a well-known limitation in football modelling.

## Visualizations

**Outcome distribution** — home teams win about half of all matches; home advantage is
visible before any modelling.

![Outcome distribution](outputs/01_sonuc_dagilimi.png)

**Home win rate vs. pre-match Elo difference** — the win rate rises smoothly with the Elo
gap, confirming the feature carries real signal. Note the home team still wins ~50% even
when the two sides are evenly matched (middle bar) — that gap *is* home advantage.

![Elo difference vs win rate](outputs/02_elo_vs_kazanma.png)

**Confusion matrix (Random Forest)** — home and away wins are predicted reasonably, but the
model almost never predicts a draw, since a draw is never the single most likely outcome.

![Confusion matrix](outputs/03_karisiklik_matrisi.png)

**Feature importances** — Elo difference dominates; recent form adds a smaller boost.

![Feature importances](outputs/04_ozellik_onemleri.png)

## How to run

```bash
pip install -r requirements.txt
python download_data.py     # fetch & build the dataset (~6,400 matches)
python predict.py           # build features, train, evaluate, save plots
```

Plots are written to `outputs/`.

## Files

```
champions-league-predictor/
├── download_data.py   # fetch + parse every CL season into one CSV
├── features.py        # Elo + recent-form feature engineering (leakage-free)
├── predict.py         # full pipeline: split, train, evaluate, plot
├── requirements.txt
└── outputs/           # generated charts
```

## Possible extensions

- Extend the data past 2016 with a newer source for current-season predictions.
- Add a Poisson goals model to recover draw probabilities the classifiers miss.
- Weight Elo updates by competition stage (group vs. knockout) and calibrate probabilities.

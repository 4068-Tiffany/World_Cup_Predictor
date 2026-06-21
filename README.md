# FIFA World Cup 2026 Prediction & Simulation

A data science project that predicts match outcomes and simulates the full 2026 FIFA World Cup (48 teams, 12 groups, Round of 32 onward) using a custom Elo rating system, four classification models, Poisson regression for scorelines, and Monte Carlo tournament simulation.

## Overview

This project answers two questions:
1. **Who wins a given match?** (classification: Win / Draw / Loss)
2. **Who wins the tournament?** (simulation: 1,000 full tournaments, tallying championship probability per team)

Built in a single Jupyter Notebook (`worldcup_predictor.ipynb`) using Python, scikit-learn, XGBoost, and TensorFlow/Keras.

## Data

- **Historical match results**: [International football results from 1872–2026](https://github.com/martj42/international_results) (filtered to 1994 onward, ~30,000 matches), which conveniently already includes live 2026 World Cup results as they're played.
- **Squad market values**: Transfermarkt valuations (via Planet Football, June 2026) for all 48 qualified teams — tested as a feature (see Findings).
- **2026 World Cup groups**: official FIFA draw (confirmed December 2025), sourced and verified via web search.

## Methodology

### 1. Custom Elo Rating System
Built from scratch rather than relying on an external rankings file. Every team starts at 1500; ratings update after each of ~30,000 historical matches using the standard Elo expected-score formula (K=20). Final ratings correctly placed Argentina, Spain, France, and Brazil at the top — consistent with real-world football intuition.

### 2. Feature Engineering
- **Elo difference** between competing teams
- **Rolling form**: average goals scored/conceded over a team's last 5 matches (properly lagged to avoid data leakage)
- **Tournament weight**: World Cup matches weighted higher than friendlies
- **Squad market value** (tested, ultimately not used — see Findings)

### 3. Match Outcome Classification (W/D/L)
Four models trained and compared on a chronological 85/15 train/test split:

| Model | Accuracy |
|---|---|
| Logistic Regression | 59.60% |
| Random Forest | 59.54% |
| XGBoost | 59.45% |
| Neural Network | 59.14% |

### 4. Scoreline Prediction (Poisson Regression)
Two Poisson regressors (home goals, away goals) predict expected goals (λ) for each team in a matchup. Mean Absolute Error: **1.063** (home), **0.852** (away) — in line with professional prediction models.

### 5. Tournament Simulation (Monte Carlo)
- Group stage simulated as round-robin, with the top 2 + 8 best third-placed teams advancing (real 2026 format)
- Knockout bracket built with realistic seeding (strongest vs weakest, no same-group rematches)
- 1,000 full tournaments simulated end-to-end to produce championship probabilities

## Results

**Top championship probabilities (1,000 simulated tournaments):**

| Rank | Team | Probability |
|---|---|---|
| 1 | Argentina | 26.8% |
| 2 | France | 9.9% |
| 3 | Spain | 8.6% |
| 4 | Japan | 7.4% |
| 5 | Portugal | 6.5% |
| 6 | Morocco | 4.9% |
| 7 | England | 4.0% |
| 8 | Netherlands | 3.9% |
| 9 | Colombia | 3.7% |
| 10 | Germany | 3.6% |

## Key Findings

1. **Argentina is favored but far from certain.** A ~27% title probability means Argentina loses roughly 3 out of 4 simulated tournaments — a reminder that knockout football has enormous variance even for the strongest team.
2. **Model complexity didn't help classification accuracy.** Logistic Regression matched or beat Random Forest, XGBoost, and a Neural Network. With only ~30,000 rows and 8 features, simpler models generalize just as well — a useful lesson in knowing when deep learning is and isn't the right tool.
3. **Squad market value added no predictive power.** It's highly correlated with Elo rating (both proxy "team strength"), so adding it as a feature didn't meaningfully change predictions. Tested directly on a Brazil vs. Japan matchup: win probability shifted by less than 3 percentage points.
4. **Recent form is a real, not spurious, signal.** Brazil's lower-than-expected title odds reflect genuinely mixed recent results (a loss to Japan, draws with Tunisia and Morocco) rather than a modeling artifact — confirmed by testing a shorter 3-match form window, which did not change the conclusion.

## Limitations

- The official Round of 32 bracket uses a 495-scenario FIFA lookup table (exact pairings depend on which third-place teams qualify). This project uses a realistic seeded bracket approximation instead, since the full official table wasn't reliably available pre-tournament.
- Squad value and form features use current/recent snapshots rather than full historical tracking, which is a reasonable simplification but not fully rigorous for older matches.
- Poisson regression assumes goals are independent between teams, which is a standard but simplifying assumption in football modeling.

## Tech Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `XGBoost` · `TensorFlow/Keras` · `Jupyter Notebook`

## Author

Tiffany Cheruto Chepkwony — [GitHub](https://github.com/4068-Tiffany) · [LinkedIn](https://linkedin.com/in/tiffany-cheruto-chepkwony-9a408b345)

# IPL 2026 Winner Prediction ML Project

This project turns the supplied ball-by-ball IPL CSV into a complete ML deliverable:

- Exploratory analysis and match-level feature engineering
- Data cleaning, team-name normalization, numerical and categorical preprocessing
- Encoded/scaled scikit-learn model pipeline
- Model metrics with accuracy and R2 score
- `joblib` and `pickle` model artifacts
- Interactive Streamlit dashboard
- PowerBI-ready CSV tables and an Excel dashboard workbook
- Reproducible Jupyter notebook
- Current 2026 points-table adjustment using points, rank, wins/losses, and NRR

## Run

```powershell
& "C:\Users\HET SHAH\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" .\src\ipl_ml_project.py
& "C:\Users\HET SHAH\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m streamlit run .\app\streamlit_app.py
```

The model intentionally avoids future-looking leakage for 2026 prediction. A separate leakage benchmark is included in `outputs/model_metrics.json` to show why 97%+ historical accuracy can be misleading when final match scores are used as features.

## Current 2026 Standings

The final title prediction is no longer a history-only forecast. It blends the historical ML prior with the current 2026 points table from the official IPL page:

https://www.iplt20.com/points-table/men

The current table input is saved in `outputs/current_2026_points_table.csv` and `powerbi/ipl_current_2026_points_table.csv`.

# Battery Energy & Water Quality Regression

Two regression tasks on time-series sensor data: predicting a home battery's stored energy level from grid/solar/consumption signals, and predicting water pH from a multi-sensor water-quality feed. Four regression models are trained and compared per dataset, with the best model wired into a Gradio demo.

📄 Full write-up: [Market_Trend_Prediction_Report.docx](Market_Trend_Prediction_Report.docx)

🖼️ Slides: [project_presentation.pptx](project_presentation.pptx)

## Part 1 — Battery Energy Level Prediction

Predicts Energy Level (kWh) of a home battery system from electricity spot price, consumption, charge/discharge regulation, PV production, solar irradiation, and temperature.

| Model | MSE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 223.65 | 14.96 | 0.62 |
| KNN | 241.57 | 15.54 | 0.59 |
| SVR | 343.73 | 18.54 | 0.42 |
| Linear Regression | 508.30 | 22.55 | 0.14 |

Decision Tree gave the best fit, suggesting the relationship between these features and stored energy is non-linear — consistent with how batteries charge/discharge in response to price and solar signals rather than a smooth linear trend.

## Part 2 — Water Quality (pH) Prediction

Predicts pH from the GECCO 2018 water-quality sensor dataset (temperature, chlorine, redox potential, conductivity, turbidity, and flow-rate signals).

| Model | MSE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 0.0016 | 0.04 | 0.84 |
| KNN | 0.0018 | 0.04 | 0.83 |
| Linear Regression | 0.0053 | 0.07 | 0.48 |

Both tree-based and instance-based models captured the sensor relationships well (R² ≈ 0.83–0.84); pH is tightly coupled to chlorine and turbidity readings in this dataset, and the non-linear models exploit that far better than a plain linear fit.

## Project structure

```
├── battery_energy_regression.ipynb     # Dataset 1: EDA + Linear/SVR/DT/KNN regression + Gradio
├── water_quality_regression.ipynb      # Dataset 2: EDA + Linear/DT/KNN regression + Gradio
├── data/
│   ├── Battery.csv
│   └── gecco2018_water_quality.csv
└── README.md
```

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn missingno gradio
```

Open either notebook and run cells top to bottom — CSV paths are relative to the `data/` folder, so no path edits are needed.

## Notes

- Both notebooks include exploratory data analysis (distributions, correlation heatmaps, missing-value maps, boxplots) before modeling.
- The water-quality dataset is large (~11MB, GECCO 2018 sensor feed); rows with missing values are dropped before modeling.
- The Gradio deployment cells retrain the model in-session before serving predictions — no separate model file is required.

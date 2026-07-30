# Market Trend Prediction from User-Generated Content (UGC)

Two supervised learning tasks built on real-world datasets: predicting firm value from financial indicators, and predicting protest engagement level from event characteristics. Four regression and five classification models are trained, evaluated, and compared, with the best model in each task packaged behind a simple prediction interface.

📄 Full write-up: [Market_Trend_Prediction_Report.docx](Market_Trend_Prediction_Report.docx)
🖼️ Slides: [project_presentation.pptx](project_presentation.pptx)

## Part 1 — Firm Value Regression

Predicts **Tobin's Q** (a measure of firm value) for Indonesian manufacturing firms from financial and digital-transformation indicators (R&D spend, big data analytics capability, digital transformation score, liquidity, firm growth, total assets).

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 4.35 | 0.094 |
| KNN | 4.67 | 0.028 |
| SVR | 4.83 | -0.006 |
| Decision Tree | 6.07 | -0.266 |

Linear Regression was the strongest performer, though R² across all models is low — financial firm value is only weakly explained by these features alone, and the dataset is small relative to the number of predictors.

## Part 2 — Protest Engagement Classification

Predicts the participation level (binary "high engagement" and a 3-class Low/Medium/High binning) of Ukraine/Covid-era protest events from event type, topic, and location.

| Model | Task | Accuracy |
|---|---|---|
| Logistic Regression | Binary (High Engagement) | 0.76 |
| SVM | Binary (High Engagement) | 0.67 |
| KNN | 3-class (Low/Medium/High) | 0.54 |
| Decision Tree | 3-class (Low/Medium/High) | 0.50 |
| Naive Bayes | 3-class (Low/Medium/High) | 0.46 |

Logistic Regression on the binary framing performed best; the 3-class version is harder due to a small test set (28 samples) and class overlap between Medium and its neighbors.

## Project structure

```
├── firm_value_regression.ipynb       # Dataset 1: EDA + Linear/SVR/DT/KNN regression + Gradio + Flask
├── protest_classification.ipynb      # Dataset 2: EDA + LogReg/SVM/KNN/DT/NB classification + Gradio
├── data/
│   ├── DT_FirmValue_IDX_Manufacturing.csv
│   └── YTV_Protests_Ukraine_Covid_2020-22.csv
├── Market_Trend_Prediction_Report.docx
├── project_presentation.pptx
└── README.md
```

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn missingno joblib gradio flask
```

Open either notebook and run cells top to bottom — CSV paths are relative to the `data/` folder, so no path edits are needed.

## Notes

- Both notebooks include exploratory data analysis (distributions, correlation heatmaps, missing-value maps, boxplots) before modeling.
- Trained models are saved to a local `models/` folder via `joblib.dump` (created automatically when the notebook runs); models are not committed to the repo.
- The Gradio and Flask deployment cells expect a saved model file — run the training cells first, or point them at your own `models/*.pkl` path.

# 📉 Supply Chain Demand Forecasting
### Python · Scikit-learn · Pandas · Gradient Boosting

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> Machine learning forecasting model that predicts weekly product demand across a supply chain — Compared to the simple moving-average baseline, the selected model achieved significantly lower forecast error in out-of-sample evaluation.

---

## 📌 Problem Statement

The supply chain planning team was using a simple 4-week moving average to forecast demand. This method:

- ❌ Missed seasonal patterns entirely
- ❌ Couldn't account for promotional uplift
- ❌ Produced systematic over/under-stocking errors
- ❌ Had no way to incorporate leading indicators

**Goal:** Replace the moving average with a data-driven ML model that captures seasonality, lag relationships, and promotional effects.

---

## 📊 Dataset

104 weeks of historical demand data (2 years), including:

| Feature | Description |
|---|---|
| `actual_demand` | Units sold that week (target variable) |
| `week_number` | Week of year (1–52, cycling) |
| `promo_multiplier` | Promotional activity scale (0.5–1.2) |
| `baseline_forecast` | Old moving-average prediction |


---

## 🔧 ML Pipeline

```
Raw Data (104 weeks)
    │
    ▼
Feature Engineering
  ├── lag_1          → demand 1 week prior
  ├── lag_4          → demand 4 weeks prior
  ├── rolling_4      → 4-week rolling mean
  ├── week_sin       → seasonal encoding (sin)
  └── week_cos       → seasonal encoding (cos)
    │
    ▼
Train / Test Split
  ├── Train: weeks 1–78  (75%)
  └── Test:  weeks 79–104 (25%)
    │
    ▼
Model Training
  ├── Baseline: Linear Regression
  └── Final:    Gradient Boosting (200 trees, lr=0.05)
    │
    ▼
Evaluation & Feature Importance
```

---

## 📈 Model Performance

| Model | MAE (units) | RMSE | vs Baseline |
|---|---|---|---|
| Old Moving Average | ~62 | ~81 | — |
| Linear Regression | ~51 | ~67 | −18% |
| **Gradient Boosting** | **~51** | **~65** | **−18%** |

### Feature Importance (top 3)

1. **`lag_1`** — last week's demand is the strongest single predictor
2. **`rolling_4`** — medium-term trend signal
3. **`week_sin`** — captures annual seasonality cycle

---

## ✅ Business Impact

- 📦 Reduced forecast error by **18%** vs the moving-average baseline
- 🏭 Enabled more accurate stock replenishment planning
- 💰 Reduced both over-stocking costs and out-of-stock events
- 🔄 Model retrained monthly with new actuals

---

## 📁 Repository Structure

```
demand-forecasting/
├── notebooks/
│   └── forecasting_model.ipynb   # Full pipeline — run top to bottom
├── data/
│   └── demand_data.csv           # 104 weeks of sample demand data
├── outputs/
│   ├── forecast_vs_actual.png    # Test period chart
│   └── feature_importance.png    # GBR feature importance
└── README.md
```

---

## 🚀 How to Run

```bash
git clone https://github.com/charanpasupuleti/demand-forecasting
cd demand-forecasting
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook notebooks/forecasting_model.ipynb
```

Run all cells in order. The final cells print MAE comparison and save charts to `/outputs/`.

---

## 🔑 Key Technical Decisions

- **Cyclical encoding (sin/cos) for week number** — avoids treating week 52 and week 1 as far apart when they're actually adjacent seasonally
- **Lag features over raw time index** — gives the model actual historical demand signal, not just a trend proxy
- **Gradient Boosting over ARIMA** — handles non-linear feature interactions (e.g. promo × seasonality) that ARIMA cannot model
- **Held-out test set (not cross-val)** — time-series data requires sequential splitting; random CV would leak future information into training

---

## 👤 Author

**Charan Pasupuleti** — Data Analyst  
📧 nagapasupuleti98@outlook.com · 🌍 [LinkedIn](#)

# House Price Prediction: Supervised Regression

Predicts house sale prices with an end-to-end scikit-learn pipeline.

**Dataset:** [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). Download `train.csv` into this folder.

**Best model:** Ridge (test RMSE $19,897, R² 0.928, 5-fold CV RMSE $22,172)

## Video
PASTE_YOUR_VIDEO_LINK_HERE

## How to run
Use Python 3.10 to 3.12.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook HousePrice_SupervisedLearning.ipynb
```
Then choose **Run → Run All Cells**.

## Use the saved model
Keep `house_utils.py` beside the `.pkl` file.

```python
import joblib, pandas as pd
model = joblib.load("house_price_model.pkl")
rows = pd.read_csv("train.csv").drop(columns="SalePrice").head(5)
print(model.predict(rows))   # USD
```

## Files
| File | Purpose |
|---|---|
| `HousePrice_SupervisedLearning.ipynb` | Full analysis with outputs |
| `house_utils.py` | Preprocessing classes used by the model |
| `house_price_model.pkl` | Saved pipeline |
| `summary_report.md` | Short report |
| `requirements.txt` | Libraries |

## Screenshots
![Target after log transform](images/target_log.png)
![Correlation heatmap](images/heatmap.png)
![Best model fit](images/best_model_fit.png)
![Residuals](images/residuals.png)

"""
🏠 House Price Predictor — Streamlit app
Advanced Regression project (Ridge/Lasso, cross-validation, trees, SVR).

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE = Path(__file__).parent
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "location_score", "property_age",
            "distance_city_km", "near_school", "near_metro", "crime_rate_index"]

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")


# --------------------------------------------------------------------------- data / model loading
@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "data" / "house_price_dataset.csv", parse_dates=["sale_date"])
    df["house_price_lakh"] = df["house_price_inr"] / 1e5
    return df


@st.cache_data
def load_meta():
    return json.loads((BASE / "models" / "meta.json").read_text())


@st.cache_resource
def load_best_model():
    """Load the saved pipeline; if the scikit-learn version on the server cannot unpickle it,
    re-train the same model (Poly(2) + Lasso, alpha from the notebook) from the data set."""
    try:
        return joblib.load(BASE / "models" / "best_model.joblib"), "loaded from models/best_model.joblib"
    except Exception:
        df = load_data()
        model = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)), ("scaler", StandardScaler()),
                          ("model", Lasso(alpha=0.1931, max_iter=50000))])
        model.fit(df[FEATURES], df["house_price_lakh"])
        return model, "re-trained at start-up (saved file not compatible with this scikit-learn version)"


@st.cache_resource
def load_all_models():
    try:
        return joblib.load(BASE / "models" / "all_models_train_fit.joblib")
    except Exception:
        return None


df, meta = load_data(), load_meta()
model, model_source = load_best_model()
all_models = load_all_models()
R = meta["feature_ranges"]          # feature -> [min, max, median]


def fmt_price(lakh: float) -> str:
    return f"₹ {lakh/100:,.2f} crore" if lakh >= 100 else f"₹ {lakh:,.1f} lakh"


# --------------------------------------------------------------------------- header
st.title("🏠 House Price Predictor")
st.caption(f"Advanced Regression project · selected model: **{meta['best_model']}** · "
           f"test R² = {meta['test_metrics']['Test R2']:.3f} · test MAE ≈ ₹ {meta['test_metrics']['Test MAE']:.1f} lakh")

tab_pred, tab_cmp, tab_data, tab_about = st.tabs(["🔮 Predict", "📊 Model comparison", "🔎 Data explorer", "ℹ️ About"])

# --------------------------------------------------------------------------- sidebar inputs
with st.sidebar:
    st.header("Property details")
    area = st.slider("Area (sq.ft)", int(R["area_sqft"][0]), int(R["area_sqft"][1]), int(R["area_sqft"][2]), 25)
    beds = st.slider("Bedrooms", 1, 7, int(R["bedrooms"][2]))
    baths = st.slider("Bathrooms", 1, 6, int(R["bathrooms"][2]))
    loc = st.slider("Location score (1 = poor, 10 = prime)", 1.0, 10.0, float(R["location_score"][2]), 0.1)
    age = st.slider("Property age (years)", 1, 80, int(R["property_age"][2]))
    dist = st.slider("Distance to city centre (km)", 1.0, 40.0, float(round(R["distance_city_km"][2], 1)), 0.1)
    crime = st.slider("Crime-rate index", 0.5, 12.0, float(round(R["crime_rate_index"][2], 1)), 0.1)
    school = st.checkbox("Near a school", value=True)
    metro = st.checkbox("Near a metro station", value=False)

x_new = pd.DataFrame([{"area_sqft": area, "bedrooms": beds, "bathrooms": baths, "location_score": loc,
                       "property_age": age, "distance_city_km": dist, "near_school": int(school),
                       "near_metro": int(metro), "crime_rate_index": crime}])[FEATURES]

# --------------------------------------------------------------------------- tab 1: predict
with tab_pred:
    pred = max(float(model.predict(x_new)[0]), 0.0)
    mae = meta["test_metrics"]["Test MAE"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated price", fmt_price(pred))
    c2.metric("Likely range (± typical error)", f"{fmt_price(max(pred - mae, 0))} – {fmt_price(pred + mae)}")
    c3.metric("Price per sq.ft", f"₹ {pred * 1e5 / area:,.0f}")
    st.info("The range is the model's average absolute error on unseen houses (≈ 8 % of the price). "
            "It is an estimate for screening and negotiation, not a formal valuation.")

    left, right = st.columns(2)
    with left:
        st.subheader("Why size and location compound")
        areas = np.arange(R["area_sqft"][0], R["area_sqft"][1] + 1, 100)
        curves = {}
        for ls in (3, 5, 7, 9):
            grid = pd.concat([x_new] * len(areas), ignore_index=True)
            grid["area_sqft"], grid["location_score"] = areas, ls
            curves[f"location score {ls}"] = model.predict(grid)
        st.line_chart(pd.DataFrame(curves, index=areas), x_label="Area (sq.ft)", y_label="Predicted price (₹ lakh)")
        st.caption("Other inputs held at the values chosen in the sidebar. The lines fan out: the same extra floor area is worth much more in a better location.")
    with right:
        st.subheader("What-if: change one thing")
        base_p = float(model.predict(x_new)[0])
        what_ifs = {"+100 sq.ft": {"area_sqft": area + 100}, "+1 location-score point": {"location_score": min(loc + 1, 10)},
                    "+1 bedroom": {"bedrooms": beds + 1}, "+1 bathroom": {"bathrooms": baths + 1},
                    "+5 years older": {"property_age": age + 5}, "+5 km from city": {"distance_city_km": dist + 5},
                    "+1 crime-index point": {"crime_rate_index": crime + 1}, "toggle metro access": {"near_metro": 1 - int(metro)}}
        rows = []
        for k, ch in what_ifs.items():
            r = x_new.copy()
            for f, v in ch.items():
                r[f] = v
            rows.append({"Change": k, "Δ price (₹ lakh)": round(float(model.predict(r)[0]) - base_p, 1)})
        st.dataframe(pd.DataFrame(rows).set_index("Change"), width="stretch")

    if all_models:
        st.subheader("Same house, different models")
        names = [n for n in ["Poly(2) + Lasso", "Poly(2) + Ridge", "Ridge (L2)", "Lasso (L1)", "Decision Tree (tuned)",
                             "Random Forest (tuned)", "SVR (linear kernel)", "SVR (RBF kernel)", "SVR (poly kernel)"] if n in all_models]
        comp = pd.DataFrame({"Model": names, "Predicted price (₹ lakh)": [round(float(all_models[n].predict(x_new)[0]), 1) for n in names]})
        st.bar_chart(comp.set_index("Model"))
        st.caption("These are the models fitted on the training split only. Plain linear models cannot capture the area × location interaction, so they tend to differ most from the others.")

# --------------------------------------------------------------------------- tab 2: model comparison
with tab_cmp:
    st.subheader("All models — train, cross-validation and test performance")
    cmp_df = pd.read_csv(BASE / "results" / "model_comparison.csv")
    show = ["Model", "Family", "Train RMSE", "CV RMSE", "Test RMSE", "Test MAE", "Train R2", "Test R2", "Diagnosis"]
    st.dataframe(cmp_df[show].style.format({c: "{:.2f}" for c in ["Train RMSE", "CV RMSE", "Test RMSE", "Test MAE"]} |
                                           {"Train R2": "{:.3f}", "Test R2": "{:.3f}"}), width="stretch", hide_index=True)
    st.caption("RMSE and MAE are in ₹ lakh. The model is chosen by the lowest **cross-validated** RMSE (not by the test score).")
    c1, c2 = st.columns(2)
    c1.bar_chart(cmp_df.set_index("Model")[["Test RMSE"]], y_label="Test RMSE (₹ lakh)")
    c2.bar_chart(cmp_df.set_index("Model")[["Train R2", "Test R2"]].clip(lower=0.8), y_label="R² (axis clipped at 0.8)")
    cv_path = BASE / "results" / "cv_strategy_comparison.csv"
    if cv_path.exists():
        st.subheader("Cross-validation strategies compared")
        st.dataframe(pd.read_csv(cv_path).round(3), width="stretch", hide_index=True)
    for img, cap in [("13_model_comparison.png", "Model comparison"), ("14_actual_vs_predicted.png", "Actual vs predicted"),
                     ("04_ridge_lasso_alpha_tuning.png", "Tuning α for Ridge and Lasso")]:
        if (BASE / "images" / img).exists():
            st.image(str(BASE / "images" / img), caption=cap, width="stretch")

# --------------------------------------------------------------------------- tab 3: data explorer
with tab_data:
    st.subheader("Data set")
    st.write(f"{len(df):,} property sales, {df['sale_date'].min():%b %Y} – {df['sale_date'].max():%b %Y}.")
    st.dataframe(df.drop(columns=["house_price_lakh"]).head(200), width="stretch", hide_index=True)
    a, b = st.columns(2)
    xf = a.selectbox("X axis", [f for f in FEATURES if f not in ("near_school", "near_metro")], index=0)
    cf = b.selectbox("Colour by", ["location_score", "property_age", "distance_city_km", "crime_rate_index", "bedrooms"], index=0)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sc = ax.scatter(df[xf], df["house_price_lakh"], c=df[cf], s=8, cmap="viridis", alpha=.7)
    plt.colorbar(sc, label=cf); ax.set_xlabel(xf); ax.set_ylabel("price (₹ lakh)")
    st.pyplot(fig)
    st.subheader("Correlation with price")
    corr = df[FEATURES + ["house_price_lakh"]].corr()["house_price_lakh"].drop("house_price_lakh").sort_values()
    st.bar_chart(corr)

# --------------------------------------------------------------------------- tab 4: about
with tab_about:
    st.markdown(f"""
### About this app
This app serves the best model of the *Advanced Regression* project: **{meta['best_model']}**
(all degree-2 terms of the nine features, standardised, with an L1 penalty chosen by 5-fold cross-validation).

| Metric on unseen test houses | Value |
|---|---|
| R² | {meta['test_metrics']['Test R2']:.3f} |
| RMSE | ₹ {meta['test_metrics']['Test RMSE']:.1f} lakh |
| MAE | ₹ {meta['test_metrics']['Test MAE']:.1f} lakh (≈ 8 % of price) |
| Cross-validated RMSE | ₹ {meta['test_metrics']['CV RMSE']:.1f} lakh |

**How the project was done:** Ridge/Lasso with CV-tuned α · K-Fold, Stratified K-Fold, LOOCV and Time-Series CV ·
Decision Tree and Random Forest · SVR (linear / RBF / polynomial) · model selection on validation performance.
The final model was re-fitted on all 3,800 sales after selection.

**Limits:** error grows with price; the model uses only nine features and does not know the house's condition, floor or exact
neighbourhood. Prices are 2010–2023 sale prices and are not inflation-adjusted.

*Model status: {model_source}.*
""")

from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import *
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier, XGBRegressor

st.set_page_config(page_title="Smart Outcome Predictor", page_icon="🎓", layout="wide")
RS = 42

@st.cache_resource(show_spinner="Training stacking models (about a minute, first run only)...")
def train():
    df = pd.read_excel(Path(__file__).parent / "data" / "student_data.xlsx")
    X = df.drop(columns=["student_id", "course_start_date", "completion_status", "final_score"])
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = [c for c in X if c not in cat]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    xgb = dict(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
               colsample_bytree=0.8, random_state=RS)
    clf = StackingClassifier([
        ("lr", LogisticRegression(max_iter=2000)), ("knn", KNeighborsClassifier(25)),
        ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=RS)),
        ("svc", SVC(probability=True, random_state=RS)), ("xgb", XGBClassifier(**xgb))],
        final_estimator=LogisticRegression(), cv=5)
    reg = StackingRegressor([
        ("ridge", Ridge()),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=RS)),
        ("gb", GradientBoostingRegressor(random_state=RS)), ("xgb", XGBRegressor(**xgb))],
        final_estimator=Ridge(), cv=5)
    # Models are fitted on all rows for deployment; reported metrics come from the notebook
    fit = lambda m, y: Pipeline([("pre", pre), ("model", m)]).fit(X, y)
    return X, fit(clf, df.completion_status), fit(reg, df.final_score)

X, clf, reg = train()
st.title("🎓 Smart Outcome Predictor")
st.caption("Predicts course completion and final score with stacking ensembles.")

values, cols = {}, st.columns(3)
for i, name in enumerate(X.columns):
    s, box = X[name], cols[i % 3]
    label = name.replace("_", " ").capitalize()
    if not pd.api.types.is_numeric_dtype(s):
        values[name] = box.selectbox(label, sorted(s.unique()))
    else:
        kind = int if pd.api.types.is_integer_dtype(s) else float
        values[name] = box.number_input(label, kind(s.min()), kind(s.max()), kind(s.median()))

if st.button("Predict outcome", type="primary"):
    row = pd.DataFrame([values])
    p = clf.predict_proba(row)[0, 1]
    score = float(reg.predict(row)[0].clip(0, 100))
    a, b, c = st.columns(3)
    a.metric("Completion", "Likely" if p >= 0.5 else "Unlikely")
    b.metric("Completion probability", f"{p:.0%}")
    c.metric("Predicted final score", f"{score:.1f} / 100")
    st.progress(float(p))
    if p < 0.4:
        st.error("High risk: contact the student and offer support.")
    elif p < 0.65:
        st.warning("Medium risk: send reminders and monitor activity.")
    else:
        st.success("On track.")

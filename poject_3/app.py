import joblib, pandas as pd, streamlit as st
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(page_title='Risk Alert Classifier', page_icon='🚨', layout='wide')

@st.cache_resource
def load():
    return joblib.load('model/risk_model.pkl')

art = load()
model, thr, met = art['model'], art['threshold'], art['metrics']
FEATURES = list(model.feature_names_in_)

st.markdown("""<div style="background:linear-gradient(90deg,#0f2027,#203a43,#2c5364);padding:26px;border-radius:14px;color:white">
<h1 style="margin:0;color:white">🚨 Risk Alert Classifier</h1>
<p style="margin:0">Early-warning system for high-risk banking customers</p></div>""", unsafe_allow_html=True)
st.write('')
for col, (label, key) in zip(st.columns(4), [('Recall', 'Recall'), ('Precision', 'Precision'), ('F1-Score', 'F1'), ('AUC-ROC', 'AUC')]):
    col.metric(label, f'{met[key]:.3f}')
st.caption(f"Model: {art['name']} | Decision threshold: {thr:.2f} | Metrics from the held-out test set")

one, batch, perf = st.tabs(['🔍 Single customer', '📂 Batch CSV', '📊 Model insights'])

with one:
    c1, c2, c3 = st.columns(3)
    with c1:
        v = dict(age=st.slider('Age', 18, 80, 35),
                 gender=st.selectbox('Gender', ['Female', 'Male', 'Other']),
                 region=st.selectbox('Region', ['Central', 'East', 'North', 'South', 'West']),
                 employment_type=st.selectbox('Employment', ['Salaried', 'Self-Employed', 'Student', 'Retired', 'Unemployed']),
                 annual_income_inr=st.number_input('Annual income (INR)', 0, 500000, 40000, 1000),
                 account_tenure_months=st.slider('Account tenure (months)', 0, 180, 48))
    with c2:
        v.update(credit_score=st.slider('Credit score', 300, 850, 680),
                 credit_utilization_ratio=st.slider('Credit utilisation', 0.0, 1.0, 0.35),
                 missed_payments_12m=st.slider('Missed payments (12m)', 0, 10, 0),
                 avg_late_payment_days=st.slider('Avg late payment days', 0.0, 50.0, 3.0),
                 debt_balance_inr=st.number_input('Debt balance (INR)', 0, 500000, 35000, 1000))
    with c3:
        v.update(monthly_transaction_count=st.slider('Monthly transactions', 0, 160, 60),
                 monthly_spend_inr=st.number_input('Monthly spend (INR)', 0, 200000, 20000, 500),
                 cash_advance_count_6m=st.slider('Cash advances (6m)', 0, 7, 0),
                 complaints_last_6m=st.slider('Complaints (6m)', 0, 7, 0),
                 failed_login_attempts_3m=st.slider('Failed logins (3m)', 0, 12, 1),
                 days_since_last_txn=st.slider('Days since last transaction', 0, 180, 30))
    if st.button('Predict risk', type='primary', use_container_width=True):
        p = model.predict_proba(pd.DataFrame([v])[FEATURES])[0, 1]
        st.progress(float(p), text=f'Risk probability: {p:.1%}')
        if p >= thr:
            st.error('⚠️ HIGH RISK: send for manual review.')
        else:
            st.success('✅ LOW RISK: no alert needed.')

with batch:
    st.write('Upload a CSV with the same columns as the project dataset.')
    f = st.file_uploader('CSV file', type='csv')
    if f:
        try:
            d = pd.read_csv(f)
            if 'days_since_last_txn' not in d:
                dt = pd.to_datetime(d['last_transaction_date'])
                d['days_since_last_txn'] = (dt.max() - dt).dt.days
            d['risk_probability'] = model.predict_proba(d[FEATURES])[:, 1].round(4)
            d['alert'] = (d.risk_probability >= thr).map({True: 'HIGH', False: 'LOW'})
            st.metric('High-risk customers', int((d.alert == 'HIGH').sum()))
            st.dataframe(d.sort_values('risk_probability', ascending=False))
            st.download_button('⬇️ Download results', d.to_csv(index=False), 'risk_alerts.csv', 'text/csv')
        except (KeyError, ValueError) as e:
            st.error(f'Could not read this file. Check the columns: {e}')

with perf:
    st.dataframe(pd.read_csv('model/model_comparison.csv', index_col=0).round(3))
    for name in ['07_roc', '08_cm_final', '09_importance', '05b_sampling_tree']:
        st.image(f'screenshots/{name}.png')

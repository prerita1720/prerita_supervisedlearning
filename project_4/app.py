import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Message Intelligence", page_icon="📨", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#4f46e5,#06b6d4);padding:28px;border-radius:18px;color:#fff;margin-bottom:18px}
.hero h1{color:#fff;margin:0;padding:0}
.card{padding:18px;border-radius:14px;color:#fff;text-align:center;font-size:1.1rem}
.spam{background:linear-gradient(135deg,#dc2626,#f97316)}
.ham{background:linear-gradient(135deg,#059669,#10b981)}
</style><div class="hero"><h1>📨 Message Intelligence System</h1>Spam detection with KNN · SVM · Naive Bayes</div>""",
            unsafe_allow_html=True)

FEATURES = ["message_length", "word_count", "num_urls", "num_digits", "num_special_chars", "spam_keyword_score",
            "legit_keyword_score", "sender_activity_score", "sender_account_age_days",
            "messages_sent_last_24h", "hour_of_day", "day_of_week", "is_night"]


@st.cache_resource
def train():
    df = pd.read_excel("data/Message_Intelligence_Dataset_5200.xlsx")
    df["is_night"] = ((df.hour_of_day < 6) | (df.hour_of_day >= 22)).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df.spam_label, test_size=0.2,
                                          stratify=df.spam_label, random_state=42)
    algos = {"KNN": KNeighborsClassifier(1), "SVM Linear": SVC(kernel="linear"),
             "SVM RBF": SVC(), "Naive Bayes": GaussianNB()}
    models = {n: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m).fit(Xtr, ytr)
              for n, m in algos.items()}
    rows = {}
    for n, m in models.items():
        p = m.predict(Xte)
        rows[n] = [f(yte, p) for f in (accuracy_score, precision_score, recall_score, f1_score)]
    return df, models, pd.DataFrame(rows, index=["Accuracy", "Precision", "Recall", "F1"]).T


def keyword_score(text, words):
    return sum(w in text.lower() for w in words)


df, models, metrics = train()
predict_tab, compare_tab, data_tab = st.tabs(["🔍 Check a message", "📈 Model comparison", "📊 Data insights"])

with predict_tab:
    examples = {
        "Spam example": ("Limited offer! Get free gift cards before it expires! https://tinyurl.com/2154", 30, 25, 60),
        "Legitimate example": ("Can you send the report by end of day? 10:30 AM. Please confirm.", 5, 400, 50),
    }
    choice = st.radio("Load an example", list(examples), horizontal=True)
    text0, sent0, age0, act0 = examples[choice]
    left, right = st.columns([2, 1])
    text = left.text_area("Message", text0, height=140, key=f"t{choice}")
    sent = right.slider("Messages sent in last 24h", 0, 40, sent0, key=f"s{choice}")
    age = right.slider("Sender account age (days)", 1, 1500, age0, key=f"a{choice}")
    activity = right.slider("Sender activity score", 0, 100, act0, key=f"c{choice}")
    hour = right.slider("Hour of day", 0, 23, 12)
    day = right.selectbox("Day of week (0 = Monday)", range(7))

    if st.button("Analyse message", type="primary", width="stretch"):
        if not text.strip():
            st.warning("Please type a message.")
        else:
            row = pd.DataFrame([{
                "message_length": len(text), "word_count": len(text.split()),
                "num_urls": len(re.findall(r"https?://", text)), "num_digits": len(re.findall(r"\d", text)),
                "num_special_chars": text.count("!"),
                "spam_keyword_score": min(3, keyword_score(text, ["instant", "free", "offer", "bonus"])),
                "legit_keyword_score": min(2, keyword_score(text, ["review", "proposal", "meeting", "project",
                                                                   "report", "order", "schedule", "invoice"])),
                "sender_activity_score": activity, "sender_account_age_days": age,
                "messages_sent_last_24h": sent, "hour_of_day": hour, "day_of_week": day,
                "is_night": int(hour < 6 or hour >= 22)}])[FEATURES]
            for col, (name, m) in zip(st.columns(len(models)), models.items()):
                spam = m.predict(row)[0] == 1
                col.markdown(f'<div class="card {"spam" if spam else "ham"}"><b>{name}</b><br>'
                             f'{"🚫 SPAM" if spam else "✅ LEGITIMATE"}</div>', unsafe_allow_html=True)
            p = models["Naive Bayes"].predict_proba(row)[0, 1]
            st.progress(float(p), text=f"Naive Bayes P(Spam | message) = {p:.2%}")
            with st.expander("Features extracted from this message"):
                st.dataframe(row.T.rename(columns={0: "value"}))
            st.caption("Text features are approximated with simple rules; the dataset's original rules are not given.")

with compare_tab:
    st.dataframe(metrics.style.format("{:.4f}").highlight_max(color="#86efac"), width="stretch")
    st.bar_chart(metrics, stack=False)
    st.info("Scores are very high because this dataset separates cleanly. Real-world messages will be harder.")

with data_tab:
    a, b, c = st.columns(3)
    a.metric("Total messages", len(df))
    b.metric("Spam", int(df.spam_label.sum()))
    c.metric("Spam share", f"{df.spam_label.mean():.1%}")
    feature = st.selectbox("Average value by class", FEATURES, index=4)
    st.bar_chart(df.groupby(df.spam_label.map({0: "Legitimate", 1: "Spam"}))[feature].mean())
    st.dataframe(df.head(50))

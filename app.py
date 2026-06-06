"""
Deep Learning Fraud Detection System
Single-page Streamlit App — All Tasks Covered
Deployment-ready for Streamlit Cloud + GitHub
"""

import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import io, pickle, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
.section-title {
    font-size: 1.4rem; font-weight: 700; color: #00d4ff;
    border-left: 4px solid #00d4ff; padding-left: 10px;
    margin: 24px 0 12px 0;
}
.card {
    background: #1e2130; border-radius: 12px; padding: 16px;
    border: 1px solid #2e3250; margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("🔍 Fraud Detection AI")
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Settings")
SEQ_LEN = st.sidebar.slider("Sequence Length", 3, 10, 5)
EPOCHS  = st.sidebar.slider("Training Epochs", 5, 30, 10)
BATCH   = st.sidebar.selectbox("Batch Size", [64, 128, 256], index=1)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Override Dataset")
st.sidebar.markdown("Only needed if auto-load fails.")
sidebar_upload = st.sidebar.file_uploader("Upload creditcard.csv", type=["csv"], key="sidebar_csv")
st.sidebar.markdown("---")
st.sidebar.info("Scroll down to explore all sections — EDA → Models → Dashboard → Simulation.")

# ─────────────────────────────────────────────
# MODEL DIR (local only — not used on cloud)
# ─────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data_from_bytes(data_bytes):
    return pd.read_csv(io.BytesIO(data_bytes))

@st.cache_data(show_spinner=False)
def load_data_from_path(path):
    return pd.read_csv(path)

def section(title, icon=""):
    st.markdown(f'<div class="section-title">{icon} {title}</div>', unsafe_allow_html=True)

def save_model(model, name):
    model.save(os.path.join(MODEL_DIR, f"{name}.keras"))

def load_keras_model(name):
    p = os.path.join(MODEL_DIR, f"{name}.keras")
    if os.path.exists(p):
        return keras.models.load_model(p, compile=False)
    return None

def save_pkl(obj, name):
    with open(os.path.join(MODEL_DIR, f"{name}.pkl"), "wb") as f:
        pickle.dump(obj, f)

def load_pkl(name):
    p = os.path.join(MODEL_DIR, f"{name}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None

# ─────────────────────────────────────────────
# MODEL BUILDERS
# ─────────────────────────────────────────────
def build_dense(input_dim):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = Model(inp, out, name="Dense")
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m

def build_lstm(seq_len, feat_dim):
    inp = layers.Input(shape=(seq_len, feat_dim))
    x = layers.LSTM(64, return_sequences=False)(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = Model(inp, out, name="LSTM")
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m

def build_lstm_attention(seq_len, feat_dim):
    inp = layers.Input(shape=(seq_len, feat_dim))
    positions = tf.cast(tf.range(seq_len), tf.float32)
    pos_enc = tf.expand_dims(positions, -1)
    pos_enc = tf.tile(pos_enc, [1, feat_dim])
    pos_enc = tf.expand_dims(pos_enc, 0)
    x = layers.Lambda(lambda t: t + pos_enc * 0.01)(inp)
    lstm_out = layers.LSTM(64, return_sequences=True)(x)
    attn_scores = layers.Dense(1, activation="tanh")(lstm_out)
    attn_scores = layers.Softmax(axis=1)(attn_scores)
    context = layers.Multiply()([lstm_out, attn_scores])
    context = layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(context)
    x = layers.Dense(32, activation="relu")(context)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = Model(inp, out, name="LSTM_Attention")
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m

def preprocess(df):
    feature_cols = [c for c in df.columns if c not in ["Class", "Time"]]
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df_scaled, scaler, feature_cols

def make_sequences(df, feature_cols, seq_len):
    data   = df[feature_cols].values.astype(np.float32)
    labels = df["Class"].values.astype(np.float32)
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i: i + seq_len])
        y.append(labels[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ══════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════
st.title("🔍 Deep Learning Fraud Detection System")
st.caption("Sequential Financial Transactions · Credit Card Fraud Detection · Dense | LSTM | LSTM + Attention")
st.markdown("---")

# ══════════════════════════════════════════════════════
# TASK 1 — BUSINESS UNDERSTANDING
# ══════════════════════════════════════════════════════
section("Task 1 — Business Understanding", "💼")
col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### ❓ Why is Fraud Detection Difficult?")
    st.markdown("""
- **Extreme class imbalance** — fraud is < 0.2% of all transactions  
- **Adversarial behaviour** — fraudsters adapt to bypass detection  
- **Concept drift** — fraud patterns evolve constantly  
- **Sequential dependencies** — a single transaction looks innocent; patterns emerge across a sequence  
- **Real-time constraint** — decisions needed in milliseconds  
- **PCA-transformed features** — domain knowledge is obscured  
    """)
    st.markdown('</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### ⚠️ Why is Accuracy Alone Misleading?")
    st.markdown("""
- A model that **always predicts Legitimate** gets **~99.8% accuracy** but catches **zero fraud**  
- Better metrics for imbalanced data:
    - **Precision** — of flagged fraud, how many are actually fraud?
    - **Recall** — of all real fraud, how many did we catch?
    - **F1 Score** — balance of precision & recall
    - **PR-AUC** — best metric for heavily imbalanced classes
    - **ROC-AUC** — discrimination across all thresholds
- Business trade-off: high **Recall** (catch more fraud) vs high **Precision** (fewer false alarms)
    """)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ══════════════════════════════════════════════════════
# DATASET LOADING
# ══════════════════════════════════════════════════════
section("Load Dataset", "📂")

# Priority: local path (auto) → sidebar upload → main upload
df = None

# 1. Auto-load from local paths (works on dev machine instantly)
LOCAL_PATHS = [
    r"C:\aids\datasets\creditcard.csv",
    r"data/creditcard.csv",
    r"creditcard.csv",
]
for p in LOCAL_PATHS:
    if os.path.exists(p):
        with st.spinner("Loading dataset..."):
            df = load_data_from_path(p)
        st.success(f"✅ Dataset auto-loaded — **{len(df):,} rows**, **{df.shape[1]} columns**")
        break

# 2. Sidebar upload
if df is None and sidebar_upload is not None:
    df = load_data_from_bytes(sidebar_upload.read())
    st.success(f"✅ Loaded from sidebar — {len(df):,} rows")

# 3. Main upload area (shown only when no local file found)
if df is None:
    st.info("No local `creditcard.csv` found. Upload it below.")
    st.markdown("📥 Download from: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    main_upload = st.file_uploader("Upload creditcard.csv", type=["csv"], key="main_csv")
    if main_upload is not None:
        df = load_data_from_bytes(main_upload.read())
        st.success(f"✅ Loaded — {len(df):,} rows")

if df is None:
    st.warning("Waiting for dataset upload...")
    st.stop()

# Validate
if not {"Class", "Amount"}.issubset(df.columns):
    st.error(f"Missing required columns. Found: {list(df.columns)}")
    st.stop()

st.dataframe(df.head(5), use_container_width=True)
st.markdown("---")

# ══════════════════════════════════════════════════════
# TASK 2 — EXPLORATORY ANALYSIS
# ══════════════════════════════════════════════════════
section("Task 2 — Exploratory Analysis", "📊")

fraud_count = int(df["Class"].sum())
legit_count = len(df) - fraud_count
fraud_pct   = fraud_count / len(df) * 100
imbalance   = legit_count / fraud_count

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{len(df):,}")
c2.metric("Fraud",       f"{fraud_count:,}",  f"{fraud_pct:.3f}%")
c3.metric("Legitimate",  f"{legit_count:,}",  f"{100-fraud_pct:.2f}%")
c4.metric("Imbalance Ratio", f"1 : {imbalance:.0f}")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("##### Class Distribution")
    fig = px.pie(
        values=[fraud_count, legit_count],
        names=["Fraud", "Legitimate"],
        color_discrete_sequence=["#ff4b4b", "#00cc88"],
        hole=0.45
    )
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=300)
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.markdown("##### Transaction Amount Distribution")
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=df[df["Class"]==0]["Amount"], name="Legitimate",
                                marker_color="#00cc88", opacity=0.7, xbins=dict(size=20)))
    fig2.add_trace(go.Histogram(x=df[df["Class"]==1]["Amount"], name="Fraud",
                                marker_color="#ff4b4b", opacity=0.8, xbins=dict(size=20)))
    fig2.update_layout(barmode="overlay", paper_bgcolor="rgba(0,0,0,0)",
                       font_color="white", height=300,
                       xaxis_title="Amount ($)", yaxis_title="Count")
    st.plotly_chart(fig2, use_container_width=True)

col_c, col_d = st.columns(2)
with col_c:
    st.markdown("##### Fraud vs Legitimate — Amount Box Plot")
    fig3 = px.box(df, x="Class", y="Amount", color="Class",
                  color_discrete_map={0: "#00cc88", 1: "#ff4b4b"})
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=300)
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    st.markdown("##### Transaction Volume Over Time")
    time_bins  = pd.cut(df["Time"], bins=48)
    time_fraud = df[df["Class"]==1].groupby(time_bins, observed=True).size()
    time_legit = df[df["Class"]==0].groupby(time_bins, observed=True).size()
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(y=time_legit.values, name="Legitimate",
                              line=dict(color="#00cc88")))
    fig4.add_trace(go.Scatter(y=time_fraud.values, name="Fraud",
                              line=dict(color="#ff4b4b"), yaxis="y2"))
    fig4.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=300,
        xaxis_title="Time Bin", yaxis_title="Legit Count",
        yaxis2=dict(title="Fraud Count", overlaying="y", side="right")
    )
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("##### Correlation Heatmap (Top Features)")
sample_cols = [c for c in df.columns if c != "Time"][:16]
fig_corr, ax_corr = plt.subplots(figsize=(12, 4))
fig_corr.patch.set_facecolor("none")
ax_corr.set_facecolor("none")
sns.heatmap(df[sample_cols].corr(), ax=ax_corr, cmap="coolwarm",
            annot=False, linewidths=0.3)
plt.xticks(color="white", fontsize=8, rotation=45)
plt.yticks(color="white", fontsize=8)
st.pyplot(fig_corr, use_container_width=True)
plt.close()

st.markdown("---")

# ══════════════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════════════
section("Data Preprocessing", "⚙️")
df_scaled, scaler, feature_cols = preprocess(df)

X_flat = df_scaled[feature_cols].values.astype(np.float32)
y_flat = df_scaled["Class"].values.astype(np.float32)
X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
    X_flat, y_flat, test_size=0.2, stratify=y_flat, random_state=42
)
neg, pos = np.bincount(y_tr_f.astype(int))
cw = {0: 1.0, 1: float(neg / pos)}

st.info(f"Features: **{len(feature_cols)}** | Train: **{len(X_tr_f):,}** | "
        f"Test: **{len(X_te_f):,}** | Fraud class weight: **{cw[1]:.1f}x**")
st.markdown("---")

# ══════════════════════════════════════════════════════
# TASK 3 — SEQUENCE GENERATION
# ══════════════════════════════════════════════════════
section("Task 3 — Sequence Generation", "🔢")
st.markdown(f"Each model sees the last **{SEQ_LEN} transactions** to predict whether the next one is fraudulent.")

seq_cols = st.columns(SEQ_LEN + 2)
for i in range(SEQ_LEN):
    with seq_cols[i]:
        st.markdown(f"""
        <div style='background:#1e2130;border-radius:8px;padding:8px;
                    text-align:center;border:1px solid #2e3250'>
            <div style='color:#aaa;font-size:0.75rem'>Txn {i+1}</div>
            <div style='font-size:1.2rem'>💳</div>
            <div style='color:#888;font-size:0.7rem'>Input</div>
        </div>""", unsafe_allow_html=True)
with seq_cols[SEQ_LEN]:
    st.markdown("<div style='text-align:center;font-size:2rem;padding-top:8px'>➡️</div>",
                unsafe_allow_html=True)
with seq_cols[SEQ_LEN + 1]:
    st.markdown(f"""
    <div style='background:#2a1020;border-radius:8px;padding:8px;
                text-align:center;border:1px solid #ff4b4b'>
        <div style='color:#aaa;font-size:0.75rem'>Txn {SEQ_LEN+1}</div>
        <div style='font-size:1.2rem'>⚠️</div>
        <div style='color:#ff4b4b;font-size:0.7rem'>Predict Fraud?</div>
    </div>""", unsafe_allow_html=True)

with st.spinner("Building sequences..."):
    X_seq, y_seq = make_sequences(df_scaled, feature_cols, SEQ_LEN)
    X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
        X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42
    )
st.success(f"Sequences shape: `{X_seq.shape}` — {X_seq.shape[0]:,} samples × {SEQ_LEN} steps × {X_seq.shape[2]} features")
st.markdown("---")

# ══════════════════════════════════════════════════════
# TASK 4 & 5 — TRAIN MODELS
# ══════════════════════════════════════════════════════
section("Task 4 & 5 — Model Training", "🧠")
st.markdown("""
| Model | Architecture | Notes |
|---|---|---|
| **A — Dense** | Fully connected layers | No sequence awareness |
| **B — LSTM** | LSTM → Dense | Captures temporal order |
| **C — LSTM + Attention** | LSTM → Attention → Dense | Knows *which* transaction mattered most |
""")
st.markdown("""
> **Why transaction order matters:** Fraud is often sequential — e.g. a small test charge, then a large purchase.  
> **Positional encoding** injects each transaction's index into the input, so the model knows Txn1 came *before* Txn3, not just that both occurred.
""")

train_btn = st.button("🚀 Train All 3 Models", type="primary", use_container_width=True)
results = {}

if train_btn:
    es = EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss")
    prog = st.progress(0, text="Starting...")

    with st.spinner("Model A — Dense Network..."):
        mA = build_dense(X_tr_f.shape[1])
        mA.fit(X_tr_f, y_tr_f, epochs=EPOCHS, batch_size=BATCH,
               validation_split=0.1, class_weight=cw, callbacks=[es], verbose=0)
        save_model(mA, "dense")
        pA = mA.predict(X_te_f, verbose=0).ravel()
        results["Dense"] = {"model": mA, "y_pred_prob": pA, "y_true": y_te_f}
    prog.progress(33, text="Model A done ✅")

    with st.spinner("Model B — LSTM..."):
        mB = build_lstm(SEQ_LEN, X_tr_s.shape[2])
        mB.fit(X_tr_s, y_tr_s, epochs=EPOCHS, batch_size=BATCH,
               validation_split=0.1, class_weight=cw, callbacks=[es], verbose=0)
        save_model(mB, "lstm")
        pB = mB.predict(X_te_s, verbose=0).ravel()
        results["LSTM"] = {"model": mB, "y_pred_prob": pB, "y_true": y_te_s}
    prog.progress(66, text="Model B done ✅")

    with st.spinner("Model C — LSTM + Attention + Positional Encoding..."):
        mC = build_lstm_attention(SEQ_LEN, X_tr_s.shape[2])
        mC.fit(X_tr_s, y_tr_s, epochs=EPOCHS, batch_size=BATCH,
               validation_split=0.1, class_weight=cw, callbacks=[es], verbose=0)
        save_model(mC, "lstm_attention")
        pC = mC.predict(X_te_s, verbose=0).ravel()
        results["LSTM+Attention"] = {"model": mC, "y_pred_prob": pC, "y_true": y_te_s}
    prog.progress(100, text="All models trained ✅")

    save_pkl(scaler, "scaler")
    save_pkl(feature_cols, "feature_cols")
    st.success("💾 All 3 models saved.")

else:
    mA = load_keras_model("dense")
    mB = load_keras_model("lstm")
    mC = load_keras_model("lstm_attention")
    if mA and mB and mC:
        pA = mA.predict(X_te_f, verbose=0).ravel()
        pB = mB.predict(X_te_s, verbose=0).ravel()
        pC = mC.predict(X_te_s, verbose=0).ravel()
        results = {
            "Dense":          {"model": mA, "y_pred_prob": pA, "y_true": y_te_f},
            "LSTM":           {"model": mB, "y_pred_prob": pB, "y_true": y_te_s},
            "LSTM+Attention": {"model": mC, "y_pred_prob": pC, "y_true": y_te_s},
        }
        st.info("Loaded saved models. Click **Train All 3 Models** to retrain from scratch.")
    else:
        st.warning("No saved models found. Click **Train All 3 Models** above to begin.")

# ══════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════
if results:
    st.markdown("---")
    section("Model Comparison", "📈")

    rows, colors = [], ["#00d4ff", "#ff9500", "#ff4b4b"]
    for name, r in results.items():
        y_pred = (r["y_pred_prob"] >= 0.5).astype(int)
        rpt = classification_report(r["y_true"], y_pred, output_dict=True, zero_division=0)
        rows.append({
            "Model":     name,
            "ROC-AUC":   round(roc_auc_score(r["y_true"], r["y_pred_prob"]), 4),
            "PR-AUC":    round(average_precision_score(r["y_true"], r["y_pred_prob"]), 4),
            "F1-Fraud":  round(rpt["1"]["f1-score"], 4),
            "Precision": round(rpt["1"]["precision"], 4),
            "Recall":    round(rpt["1"]["recall"], 4),
        })

    cmp_df = pd.DataFrame(rows)
    st.dataframe(
        cmp_df.style.highlight_max(subset=["ROC-AUC","PR-AUC","F1-Fraud"], color="#1a4a2a"),
        use_container_width=True
    )

    col_r, col_pr = st.columns(2)
    with col_r:
        st.markdown("##### ROC Curves")
        fig_roc = go.Figure()
        fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                          line=dict(dash="dash", color="#555"))
        for (name, r), c in zip(results.items(), colors):
            fpr, tpr, _ = roc_curve(r["y_true"], r["y_pred_prob"])
            auc = roc_auc_score(r["y_true"], r["y_pred_prob"])
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr,
                                         name=f"{name} (AUC={auc:.3f})",
                                         line=dict(color=c)))
        fig_roc.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                              height=340, xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_pr:
        st.markdown("##### Precision-Recall Curves")
        fig_pr = go.Figure()
        for (name, r), c in zip(results.items(), colors):
            prec, rec, _ = precision_recall_curve(r["y_true"], r["y_pred_prob"])
            ap = average_precision_score(r["y_true"], r["y_pred_prob"])
            fig_pr.add_trace(go.Scatter(x=rec, y=prec,
                                         name=f"{name} (AP={ap:.3f})",
                                         line=dict(color=c)))
        fig_pr.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                             height=340, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("##### Confusion Matrices")
    cm_cols = st.columns(3)
    for (name, r), col in zip(results.items(), cm_cols):
        with col:
            cm = confusion_matrix(r["y_true"], (r["y_pred_prob"] >= 0.5).astype(int))
            fig_cm, ax = plt.subplots(figsize=(4, 3))
            fig_cm.patch.set_facecolor("none")
            ax.set_facecolor("none")
            sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="RdYlGn", cbar=False,
                        xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"])
            ax.set_title(name, color="white")
            ax.tick_params(colors="white")
            st.pyplot(fig_cm, use_container_width=True)
            plt.close()

    st.markdown("---")

    # ══════════════════════════════════════════
    # TASK 6 — ATTENTION INVESTIGATION
    # ══════════════════════════════════════════
    section("Task 6 — Attention Investigation", "🔎")
    st.markdown("**Which transaction in the sequence influenced the fraud prediction most?**")

    mC_loaded = results["LSTM+Attention"]["model"]
    try:
        attn_layer_output = None
        for layer in mC_loaded.layers:
            if "softmax" in layer.name.lower():
                attn_layer_output = layer.output
                break

        if attn_layer_output is not None:
            attn_model = Model(inputs=mC_loaded.input, outputs=attn_layer_output)
            fraud_idx = np.where(y_te_s == 1)[0][:8]
            if len(fraud_idx):
                attn_w = attn_model.predict(X_te_s[fraud_idx], verbose=0)[:, :, 0]
                avg_w  = attn_w.mean(axis=0)

                fig_attn, ax_attn = plt.subplots(figsize=(10, 3))
                fig_attn.patch.set_facecolor("none")
                ax_attn.set_facecolor("none")
                bar_colors = ["#ff4b4b" if v == avg_w.max() else "#00d4ff" for v in avg_w]
                bars = ax_attn.bar([f"Txn {i+1}" for i in range(SEQ_LEN)], avg_w, color=bar_colors)
                ax_attn.set_title("Avg Attention Weights — Fraud Sequences", color="white")
                ax_attn.tick_params(colors="white")
                ax_attn.set_ylabel("Attention Weight", color="white")
                for bar, val in zip(bars, avg_w):
                    ax_attn.text(bar.get_x() + bar.get_width()/2,
                                 bar.get_height() + 0.001,
                                 f"{val:.3f}", ha="center", color="white", fontsize=9)
                st.pyplot(fig_attn, use_container_width=True)
                plt.close()

                top_txn = int(avg_w.argmax()) + 1
                st.info(f"🔴 **Transaction {top_txn}** had the highest attention weight "
                        f"({avg_w.max():.3f}) — the model focused on this step most when predicting fraud.")
    except Exception as e:
        st.warning(f"Attention extraction skipped: {e}")

    st.markdown("---")

# ══════════════════════════════════════════════════════
# TASK 7 — FRAUD INTELLIGENCE DASHBOARD
# ══════════════════════════════════════════════════════
section("Task 7 — Fraud Intelligence Dashboard", "🖥️")
st.markdown("Upload any transaction CSV to score it for fraud probability.")

dash_upload = st.file_uploader("Upload Transactions CSV for Scoring", type=["csv"], key="dash_csv")

if dash_upload:
    upload_df = pd.read_csv(dash_upload)
    st.write(f"Uploaded: **{len(upload_df):,} rows**")
    st.dataframe(upload_df.head(), use_container_width=True)

    sc_use  = load_pkl("scaler")       or scaler
    fc_use  = load_pkl("feature_cols") or feature_cols
    mC_use  = load_keras_model("lstm_attention")
    if mC_use is None and results:
        mC_use = results["LSTM+Attention"]["model"]

    if mC_use is None:
        st.error("No trained model found. Train the models first.")
    else:
        missing = [c for c in fc_use if c not in upload_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            try:
                scaled_up = upload_df.copy()
                scaled_up[fc_use] = sc_use.transform(upload_df[fc_use])
                X_up, _ = make_sequences(scaled_up.assign(Class=0), fc_use, SEQ_LEN)

                if len(X_up) == 0:
                    st.warning(f"Need at least {SEQ_LEN + 1} rows to form sequences.")
                else:
                    with st.spinner("Scoring transactions..."):
                        probs = mC_use.predict(X_up, verbose=0).ravel()

                    out = upload_df.iloc[SEQ_LEN:].copy().reset_index(drop=True)
                    out["Fraud_Probability"] = np.round(probs, 4)
                    out["Risk_Level"]  = pd.cut(out["Fraud_Probability"],
                                                bins=[-0.001, 0.3, 0.6, 1.001],
                                                labels=["🟢 Low", "🟡 Medium", "🔴 High"])
                    out["Prediction"]  = (out["Fraud_Probability"] >= 0.5).map(
                                          {True: "🚨 FRAUD", False: "✅ Legitimate"})

                    high_risk = out[out["Fraud_Probability"] >= 0.5]
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Total Scored",   len(out))
                    s2.metric("🚨 Flagged",      len(high_risk),
                               f"{len(high_risk)/len(out)*100:.1f}%")
                    s3.metric("✅ Legitimate",   len(out) - len(high_risk))

                    show = ["Fraud_Probability","Risk_Level","Prediction"]
                    if "Amount" in out.columns:
                        show = ["Amount"] + show
                    st.markdown("#### Scored Transactions")
                    st.dataframe(out[show].head(100), use_container_width=True)

                    if len(high_risk):
                        st.markdown("#### 🔴 High-Risk Transactions")
                        st.dataframe(high_risk[show].head(50), use_container_width=True)
                    else:
                        st.success("No high-risk transactions detected.")

                    fig_d = px.histogram(out, x="Fraud_Probability", nbins=50,
                                         color_discrete_sequence=["#00d4ff"],
                                         title="Fraud Probability Distribution")
                    fig_d.add_vline(x=0.5, line_dash="dash", line_color="#ff4b4b",
                                    annotation_text="Threshold 0.5")
                    fig_d.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                    st.plotly_chart(fig_d, use_container_width=True)
            except Exception as e:
                st.error(f"Scoring error: {e}")

st.markdown("---")

# ══════════════════════════════════════════════════════
# BONUS — REAL-TIME SIMULATION
# ══════════════════════════════════════════════════════
section("Bonus — Real-Time Fraud Simulation", "⚡")
st.markdown("Stream 10 random test transactions one-by-one and watch fraud scores update live.")

if st.button("▶️ Run Simulation", use_container_width=True):
    mC_sim = load_keras_model("lstm_attention")
    if mC_sim is None and results:
        mC_sim = results["LSTM+Attention"]["model"]

    if mC_sim is None:
        st.error("Train the models first.")
    else:
        sample_idx = random.sample(range(len(X_te_s)), min(10, len(X_te_s)))
        placeholder = st.empty()
        log = []
        for i, idx in enumerate(sample_idx):
            prob      = float(mC_sim.predict(X_te_s[idx:idx+1], verbose=0)[0][0])
            true_lbl  = int(y_te_s[idx])
            log.append({
                "Step":       i + 1,
                "Fraud Prob": f"{prob:.4f}",
                "Prediction": "🚨 FRAUD" if prob >= 0.5 else "✅ Legitimate",
                "Actual":     "🚨 FRAUD" if true_lbl == 1 else "✅ Legitimate",
                "Match":      "✅" if (prob >= 0.5) == bool(true_lbl) else "❌"
            })
            with placeholder.container():
                st.markdown(f"**Transaction {i+1}/10**")
                st.dataframe(pd.DataFrame(log), use_container_width=True)
            time.sleep(0.4)

        placeholder.empty()
        st.success("Simulation complete!")
        st.dataframe(pd.DataFrame(log), use_container_width=True)

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#555;font-size:0.8rem'>"
    "Deep Learning Fraud Detection · Credit Card Fraud Dataset · "
    "Dense | LSTM | LSTM+Attention+Positional Encoding"
    "</div>",
    unsafe_allow_html=True
)

# 🔍 Deep Learning Fraud Detection System

A single-page Streamlit app for detecting credit card fraud using sequential transaction analysis.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

---

## 📋 Features

| Section | Description |
|---|---|
| Business Understanding | Why fraud detection is hard, why accuracy is misleading |
| Exploratory Analysis | Class distribution, amount charts, correlation heatmap |
| Sequence Generation | Build transaction sequences for temporal modelling |
| Model Training | Dense Network vs LSTM vs LSTM + Attention + Positional Encoding |
| Model Comparison | ROC-AUC, PR-AUC, F1, confusion matrices |
| Attention Investigation | Which transaction influenced fraud prediction most |
| Fraud Dashboard | Upload CSV → get fraud probability scores |
| Real-Time Simulation | Stream transactions live with fraud alerts |

---

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection-system.git
cd fraud-detection-system
pip install -r requirements.txt
streamlit run app.py
```

Then upload `creditcard.csv` in the app (download from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)).

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy**

> **Note:** Upload `creditcard.csv` via the in-app uploader after deploying — the dataset is not included in the repo (too large).

---

## 🗂️ Project Structure

```
.
├── app.py                  # Main Streamlit app (all tasks)
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Dark theme config
├── models/                 # Saved models (generated after training)
└── README.md
```

---

## 📦 Dataset

**Credit Card Fraud Detection** — [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
284,807 transactions · 492 fraud cases · 28 PCA features + Amount + Time

---

## 🧠 Models

- **Model A — Dense**: Flat feature vector, no temporal awareness  
- **Model B — LSTM**: Captures sequential transaction patterns  
- **Model C — LSTM + Attention + Positional Encoding**: Knows *which* transaction in the sequence mattered most

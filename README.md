# 📡 Telecom Crowd Prediction System

A machine learning web application built with **Python**, **Scikit-learn**, and **Streamlit** that predicts telecom network crowd levels — **Low**, **Medium**, or **High** — based on real-time network usage parameters.

---

## 📌 Project Description

The Telecom Crowd Prediction System analyses network usage data such as active user count, time of day, session duration, and session count to classify current crowd intensity. It provides actionable recommendations to network operators for optimal bandwidth management.

**Target Variable:** `Crowd_Level` — Low | Medium | High

---

## 🗂️ Folder Structure

```
Telecom Crowd Prediction/
│
├── telecom_crowd_dataset.csv   # Dataset (501 records)
├── train_model.py              # Model training script
├── app.py                      # Streamlit web application
├── model.pkl                   # Saved Random Forest model
├── scaler.pkl                  # Saved StandardScaler
├── label_encoder.pkl           # Saved LabelEncoder
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## ⚙️ Installation

1. **Clone or download** the project folder.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️ Training the Model

Run the training script to preprocess the data, train the Random Forest model, and save the artifacts:

```bash
python train_model.py
```

This will generate:
- `model.pkl`
- `scaler.pkl`
- `label_encoder.pkl`

---

## 🚀 Running the Application

After training, start the Streamlit app:

```bash
streamlit run app.py
```

Open your browser and go to: [http://localhost:8501](http://localhost:8501)

---

## 📊 Model Details

| Property          | Value                    |
|-------------------|--------------------------|
| Algorithm         | Random Forest Classifier |
| Estimators        | 100 trees                |
| Train/Test Split  | 80% / 20%                |
| Scaler            | StandardScaler           |
| Evaluation Metrics| Accuracy, Precision, Recall, F1 Score, Confusion Matrix |

---

## 🖥️ App Pages

| Page         | Description                                      |
|--------------|--------------------------------------------------|
| 🏠 Home      | Project overview with 4 key metric cards         |
| 🔮 Prediction | Input form + crowd level prediction + recommendations |
| 📊 Model Info | Model parameters and feature importance table    |
| ℹ️ About     | Project details, developer info, dataset schema  |

---

## 🎯 Prediction Classes

| Level  | Indicator | Recommendation                                      |
|--------|-----------|-----------------------------------------------------|
| Low    | 🟢         | Network operating normally — no action needed       |
| Medium | 🟡         | Monitor network traffic — prepare for load increase |
| High   | 🔴         | Increase bandwidth · Enable nearby tower · Balance load |

---

## 📸 Screenshots

> Add screenshots of the app here after running it locally.

---

## 🧰 Technology Stack

- **Language:** Python 3.x
- **ML Library:** Scikit-learn
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Model Persistence:** Joblib

---

## 👨‍💻 Developer

**Kamalesh**  
College Mini Project — 2025–2026

# 🌴 California House Price Predictor

A machine learning web app to predict house prices in California using LightGBM.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100-green) ![LightGBM](https://img.shields.io/badge/LightGBM-85%25_Accuracy-orange)

---

## 📊 Model Performance

| Model | R² Score |
|-------|----------|
| Linear Regression | 57.58% |
| Random Forest | 80.20% |
| XGBoost Basic | 84.09% |
| XGBoost Tuned | 85.44% |
| **LightGBM (Final)** | **85.85%** ✅ |

---

## 🚀 Features

- 🔮 Predict house prices across California cities
- 🔍 Search any California city → Auto lat/long fill
- 📍 View best scenic spots & shopping malls
- 🎓 Explore top schools & universities
- 📰 California real estate news & market updates
- 📩 Contact form

---

## 🛠️ Tech Stack

- **ML Model** - LightGBM with feature engineering
- **Backend** - FastAPI
- **Frontend** - HTML, CSS, JavaScript
- **Dataset** - California Housing Dataset (scikit-learn)

---

## 🔑 Key Features Used

| Feature | Importance |
|---------|------------|
| MedInc (Median Income) | 52% 🏆 |
| Latitude / Longitude | 18% |
| AveRooms | 10% |
| HouseAge | 8% |

---

## ⚙️ Installation

```bash
# Clone the repo
git clone https://github.com/SARAVANAKUMAR0911/california-house-price-prediction.git
cd california-house-price-prediction

# Install dependencies
pip install fastapi uvicorn lightgbm scikit-learn pandas numpy

# Run the app
uvicorn app:app --reload
```

Open browser → `http://127.0.0.1:8000`

---

## 📁 Project Structure

```
├── app.py                  # FastAPI backend
├── test.py                 # Model training code
├── house_price_model.pkl   # Trained LightGBM model
├── templates/
│   └── index.html          # Frontend UI
└── requirements.txt
```

---

## 👨‍💻 Author

**Saravana Kumar** - [@SARAVANAKUMAR0911](https://github.com/SARAVANAKUMAR0911)

---

⭐ Star this repo if you found it useful!

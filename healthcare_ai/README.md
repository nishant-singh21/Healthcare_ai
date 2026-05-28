# Healthcare AI — Django Application

A machine learning-powered health assistant built with Django.

## Features
- Disease prediction (LR, Decision Tree, Random Forest) with 95%+ accuracy
- Medicine recommendations (OTC, prescription, natural remedies)
- Personalised diet planning per condition
- Daily health routine generation
- Model analytics dashboard

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Apply migrations
python manage.py migrate

# 3. Run the server
python manage.py runserver

# 4. Open http://127.0.0.1:8000
```

The ML models train automatically on first request (takes ~5 seconds).

## Pages
- `/`           — Symptom input & diagnosis
- `/analytics/` — Model performance metrics
- `/about/`     — Project info & team

## Tech Stack
- Backend: Django 4.2+
- ML: scikit-learn (LR, DT, Random Forest), PCA, StandardScaler
- Frontend: Vanilla JS + custom CSS (dark medical theme)

## Disclaimer
This is an assistive educational tool only — not a substitute for professional medical advice.

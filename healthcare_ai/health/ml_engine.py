"""
Healthcare AI - ML Engine
Trains disease prediction models (Logistic Regression, Decision Tree, Random Forest)
and provides prediction + recommendation utilities.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ──────────────────────────────────────────────
# Symptom / Disease definitions
# ──────────────────────────────────────────────
SYMPTOMS = [
    "fever", "cough", "fatigue", "difficulty_breathing", "headache",
    "sore_throat", "runny_nose", "body_aches", "chills", "nausea",
    "vomiting", "diarrhea", "abdominal_pain", "loss_of_appetite",
    "skin_rash", "joint_pain", "chest_pain", "back_pain", "dizziness",
    "sweating", "weight_loss", "blurred_vision", "frequent_urination",
    "excessive_thirst", "swollen_lymph_nodes", "yellowing_skin",
    "dark_urine", "pale_stool", "itching", "muscle_weakness",
    "numbness", "memory_loss", "anxiety", "depression", "insomnia",
    "swelling", "hair_loss", "dry_skin", "constipation", "blood_in_urine",
    "palpitations", "shortness_of_breath"
]

DISEASES = {
    "Common Cold":          [1,1,1,0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "Influenza":            [1,1,1,1,1,1,1,1,1,1,1,0,0,1,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "COVID-19":             [1,1,1,1,1,1,0,1,1,1,1,1,0,1,0,1,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    "Pneumonia":            [1,1,1,1,1,0,0,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    "Tuberculosis":         [1,1,1,1,0,0,0,0,1,0,0,0,0,1,0,0,1,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],
    "Diabetes":             [0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,1,1,0,0,0,0,1,0,1,0,0,0,0,1,0,1,0,0,0,0],
    "Hypertension":         [0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,1],
    "Malaria":              [1,0,1,0,1,0,0,1,1,1,1,1,1,1,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "Dengue":               [1,0,1,0,1,0,0,1,1,1,0,0,1,0,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "Typhoid":              [1,0,1,0,1,1,0,1,0,1,1,1,1,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0],
    "Hepatitis":            [1,0,1,0,1,0,0,0,0,1,1,1,1,1,0,1,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "Asthma":               [0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1],
    "Arthritis":            [0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,1,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0],
    "Migraine":             [0,0,1,0,1,0,0,0,0,1,1,0,0,1,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    "Anemia":               [0,0,1,1,1,0,0,0,0,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,1,1,0,0,1,1],
    "Kidney Disease":       [0,0,1,0,1,0,0,0,0,1,1,0,1,1,0,0,1,1,0,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0,1,0,1,0,1,0,1],
    "Heart Disease":        [0,0,1,1,0,0,0,0,0,1,0,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,1],
    "Thyroid Disorder":     [0,0,1,0,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,1,1,0,0,0,0,0,0,0,1,0,0,0,0,1,1,1,1,1,1,0,1,1],
    "Liver Disease":        [1,0,1,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,1,1,0,0,0,0,0,1,1,1,0,0,0,0,0,0,1,0,0,0,0,0,0],
    "Gastritis":            [0,0,1,0,1,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],
}

MEDICINE_DB = {
    "Common Cold": {
        "otc": ["Paracetamol (500mg every 6h)", "Cetirizine (10mg at night)", "Pseudoephedrine nasal spray"],
        "prescription": ["Amoxicillin (if bacterial secondary infection)"],
        "natural": ["Honey-ginger tea", "Steam inhalation", "Vitamin C supplements"],
        "avoid": ["Aspirin in children under 12", "Alcohol"],
    },
    "Influenza": {
        "otc": ["Paracetamol (500–1000mg every 6h)", "Ibuprofen (400mg every 8h)"],
        "prescription": ["Oseltamivir (Tamiflu) 75mg twice daily for 5 days"],
        "natural": ["Elderberry syrup", "Zinc lozenges", "Rest and hydration"],
        "avoid": ["NSAIDs with stomach ulcers", "Strenuous activity"],
    },
    "COVID-19": {
        "otc": ["Paracetamol (fever/pain)", "Antihistamines for cough"],
        "prescription": ["Molnupiravir / Paxlovid (high-risk, consult doctor)", "Dexamethasone (severe cases)"],
        "natural": ["Vitamin D3", "Zinc", "Honey and warm water"],
        "avoid": ["Self-medicating with antibiotics", "Ibuprofen in early stage"],
    },
    "Diabetes": {
        "otc": ["Glucose tablets (hypoglycemia)", "Aspirin (low dose, doctor-advised)"],
        "prescription": ["Metformin 500mg twice daily", "Insulin (Type 1 / advanced Type 2)", "Glipizide"],
        "natural": ["Bitter melon extract", "Fenugreek seeds", "Cinnamon supplements"],
        "avoid": ["Sugary drinks", "High-GI foods", "Excessive alcohol"],
    },
    "Hypertension": {
        "otc": ["None (OTC medications may interfere)"],
        "prescription": ["Amlodipine 5mg daily", "Lisinopril 10mg daily", "Losartan 50mg daily"],
        "natural": ["DASH diet", "Garlic supplements", "Hibiscus tea"],
        "avoid": ["NSAIDs (raise BP)", "High sodium foods", "Caffeine in excess"],
    },
    "Malaria": {
        "otc": ["Paracetamol (fever management)"],
        "prescription": ["Artemether-Lumefantrine (first-line)", "Chloroquine (where sensitive)", "Primaquine (P. vivax)"],
        "natural": ["Neem leaf extract (supportive)", "Papaya leaf juice"],
        "avoid": ["Self-diagnosis delay", "Alcohol during treatment"],
    },
    "Asthma": {
        "otc": ["Salbutamol inhaler (rescue)"],
        "prescription": ["Budesonide inhaler (preventer)", "Montelukast 10mg daily", "Ipratropium bromide"],
        "natural": ["Breathing exercises", "Ginger tea", "Avoid triggers"],
        "avoid": ["Beta-blockers", "Aspirin/NSAIDs (aspirin-sensitive asthma)", "Smoke and dust"],
    },
    "Heart Disease": {
        "otc": ["Aspirin 75mg daily (doctor advised)"],
        "prescription": ["Atorvastatin 10–40mg", "Metoprolol", "Nitroglycerin (angina)"],
        "natural": ["Omega-3 fatty acids", "CoQ10", "Mediterranean diet"],
        "avoid": ["Trans fats", "Excessive sodium", "Smoking"],
    },
}

DEFAULT_MEDICINE = {
    "otc": ["Paracetamol (500mg every 6h as needed)", "ORS for hydration"],
    "prescription": ["Consult a physician for prescription medications"],
    "natural": ["Rest", "Adequate hydration", "Balanced nutrition"],
    "avoid": ["Self-medication without diagnosis"],
}

DIET_DB = {
    "Diabetes": {
        "eat": ["Brown rice", "Oats", "Leafy greens", "Legumes", "Fish", "Nuts", "Berries"],
        "avoid": ["White bread", "Sugary drinks", "Fried foods", "White rice", "Candy"],
        "plan": [
            {"meal": "Breakfast", "items": "Oatmeal with berries and almonds, Green tea"},
            {"meal": "Lunch", "items": "Grilled fish with quinoa and steamed broccoli"},
            {"meal": "Dinner", "items": "Lentil soup with whole-grain bread and salad"},
            {"meal": "Snacks", "items": "Handful of walnuts, cucumber sticks with hummus"},
        ],
    },
    "Hypertension": {
        "eat": ["Bananas", "Oats", "Fatty fish", "Berries", "Low-fat dairy", "Leafy greens", "Beets"],
        "avoid": ["Pickles", "Canned soups", "Processed meats", "Table salt", "Alcohol"],
        "plan": [
            {"meal": "Breakfast", "items": "Banana smoothie with low-fat milk, whole-grain toast"},
            {"meal": "Lunch", "items": "Baked salmon with steamed spinach and quinoa"},
            {"meal": "Dinner", "items": "Vegetable stew with brown rice"},
            {"meal": "Snacks", "items": "Unsalted almonds, fresh fruit"},
        ],
    },
    "Common Cold": {
        "eat": ["Chicken soup", "Ginger tea", "Citrus fruits", "Honey", "Garlic", "Broth"],
        "avoid": ["Dairy (may increase mucus)", "Alcohol", "Fried food"],
        "plan": [
            {"meal": "Breakfast", "items": "Warm oatmeal with honey and ginger tea"},
            {"meal": "Lunch", "items": "Chicken soup with vegetables"},
            {"meal": "Dinner", "items": "Light vegetable broth with whole-grain crackers"},
            {"meal": "Snacks", "items": "Orange slices, warm turmeric milk"},
        ],
    },
}

DEFAULT_DIET = {
    "eat": ["Fresh fruits and vegetables", "Whole grains", "Lean protein", "Legumes", "Plenty of water"],
    "avoid": ["Processed foods", "Excessive sugar", "Fried foods", "Alcohol"],
    "plan": [
        {"meal": "Breakfast", "items": "Oats with fruit and nuts"},
        {"meal": "Lunch", "items": "Grilled chicken/paneer with salad and brown rice"},
        {"meal": "Dinner", "items": "Lentil soup with whole-wheat roti and vegetables"},
        {"meal": "Snacks", "items": "Fruits, nuts, or yogurt"},
    ],
}

ROUTINE_DB = {
    "Diabetes": {
        "exercise": "30 min brisk walk + 10 min resistance training",
        "hydration": "2.5–3 litres water daily",
        "medication": "Take medications with meals as prescribed",
        "sleep": "7–8 hours; maintain consistent sleep schedule",
        "extra": "Monitor blood glucose before and after exercise. Check feet daily.",
    },
    "Hypertension": {
        "exercise": "30 min moderate aerobic exercise (no heavy lifting)",
        "hydration": "2–2.5 litres daily",
        "medication": "Take anti-hypertensives at same time daily",
        "sleep": "7–9 hours; avoid late-night screens",
        "extra": "Practice deep breathing. Monitor BP twice daily. Reduce salt intake.",
    },
    "Asthma": {
        "exercise": "20 min swimming or yoga (avoid cold/dry air exercise)",
        "hydration": "2–3 litres; warm fluids preferred",
        "medication": "Use preventer inhaler every morning; keep rescue inhaler accessible",
        "sleep": "8 hours; use allergen-proof pillow covers",
        "extra": "Avoid allergens. Track triggers in a diary. Never skip preventer inhaler.",
    },
}

DEFAULT_ROUTINE = {
    "exercise": "30 min moderate walking or light yoga",
    "hydration": "2–3 litres of water daily",
    "medication": "Take medications as prescribed by your physician",
    "sleep": "7–8 hours of quality sleep",
    "extra": "Avoid smoking. Limit alcohol. Practice stress management.",
}

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models")


def _ensure_model_dir():
    os.makedirs(MODEL_PATH, exist_ok=True)


def _generate_dataset(n_per_disease=80):
    """Generate a synthetic symptom-disease dataset with noise."""
    np.random.seed(42)
    rows, labels = [], []
    for disease, template in DISEASES.items():
        for _ in range(n_per_disease):
            noise = np.random.binomial(1, 0.1, len(SYMPTOMS))
            row = np.clip(np.array(template) + noise - np.random.binomial(1, 0.05, len(SYMPTOMS)), 0, 1)
            rows.append(row)
            labels.append(disease)
    df = pd.DataFrame(rows, columns=SYMPTOMS)
    df["disease"] = labels
    return df


def train_models():
    """Train all three classifiers and save the best one."""
    _ensure_model_dir()
    df = _generate_dataset()
    X = df[SYMPTOMS].values
    y_raw = df["disease"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Feature selection
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    top_n = max(int(0.8 * len(SYMPTOMS)), 10)
    top_idx = np.argsort(mi)[-top_n:]
    X_train_sel = X_train[:, top_idx]
    X_test_sel = X_test[:, top_idx]

    # Scaling
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_sel)
    X_test_sc = scaler.transform(X_test_sel)

    # PCA
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_sc)
    X_test_pca = pca.transform(X_test_sc)

    models = {
        "Logistic Regression": LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }

    results = {}
    best_model, best_acc, best_name = None, 0, ""

    for name, clf in models.items():
        clf.fit(X_train_pca, y_train)
        preds = clf.predict(X_test_pca)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec  = recall_score(y_test, preds, average="macro", zero_division=0)
        f1   = f1_score(y_test, preds, average="macro", zero_division=0)
        results[name] = {"accuracy": round(acc*100,1), "precision": round(prec*100,1),
                         "recall": round(rec*100,1), "f1": round(f1*100,1)}
        if acc > best_acc:
            best_acc, best_model, best_name = acc, clf, name

    pipeline = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "pca": pca,
        "le": le,
        "top_idx": top_idx,
        "symptoms": SYMPTOMS,
        "results": results,
    }
    with open(os.path.join(MODEL_PATH, "pipeline.pkl"), "wb") as f:
        pickle.dump(pipeline, f)
    return results, best_name


def _load_pipeline():
    pkl_path = os.path.join(MODEL_PATH, "pipeline.pkl")
    if not os.path.exists(pkl_path):
        train_models()
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def predict_disease(symptom_list, age, bmi, temperature):
    """
    Returns: {disease, confidence, risk_score, risk_level, top3}
    """
    p = _load_pipeline()
    vec = np.zeros(len(SYMPTOMS))
    for s in symptom_list:
        if s in SYMPTOMS:
            vec[SYMPTOMS.index(s)] = 1

    vec_sel = vec[p["top_idx"]].reshape(1, -1)
    vec_sc  = p["scaler"].transform(vec_sel)
    vec_pca = p["pca"].transform(vec_sc)

    probs  = p["model"].predict_proba(vec_pca)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]
    top3 = [(p["le"].classes_[i], round(probs[i]*100, 1)) for i in top3_idx]

    pred_class = p["le"].classes_[np.argmax(probs)]
    confidence = round(probs.max() * 100, 1)

    # Risk scoring
    r_base = min(len(symptom_list) / 10, 0.5)
    r_age  = 0.1 if age > 60 else (0.05 if age < 12 else 0)
    r_bmi  = 0.1 if bmi > 30 or bmi < 18.5 else 0
    r_temp = 0.15 if temperature >= 39 else (0.05 if temperature >= 37.5 else 0)
    risk   = min(r_base + r_age + r_bmi + r_temp, 1.0)

    if risk < 0.4:
        risk_level = "Low"
    elif risk < 0.7:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "disease": pred_class,
        "confidence": confidence,
        "risk_score": round(risk, 2),
        "risk_level": risk_level,
        "top3": top3,
        "model_used": p["model_name"],
    }


def get_medicine(disease):
    return MEDICINE_DB.get(disease, DEFAULT_MEDICINE)


def get_diet(disease):
    return DIET_DB.get(disease, DEFAULT_DIET)


def get_routine(disease, age, bmi):
    r = ROUTINE_DB.get(disease, DEFAULT_ROUTINE).copy()
    if age > 60:
        r["exercise"] = "15–20 min gentle walking or chair yoga"
    if bmi > 30:
        r["extra"] = r.get("extra", "") + " Include weight management plan."
    return r


def get_model_metrics():
    p = _load_pipeline()
    return p.get("results", {}), p.get("model_name", "")


def get_symptoms_list():
    return SYMPTOMS

import json
import numpy as np
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from .ml_engine import (
    predict_disease, get_medicine, get_diet, get_routine,
    get_model_metrics, get_symptoms_list, train_models
)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

try:
    get_model_metrics()
except Exception:
    train_models()


def index(request):
    return render(request, "health/index.html", {"symptoms": get_symptoms_list()})


@csrf_exempt
def predict(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    try:
        data = json.loads(request.body)
        symptoms    = data.get("symptoms", [])
        age         = float(data.get("age", 30))
        bmi         = float(data.get("bmi", 22))
        temperature = float(data.get("temperature", 37.0))

        if not symptoms:
            return JsonResponse({"error": "Please select at least one symptom."}, status=400)

        result  = predict_disease(symptoms, age, bmi, temperature)
        disease = result["disease"]

        # Sanitise numpy types for JSON
        result["confidence"]  = float(result["confidence"])
        result["risk_score"]  = float(result["risk_score"])
        result["top3"]        = [(str(d), float(p)) for d, p in result["top3"]]

        payload = {
            "prediction": result,
            "medicine":   get_medicine(disease),
            "diet":       get_diet(disease),
            "routine":    get_routine(disease, age, bmi),
        }
        return JsonResponse(payload)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)


def analytics(request):
    metrics, best_model = get_model_metrics()
    return render(request, "health/analytics.html", {
        "metrics":    metrics,
        "best_model": best_model,
    })


def about(request):
    return render(request, "health/about.html")
# Note: In production use DRF or proper CSRF handling

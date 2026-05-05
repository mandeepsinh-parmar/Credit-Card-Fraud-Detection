"""
Credit Card Fraud Detection - Flask Backend API
Serves trained models and analytics for the web dashboard
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import json
import os

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# Load models and artifacts
MODEL_DIR = 'models'
OUTPUT_DIR = 'output'

print("Loading models and data...")
best_model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
le_category = joblib.load(os.path.join(MODEL_DIR, 'le_category.pkl'))
le_gender = joblib.load(os.path.join(MODEL_DIR, 'le_gender.pkl'))
iso_forest = joblib.load(os.path.join(MODEL_DIR, 'isolation_forest.pkl'))

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'r') as f:
    results = json.load(f)

print("All models loaded successfully!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/results')
def get_results():
    return jsonify(results)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        amt = float(data['amt'])
        category = data['category']
        gender = data['gender']
        city_pop = int(data.get('city_pop', 50000))
        hour = int(data.get('hour', 12))
        day_of_week = int(data.get('day_of_week', 3))
        month = int(data.get('month', 6))
        distance = float(data.get('distance', 0.5))
        age = int(data.get('age', 35))

        cat_enc = le_category.transform([category])[0]
        gen_enc = le_gender.transform([gender])[0]

        features = np.array([[amt, cat_enc, gen_enc, city_pop, hour,
                              day_of_week, month, distance, age]])
        features_scaled = scaler.transform(features)

        prediction = int(best_model.predict(features_scaled)[0])
        probability = float(best_model.predict_proba(features_scaled)[0][1])

        # Isolation Forest check
        iso_pred = int(iso_forest.predict(features_scaled)[0])
        iso_anomaly = iso_pred == -1

        return jsonify({
            'prediction': prediction,
            'probability': round(probability * 100, 2),
            'is_fraud': bool(prediction == 1),
            'isolation_forest_anomaly': iso_anomaly,
            'risk_level': 'HIGH' if probability > 0.7 else 'MEDIUM' if probability > 0.3 else 'LOW'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/output/<path:filename>')
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

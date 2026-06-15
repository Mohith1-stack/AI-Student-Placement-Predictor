import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
model_metadata = {}

def load_assets():
    global model, scaler, model_metadata
    try:
        if os.path.exists("model/placement_model.pkl"):
            model = joblib.load("model/placement_model.pkl")
            print("Loaded placement_model.pkl successfully.")
        else:
            print("Warning: placement_model.pkl not found!")
            
        if os.path.exists("model/scaler.pkl"):
            scaler = joblib.load("model/scaler.pkl")
            print("Loaded scaler.pkl successfully.")
        else:
            print("Warning: scaler.pkl not found!")

        if os.path.exists("model/model_metadata.json"):
            with open("model/model_metadata.json", "r") as f:
                model_metadata = json.load(f)
            print("Loaded model_metadata.json successfully.")
        else:
            print("Warning: model_metadata.json not found!")
    except Exception as e:
        print(f"Error loading assets: {e}")

# Load model assets at startup
load_assets()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/metadata", methods=["GET"])
def get_metadata():
    # Reload metadata if empty, just in case
    global model_metadata
    if not model_metadata and os.path.exists("model/model_metadata.json"):
        with open("model/model_metadata.json", "r") as f:
            model_metadata = json.load(f)
    return jsonify(model_metadata)

@app.route("/predict", methods=["POST"])
def predict():
    global model, scaler
    if model is None or scaler is None:
        # Try loading assets again
        load_assets()
        if model is None or scaler is None:
            return jsonify({"error": "Model or Scaler not loaded on server. Please train the model first."}), 500
            
    try:
        data = request.get_json(silent=True)
        if not data:
            data = request.form.to_dict()
            
        if not data:
            return jsonify({"error": "No input data provided"}), 400
            
        # Parse and validate inputs
        try:
            iq = float(data.get("IQ", 100))
            prev_sem = float(data.get("Prev_Sem_Result", 7.0))
            cgpa = float(data.get("CGPA", 7.0))
            academic_perf = float(data.get("Academic_Performance", 5))
            
            # Map internship experience (accepts Yes/No or 1/0)
            internship_val = data.get("Internship_Experience", "No")
            if str(internship_val).strip().lower() in ["yes", "1", "true"]:
                internship = 1
            else:
                internship = 0
                
            extra_curr = float(data.get("Extra_Curricular_Score", 5))
            comm_skills = float(data.get("Communication_Skills", 5))
            projects = float(data.get("Projects_Completed", 0))
        except (ValueError, TypeError) as e:
            return jsonify({"error": f"Invalid input format: {str(e)}"}), 400

        # Features DataFrame in the exact order:
        feature_names = [
            'IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 
            'Internship_Experience', 'Extra_Curricular_Score', 
            'Communication_Skills', 'Projects_Completed'
        ]
        
        features_df = pd.DataFrame([[
            iq, prev_sem, cgpa, academic_perf, internship, extra_curr, comm_skills, projects
        ]], columns=feature_names)

        # Scale features
        features_scaled = scaler.transform(features_df)

        # Make prediction
        pred = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0][1] * 100 # Probability of class 1 (Placed)

        prediction_label = "Likely to be Placed" if pred == 1 else "Placement Unlikely"

        # Generate AI suggestions dynamically
        suggestions = []
        
        if cgpa < 7.5:
            suggestions.append("🚀 **Improve Academic Standings**: Focus on boosting your CGPA above 8.0. Top employers use a CGPA of 7.5 or 8.0 as a hard cutoff.")
        
        if prev_sem < 7.0:
            suggestions.append("📈 **Stabilize Semester Performance**: Work on improving your semester average grade to showcase academic growth and consistency.")
            
        if projects < 3:
            suggestions.append("💻 **Build Projects**: Complete at least 2 more software or engineering projects. Focus on building and deploying full-stack web apps or ML models.")
            
        if internship == 0:
            suggestions.append("💼 **Secure Internship Experience**: Apply to internships or open-source programs (like GSoC). Even a 2-month summer internship dramatically boosts interview callback rates.")
            
        if comm_skills < 7:
            suggestions.append("🗣️ **Enhance Communication Skills**: Practice explanation of your code and algorithms. Mock technical and HR interviews with peers will help build confidence.")
            
        if extra_curr < 5:
            suggestions.append("🎭 **Extra-Curricular Activities**: Join tech clubs, student chapters, or participate in hackathons. These highlight critical soft skills like teamwork and leadership.")
            
        if iq < 110:
            suggestions.append("🧠 **Strengthen Aptitude**: Practice logical reasoning, data interpretation, and quantitative aptitude daily, as these are primary screeners in hiring rounds.")
            
        if academic_perf < 6:
            suggestions.append("📚 **Strengthen Core CS Subjects**: Revise fundamental concepts in Data Structures, Algorithms, DBMS, and Operating Systems.")

        if not suggestions:
            suggestions.append("⭐ **Profile is Strong**: Your scores are highly competitive! Keep practicing advanced DSA problems and focus on behavioral questions/resume refinement.")

        # Explainable AI: Fetch global feature importances
        # We can also scale them locally or present the global ones
        global_importance = model_metadata.get("feature_importance", {})
        if not global_importance:
            # Fallback if metadata not loaded
            importances = model.feature_importances_
            feature_names = ['IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 'Internship_Experience', 'Extra_Curricular_Score', 'Communication_Skills', 'Projects_Completed']
            global_importance = {name: float(imp) for name, imp in zip(feature_names, importances)}
            global_importance = dict(sorted(global_importance.items(), key=lambda x: x[1], reverse=True))

        return jsonify({
            "prediction": prediction_label,
            "probability": round(prob, 2),
            "suggestions": suggestions,
            "feature_importance": global_importance,
            "student_stats": {
                "IQ": iq,
                "Prev_Sem_Result": prev_sem,
                "CGPA": cgpa,
                "Academic_Performance": academic_perf,
                "Internship_Experience": "Yes" if internship == 1 else "No",
                "Extra_Curricular_Score": extra_curr,
                "Communication_Skills": comm_skills,
                "Projects_Completed": int(projects)
            }
        })
    except Exception as e:
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)

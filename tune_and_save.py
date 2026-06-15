import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

def run_tuning():
    print("Loading dataset...")
    df = pd.read_csv("dataset/college_student_placement_dataset.csv")
    
    # 1. Clean dataset
    if "College_ID" in df.columns:
        df = df.drop("College_ID", axis=1)
        print("Dropped College_ID column.")

    # 2. Encode categorical values manually for predictability
    # 'No' -> 0, 'Yes' -> 1
    mapping = {'No': 0, 'Yes': 1}
    df['Internship_Experience'] = df['Internship_Experience'].map(mapping)
    df['Placement'] = df['Placement'].map(mapping)
    
    # Separate Features and Target
    X = df.drop("Placement", axis=1)
    y = df["Placement"]
    feature_names = X.columns.tolist()
    print(f"Features: {feature_names}")

    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Split sizes - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # 4. Standard Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ensure model folder exists
    os.makedirs("model", exist_ok=True)
    
    # Save scaler
    joblib.dump(scaler, "model/scaler.pkl")
    print("Saved scaler.pkl.")

    # 5. Hyperparameter Tuning using GridSearchCV on Random Forest
    print("\nRunning GridSearchCV on Random Forest Classifier...")
    rf_base = RandomForestClassifier(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [8, 12, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train_scaled, y_train)
    
    best_rf = grid_search.best_estimator_
    best_params = grid_search.best_params_
    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")

    # Evaluate best RF model on test set
    y_pred_rf = best_rf.predict(X_test_scaled)
    y_prob_rf = best_rf.predict_proba(X_test_scaled)[:, 1]
    
    rf_metrics = {
        "accuracy": accuracy_score(y_test, y_pred_rf),
        "precision": precision_score(y_test, y_pred_rf),
        "recall": recall_score(y_test, y_pred_rf),
        "f1": f1_score(y_test, y_pred_rf),
        "roc_auc": roc_auc_score(y_test, y_prob_rf)
    }
    
    print("\nRandom Forest (Optimized) Test Performance:")
    for metric, value in rf_metrics.items():
        print(f"  {metric.capitalize()}: {value:.4f}")

    # Save best model
    joblib.dump(best_rf, "model/placement_model.pkl")
    print("Saved placement_model.pkl.")

    # 6. Train comparative models for comparison dashboard
    print("\nTraining comparative models...")
    
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=42)
    }
    
    model_accuracies = {
        "Random Forest (Optimized)": rf_metrics["accuracy"]
    }
    
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        model_accuracies[name] = acc
        print(f"  {name} Accuracy: {acc:.4f}")

    # 7. Generate curves and importance for export
    # Feature Importance
    importances = best_rf.feature_importances_
    feature_importance_dict = {
        feature: float(imp) for feature, imp in zip(feature_names, importances)
    }
    # Sort by importance descending
    sorted_importance = dict(sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True))

    # Confusion Matrix for Best Model
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_rf).ravel()
    cm_dict = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    # ROC Curve coordinates for plotting
    fpr, tpr, _ = roc_curve(y_test, y_prob_rf)
    # Downsample ROC coordinates slightly for lighter metadata file (e.g. 50 points)
    indices = np.linspace(0, len(fpr) - 1, min(50, len(fpr)), dtype=int)
    roc_points = [
        {"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in indices
    ]
    # Ensure final point is 1.0, 1.0
    if len(roc_points) > 0 and (roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0):
        roc_points.append({"fpr": 1.0, "tpr": 1.0})

    # Save metadata
    metadata = {
        "best_params": best_params,
        "rf_metrics": {k: float(v) for k, v in rf_metrics.items()},
        "model_accuracies": {k: float(v) for k, v in model_accuracies.items()},
        "confusion_matrix": cm_dict,
        "feature_importance": sorted_importance,
        "roc_points": roc_points,
        "classification_report": classification_report(y_test, y_pred_rf, output_dict=True)
    }

    with open("model/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print("Saved model_metadata.json.")

if __name__ == "__main__":
    run_tuning()

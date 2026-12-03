"""Model training, evaluation, and prediction functions."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_FILE = Path(__file__).with_name("dataset.csv")
FEATURES = ["study_hours_per_day", "attendance_percentage", "previous_exam_marks"]
TARGET = "performance"
LABELS = ["Good", "Needs Improvement"]

def train_and_evaluate():
    data = pd.read_csv(DATA_FILE)
    required = FEATURES + [TARGET]
    if any(c not in data.columns for c in required):
        raise ValueError(f"Dataset must contain columns: {required}")
    if data[required].isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "report": classification_report(y_test, predicted, zero_division=0),
        "matrix": confusion_matrix(y_test, predicted, labels=LABELS),
        "train_size": len(y_train), "test_size": len(y_test)
    }
    return model, metrics

def predict(model, hours, attendance, marks):
    if not 0 <= hours <= 24:
        raise ValueError("Study hours must be between 0 and 24.")
    if not 0 <= attendance <= 100:
        raise ValueError("Attendance must be between 0 and 100.")
    if not 0 <= marks <= 100:
        raise ValueError("Previous marks must be between 0 and 100.")
    sample = pd.DataFrame([{
        "study_hours_per_day": hours,
        "attendance_percentage": attendance,
        "previous_exam_marks": marks
    }])
    label = model.predict(sample)[0]
    probability = float(max(model.predict_proba(sample)[0]))
    return label, probability

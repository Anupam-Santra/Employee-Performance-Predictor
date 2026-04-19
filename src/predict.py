"""
predict.py
----------
Loads the trained model and predicts performance for new employee records.
Demonstrates the full HR prediction pipeline.
"""

import pandas as pd
import numpy as np
import joblib
import os

def predict_employees(employees_data=None):
    """
    Predict performance for one or more employee records.
    
    Parameters:
        employees_data: list of dicts with employee features
                        If None, uses built-in demo employees.
    Returns:
        DataFrame with predictions and confidence scores
    """
    # ── Load saved model artifacts ─────────────────────────────────────────────
    model         = joblib.load('models/best_model.pkl')
    feature_names = joblib.load('models/feature_names.pkl')

    print("✅  Model loaded successfully")
    print(f"    Expected features: {feature_names}\n")

    # ── Demo employees (if none provided) ─────────────────────────────────────
    if employees_data is None:
        employees_data = [
            {
                # High-performer profile
                'age': 32, 'years_experience': 8, 'monthly_salary': 95000,
                'training_hours': 75, 'projects_completed': 22,
                'satisfaction_score': 4.5, 'avg_working_hours': 48,
                'promotions': 3, 'absenteeism_days': 2,
                'team_size': 8, 'num_certifications': 4,
                'last_appraisal_score': 4.7,
                'gender_encoded': 1, 'department_encoded': 0,
                'education_encoded': 1, 'job_level_encoded': 2
            },
            {
                # Low-performer profile
                'age': 45, 'years_experience': 12, 'monthly_salary': 55000,
                'training_hours': 10, 'projects_completed': 5,
                'satisfaction_score': 2.1, 'avg_working_hours': 38,
                'promotions': 0, 'absenteeism_days': 15,
                'team_size': 12, 'num_certifications': 0,
                'last_appraisal_score': 2.3,
                'gender_encoded': 0, 'department_encoded': 3,
                'education_encoded': 0, 'job_level_encoded': 0
            },
            {
                # Average / borderline profile
                'age': 28, 'years_experience': 4, 'monthly_salary': 70000,
                'training_hours': 40, 'projects_completed': 12,
                'satisfaction_score': 3.5, 'avg_working_hours': 44,
                'promotions': 1, 'absenteeism_days': 7,
                'team_size': 6, 'num_certifications': 2,
                'last_appraisal_score': 3.6,
                'gender_encoded': 1, 'department_encoded': 2,
                'education_encoded': 2, 'job_level_encoded': 1
            },
        ]

    # ── Build DataFrame ────────────────────────────────────────────────────────
    df_input = pd.DataFrame(employees_data)

    # Ensure column order matches training
    df_input = df_input[feature_names]

    # ── Predict ────────────────────────────────────────────────────────────────
    preds  = model.predict(df_input)
    probas = model.predict_proba(df_input)

    # ── Build results ──────────────────────────────────────────────────────────
    results = []
    print("="*60)
    print("  EMPLOYEE PERFORMANCE PREDICTION RESULTS")
    print("="*60)

    for i, (pred, proba) in enumerate(zip(preds, probas)):
        label      = "🌟 HIGH PERFORMER" if pred == 1 else "⚠️  LOW PERFORMER"
        confidence = proba[pred] * 100
        results.append({
            'Employee': f'EMP-{i+1}',
            'Prediction': 'High Performer' if pred == 1 else 'Low Performer',
            'Confidence (%)': round(confidence, 2),
            'Prob_Low (%)': round(proba[0] * 100, 2),
            'Prob_High (%)': round(proba[1] * 100, 2),
        })
        print(f"\n  Employee #{i+1}")
        print(f"  Result     : {label}")
        print(f"  Confidence : {confidence:.1f}%")
        print(f"  P(Low)     : {proba[0]*100:.1f}%  |  P(High): {proba[1]*100:.1f}%")

    print("\n" + "="*60)

    results_df = pd.DataFrame(results)
    os.makedirs('outputs', exist_ok=True)
    results_df.to_csv('outputs/predictions.csv', index=False)
    print("\n✅  Predictions saved to outputs/predictions.csv")
    return results_df


if __name__ == '__main__':
    df = predict_employees()
    print(f"\n{df.to_string(index=False)}")

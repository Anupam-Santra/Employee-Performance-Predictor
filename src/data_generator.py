"""
data_generator.py
-----------------
Generates a realistic synthetic HR dataset with 1000 employee records.
Saves the dataset to data/employee_data.csv
"""

import pandas as pd
import numpy as np
import os

# Reproducibility
np.random.seed(42)
n = 1000

# ── Column definitions ─────────────────────────────────────────────────────────
departments  = ['Engineering', 'Sales', 'HR', 'Marketing', 'Finance']
education    = ['Bachelor', 'Master', 'PhD', 'Diploma']
gender       = ['Male', 'Female']
job_levels   = ['Junior', 'Mid', 'Senior', 'Lead', 'Manager']

# ── Raw features ───────────────────────────────────────────────────────────────
df = pd.DataFrame({
    'employee_id':          range(1001, 1001 + n),
    'age':                  np.random.randint(22, 58, n),
    'gender':               np.random.choice(gender, n),
    'department':           np.random.choice(departments, n),
    'education':            np.random.choice(education, n),
    'job_level':            np.random.choice(job_levels, n),
    'years_experience':     np.random.randint(0, 30, n),
    'monthly_salary':       np.random.randint(30000, 150000, n),
    'training_hours':       np.random.randint(0, 100, n),
    'projects_completed':   np.random.randint(1, 30, n),
    'satisfaction_score':   np.round(np.random.uniform(1.0, 5.0, n), 1),
    'avg_working_hours':    np.random.randint(35, 65, n),
    'promotions':           np.random.randint(0, 5, n),
    'absenteeism_days':     np.random.randint(0, 20, n),
    'team_size':            np.random.randint(2, 20, n),
    'num_certifications':   np.random.randint(0, 6, n),
    'last_appraisal_score': np.round(np.random.uniform(1.0, 5.0, n), 1),
})

# ── Derived performance score (business logic) ─────────────────────────────────
# High performers tend to: do more training, complete more projects,
# have high satisfaction, fewer absences, and good appraisal scores.
score = (
    df['training_hours']       * 0.30 +
    df['projects_completed']   * 0.40 +
    df['satisfaction_score']   * 5.00 +
    df['promotions']           * 3.00 +
    df['num_certifications']   * 2.00 +
    df['last_appraisal_score'] * 4.00 -
    df['absenteeism_days']     * 0.80
)

# Binary label: 1 = High Performer, 0 = Low Performer (median split)
df['performance'] = (score > score.median()).astype(int)

# ── Save ───────────────────────────────────────────────────────────────────────
os.makedirs('data', exist_ok=True)
df.to_csv('data/employee_data.csv', index=False)

print(f"✅  Dataset created  →  shape: {df.shape}")
print(f"\nPerformance distribution:\n{df['performance'].value_counts()}")
print(f"\nFirst 5 rows:\n{df.head()}")

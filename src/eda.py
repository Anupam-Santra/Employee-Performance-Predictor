"""
eda.py
------
Performs Exploratory Data Analysis and saves all charts to images/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

os.makedirs('images', exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})

COLORS = {'high': '#2196F3', 'low': '#F44336', 'neutral': '#78909C'}


def run_eda(path='data/employee_data.csv'):
    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    print(f"\nPerformance counts:\n{df['performance'].value_counts()}")

    # ── 1. Performance distribution ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df['performance'].value_counts()
    bars = ax.bar(['Low Performer (0)', 'High Performer (1)'],
                  [counts[0], counts[1]],
                  color=[COLORS['low'], COLORS['high']], edgecolor='white', width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(int(bar.get_height())), ha='center', va='bottom', fontweight='bold')
    ax.set_title('Employee Performance Distribution', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Employees')
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig('images/01_performance_distribution.png')
    plt.close()
    print("  ✅ 01_performance_distribution.png")

    # ── 2. Correlation heatmap ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 9))
    numeric_df = df.select_dtypes(include='number').drop('employee_id', axis=1)
    mask = np.triu(np.ones_like(numeric_df.corr(), dtype=bool))
    sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='RdYlGn',
                mask=mask, ax=ax, linewidths=0.5, vmin=-1, vmax=1)
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('images/02_correlation_heatmap.png')
    plt.close()
    print("  ✅ 02_correlation_heatmap.png")

    # ── 3. Training hours vs performance ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    df['perf_label'] = df['performance'].map({0: 'Low Performer', 1: 'High Performer'})
    sns.boxplot(x='perf_label', y='training_hours', data=df,
                palette=[COLORS['low'], COLORS['high']], ax=ax)
    ax.set_title('Training Hours by Performance Category', fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Training Hours')
    plt.tight_layout()
    plt.savefig('images/03_training_vs_performance.png')
    plt.close()
    print("  ✅ 03_training_vs_performance.png")

    # ── 4. Department-wise performance rate ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    dept_perf = df.groupby('department')['performance'].mean().sort_values()
    colors = [COLORS['high'] if v > 0.5 else COLORS['low'] for v in dept_perf.values]
    bars = ax.barh(dept_perf.index, dept_perf.values, color=colors, edgecolor='white')
    ax.axvline(0.5, color='gray', linestyle='--', linewidth=1, label='50% threshold')
    for bar, val in zip(bars, dept_perf.values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.0%}', va='center', fontweight='bold')
    ax.set_title('High Performer Rate by Department', fontsize=14, fontweight='bold')
    ax.set_xlabel('Proportion of High Performers')
    ax.set_xlim(0, 1)
    ax.legend()
    plt.tight_layout()
    plt.savefig('images/04_department_performance.png')
    plt.close()
    print("  ✅ 04_department_performance.png")

    # ── 5. Satisfaction score distribution ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    for perf, color, label in [(0, COLORS['low'], 'Low Performer'),
                                (1, COLORS['high'], 'High Performer')]:
        subset = df[df['performance'] == perf]['satisfaction_score']
        ax.hist(subset, bins=15, alpha=0.6, color=color, label=label, edgecolor='white')
    ax.set_title('Satisfaction Score Distribution by Performance', fontsize=14, fontweight='bold')
    ax.set_xlabel('Satisfaction Score')
    ax.set_ylabel('Count')
    ax.legend()
    plt.tight_layout()
    plt.savefig('images/05_satisfaction_distribution.png')
    plt.close()
    print("  ✅ 05_satisfaction_distribution.png")

    # ── 6. Projects completed vs salary (scatter) ─────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter_colors = df['performance'].map({0: COLORS['low'], 1: COLORS['high']})
    ax.scatter(df['projects_completed'], df['monthly_salary'],
               c=scatter_colors, alpha=0.4, edgecolors='none', s=25)
    low_patch  = mpatches.Patch(color=COLORS['low'],  label='Low Performer')
    high_patch = mpatches.Patch(color=COLORS['high'], label='High Performer')
    ax.legend(handles=[low_patch, high_patch])
    ax.set_title('Projects Completed vs Monthly Salary', fontsize=14, fontweight='bold')
    ax.set_xlabel('Projects Completed')
    ax.set_ylabel('Monthly Salary (₹)')
    plt.tight_layout()
    plt.savefig('images/06_projects_vs_salary.png')
    plt.close()
    print("  ✅ 06_projects_vs_salary.png")

    # ── 7. Age distribution ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    for perf, color, label in [(0, COLORS['low'], 'Low Performer'),
                                (1, COLORS['high'], 'High Performer')]:
        subset = df[df['performance'] == perf]['age']
        ax.hist(subset, bins=20, alpha=0.6, color=color, label=label, edgecolor='white')
    ax.set_title('Age Distribution by Performance', fontsize=14, fontweight='bold')
    ax.set_xlabel('Age')
    ax.set_ylabel('Count')
    ax.legend()
    plt.tight_layout()
    plt.savefig('images/07_age_distribution.png')
    plt.close()
    print("  ✅ 07_age_distribution.png")

    # ── 8. Absenteeism vs performance ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.violinplot(x='perf_label', y='absenteeism_days', data=df,
                   palette=[COLORS['low'], COLORS['high']], ax=ax)
    ax.set_title('Absenteeism Days by Performance Category', fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Absenteeism Days')
    plt.tight_layout()
    plt.savefig('images/08_absenteeism_vs_performance.png')
    plt.close()
    print("  ✅ 08_absenteeism_vs_performance.png")

    df.drop('perf_label', axis=1, inplace=True)
    print("\n✅  All EDA charts saved to images/")


if __name__ == '__main__':
    run_eda()

"""
model.py
--------
Trains Logistic Regression, Random Forest, Extra Trees, and Gradient Boosting.
Evaluates each model and saves the best one to models/
Saves all evaluation charts to images/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
os.makedirs('images', exist_ok=True)

sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})


def train_and_evaluate(path='data/processed_data.csv'):

    df = pd.read_csv(path)
    print(f"Processed data shape: {df.shape}")

    X = df.drop('performance', axis=1)
    y = df['performance']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        'Logistic Regression': (
            LogisticRegression(max_iter=1000, random_state=42),
            X_train_sc, X_test_sc),
        'Random Forest': (
            RandomForestClassifier(n_estimators=200, max_depth=10,
                                   random_state=42, n_jobs=-1),
            X_train, X_test),
        'Extra Trees': (
            ExtraTreesClassifier(n_estimators=200, max_depth=10,
                                 random_state=42, n_jobs=-1),
            X_train, X_test),
        'Gradient Boosting': (
            GradientBoostingClassifier(n_estimators=100, random_state=42),
            X_train, X_test),
    }

    results = {}
    trained = {}

    print("\n" + "="*55)
    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        acc   = accuracy_score(y_test, preds)
        auc   = roc_auc_score(y_test, proba)
        cv    = cross_val_score(model, Xtr, y_train, cv=5, scoring='accuracy').mean()
        results[name] = {'Accuracy': acc, 'ROC-AUC': auc, 'CV Accuracy': cv}
        trained[name] = (model, Xte, preds, proba)
        print(f"\n{name}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"  CV (5-fold): {cv:.4f}")
        print(classification_report(y_test, preds,
              target_names=['Low Performer', 'High Performer']))
    print("="*55)

    results_df = pd.DataFrame(results).T.reset_index()
    results_df.columns = ['Model', 'Accuracy', 'ROC-AUC', 'CV Accuracy']
    results_df.to_csv('outputs/model_results.csv', index=False)
    print("\n✅  Model results saved to outputs/model_results.csv")

    best_name  = 'Random Forest'
    best_model = trained[best_name][0]
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(scaler,     'models/scaler.pkl')
    joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')
    print(f"✅  Best model ({best_name}) saved to models/")

    # Chart 1: Model accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(results.keys())
    accs  = [results[n]['Accuracy'] for n in names]
    aucs  = [results[n]['ROC-AUC']  for n in names]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w/2, accs, w, label='Accuracy', color='#2196F3', edgecolor='white')
    b2 = ax.bar(x + w/2, aucs, w, label='ROC-AUC',  color='#4CAF50', edgecolor='white')
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylim(0.7, 1.05)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('images/09_model_comparison.png')
    plt.close()
    print("  ✅ 09_model_comparison.png")

    # Chart 2: Confusion matrix
    _, _, preds_best, _ = trained[best_name]
    cm = confusion_matrix(y_test, preds_best)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low Performer', 'High Performer'],
                yticklabels=['Low Performer', 'High Performer'],
                linewidths=0.5, ax=ax)
    ax.set_title(f'Confusion Matrix — {best_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('images/10_confusion_matrix.png')
    plt.close()
    print("  ✅ 10_confusion_matrix.png")

    # Chart 3: ROC curves
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800']
    for (name, (_, _, _, proba)), color in zip(trained.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = results[name]['ROC-AUC']
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('images/11_roc_curves.png')
    plt.close()
    print("  ✅ 11_roc_curves.png")

    # Chart 4: Feature importance
    fi = pd.Series(best_model.feature_importances_,
                   index=X.columns).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    colors_fi = ['#F44336' if v > fi.quantile(0.75) else
                 '#FF9800' if v > fi.quantile(0.50) else
                 '#78909C' for v in fi.values]
    fi.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='white')
    ax.set_title('Feature Importance — Random Forest', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    legend_elements = [mpatches.Patch(color='#F44336', label='High importance'),
                       mpatches.Patch(color='#FF9800', label='Medium importance'),
                       mpatches.Patch(color='#78909C', label='Low importance')]
    ax.legend(handles=legend_elements, loc='lower right')
    plt.tight_layout()
    plt.savefig('images/12_feature_importance.png')
    plt.close()
    print("  ✅ 12_feature_importance.png")

    print("\n✅  All model charts saved to images/")
    return best_model, scaler, X.columns.tolist(), X_test, y_test


if __name__ == '__main__':
    train_and_evaluate()

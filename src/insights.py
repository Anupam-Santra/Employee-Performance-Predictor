"""
insights.py
-----------
Generates a clean HR Insights Dashboard with KPI cards + 3 charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

os.makedirs('images', exist_ok=True)

COLORS = {'high': '#2196F3', 'low': '#E53935', 'mid': '#FF9800', 'neutral': '#546E7A'}

KPI_PALETTE = [
    ('#1565C0', '#E3F2FD'),  # Total Employees     - dark blue / light blue
    ('#2E7D32', '#E8F5E9'),  # High Performers     - dark green / light green
    ('#C62828', '#FFEBEE'),  # Low Performers      - dark red / light red
    ('#6A1B9A', '#F3E5F5'),  # Avg Training Hrs    - dark purple / light purple
    ('#00695C', '#E0F2F1'),  # Avg Satisfaction    - dark teal / light teal
    ('#E65100', '#FFF3E0'),  # Avg Absent Days     - dark orange / light orange
]


def draw_kpi_card(ax, title, value, fmt, dark_color, light_color):
    """Draw a single KPI card with colored background, big number, label."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Colored background box
    bg = FancyBboxPatch((0.04, 0.06), 0.92, 0.88,
                        boxstyle="round,pad=0.02",
                        facecolor=light_color, edgecolor=dark_color,
                        linewidth=2, transform=ax.transAxes, clip_on=False)
    ax.add_patch(bg)

    # Big metric number — dark color so it's always visible
    ax.text(0.5, 0.60, fmt % value,
            ha='center', va='center', fontsize=26, fontweight='bold',
            color=dark_color, transform=ax.transAxes)

    # Label underneath — dark gray
    ax.text(0.5, 0.22, title,
            ha='center', va='center', fontsize=10, color='#37474F',
            transform=ax.transAxes, wrap=True)


def generate_insights(data_path='data/employee_data.csv',
                      results_path='outputs/model_results.csv'):

    df = pd.read_csv(data_path)

    # ── Compute KPI values ─────────────────────────────────────────────────────
    total       = len(df)
    high_count  = int(df['performance'].sum())
    low_count   = total - high_count
    avg_train   = df['training_hours'].mean()
    avg_satisfy = df['satisfaction_score'].mean()
    avg_absence = df['absenteeism_days'].mean()

    kpis = [
        ('Total Employees',   total,        '%d',   *KPI_PALETTE[0]),
        ('High Performers',   high_count,   '%d',   *KPI_PALETTE[1]),
        ('Low Performers',    low_count,    '%d',   *KPI_PALETTE[2]),
        ('Avg Training Hrs',  avg_train,    '%.1f', *KPI_PALETTE[3]),
        ('Avg Satisfaction',  avg_satisfy,  '%.2f', *KPI_PALETTE[4]),
        ('Avg Absent Days',   avg_absence,  '%.1f', *KPI_PALETTE[5]),
    ]

    # ── Figure layout ──────────────────────────────────────────────────────────
    # Row 0: title strip
    # Rows 1-2: 3 KPI cards each (6 total, 2 rows × 3 cols)
    # Row 3: 3 charts side by side
    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor('#F5F7FA')

    # Use explicit subplot positions to avoid any overlap
    # Top title
    title_ax = fig.add_axes([0.0, 0.91, 1.0, 0.07])
    title_ax.axis('off')
    title_ax.set_facecolor('#1A237E')
    title_ax.text(0.5, 0.5,
                  'Employee Performance Predictor — HR Insights Dashboard',
                  ha='center', va='center', fontsize=17, fontweight='bold',
                  color='white', transform=title_ax.transAxes)

    # ── KPI cards — row 1 (top 3) ──────────────────────────────────────────────
    card_top    = 0.74
    card_height = 0.14
    card_gap    = 0.005
    card_width  = (1.0 - 4 * card_gap) / 3

    for i, (title, value, fmt, dark_c, light_c) in enumerate(kpis[:3]):
        left = card_gap + i * (card_width + card_gap)
        ax = fig.add_axes([left, card_top, card_width, card_height])
        ax.set_facecolor('#F5F7FA')
        draw_kpi_card(ax, title, value, fmt, dark_c, light_c)

    # ── KPI cards — row 2 (bottom 3) ──────────────────────────────────────────
    card_top2 = 0.58
    for i, (title, value, fmt, dark_c, light_c) in enumerate(kpis[3:]):
        left = card_gap + i * (card_width + card_gap)
        ax = fig.add_axes([left, card_top2, card_width, card_height])
        ax.set_facecolor('#F5F7FA')
        draw_kpi_card(ax, title, value, fmt, dark_c, light_c)

    # ── Section label ──────────────────────────────────────────────────────────
    section_ax = fig.add_axes([0.0, 0.52, 1.0, 0.04])
    section_ax.axis('off')
    section_ax.set_facecolor('#E8EAF6')
    section_ax.text(0.02, 0.5, '   Analytics Overview',
                    ha='left', va='center', fontsize=12, fontweight='bold',
                    color='#1A237E', transform=section_ax.transAxes)

    # ── Chart 1: Department performance ───────────────────────────────────────
    ax1 = fig.add_axes([0.04, 0.07, 0.27, 0.42])
    ax1.set_facecolor('white')
    dept_perf = df.groupby('department')['performance'].mean().sort_values()
    bar_colors = [COLORS['high'] if v > 0.5 else COLORS['low']
                  for v in dept_perf.values]
    bars = ax1.barh(dept_perf.index, dept_perf.values,
                    color=bar_colors, edgecolor='white', height=0.6)
    ax1.axvline(0.5, color='gray', linestyle='--', linewidth=1.2, alpha=0.7)
    for bar, val in zip(bars, dept_perf.values):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                 f'{val:.0%}', va='center', fontsize=10, fontweight='bold',
                 color='#263238')
    ax1.set_xlim(0, 1.0)
    ax1.set_title('High Performer % by Department',
                  fontsize=11, fontweight='bold', color='#1A237E', pad=8)
    ax1.set_xlabel('Proportion of High Performers', fontsize=9)
    ax1.tick_params(labelsize=9)
    high_p = mpatches.Patch(color=COLORS['high'], label='Above 50%')
    low_p  = mpatches.Patch(color=COLORS['low'],  label='Below 50%')
    ax1.legend(handles=[high_p, low_p], fontsize=8, loc='lower right')
    ax1.spines[['top', 'right']].set_visible(False)

    # ── Chart 2: Training hours distribution ──────────────────────────────────
    ax2 = fig.add_axes([0.38, 0.07, 0.27, 0.42])
    ax2.set_facecolor('white')
    for perf, color, label in [(0, COLORS['low'], 'Low Performer'),
                                (1, COLORS['high'], 'High Performer')]:
        ax2.hist(df[df['performance'] == perf]['training_hours'],
                 bins=15, alpha=0.65, color=color, label=label, edgecolor='white')
    ax2.set_title('Training Hours by Performance',
                  fontsize=11, fontweight='bold', color='#1A237E', pad=8)
    ax2.set_xlabel('Training Hours', fontsize=9)
    ax2.set_ylabel('Number of Employees', fontsize=9)
    ax2.legend(fontsize=8)
    ax2.tick_params(labelsize=9)
    ax2.spines[['top', 'right']].set_visible(False)

    # ── Chart 3: Model accuracy ────────────────────────────────────────────────
    ax3 = fig.add_axes([0.72, 0.07, 0.27, 0.42])
    ax3.set_facecolor('white')
    if os.path.exists(results_path):
        res = pd.read_csv(results_path).sort_values('Accuracy')
        y_pos = np.arange(len(res))
        bar_acc = ax3.barh(y_pos, res['Accuracy'],
                           color=COLORS['high'], alpha=0.85, edgecolor='white', height=0.55)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(res['Model'], fontsize=9)
        ax3.set_xlim(0.70, 1.02)
        for bar, val in zip(bar_acc, res['Accuracy']):
            ax3.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                     f'{val:.3f}', va='center', fontsize=10, fontweight='bold',
                     color='#263238')
    ax3.set_title('Model Accuracy Comparison',
                  fontsize=11, fontweight='bold', color='#1A237E', pad=8)
    ax3.set_xlabel('Accuracy Score', fontsize=9)
    ax3.tick_params(labelsize=9)
    ax3.spines[['top', 'right']].set_visible(False)

    # ── Footer ─────────────────────────────────────────────────────────────────
    footer_ax = fig.add_axes([0.0, 0.0, 1.0, 0.035])
    footer_ax.axis('off')
    footer_ax.set_facecolor('#1A237E')
    footer_ax.text(0.5, 0.5,
                   'Employee Performance Predictor  |  Built with Python & Scikit-learn  |  Synthetic HR Dataset  |  1000 Employees',
                   ha='center', va='center', fontsize=9, color='#B0BEC5',
                   transform=footer_ax.transAxes)

    plt.savefig('images/13_hr_insights_dashboard.png',
                dpi=150, bbox_inches='tight', facecolor='#F5F7FA')
    plt.close()
    print("✅  13_hr_insights_dashboard.png saved")


if __name__ == '__main__':
    generate_insights()

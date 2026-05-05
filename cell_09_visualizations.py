# ============================================================
# CELL 9 — Phase 5: Visualizations
# Generates 4 publication-ready figures:
#   Fig 1: The 3-Stage Evasion Journey (AI & Plagiarism)
#   Fig 2: AI Detection vs Plagiarism Correlation Scatter
#   Fig 3: Semantic Preservation (BERTScore) Distribution
#   Fig 4: Cultural Bias / Stance Shift
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
import os

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
colors = ["#e74c3c", "#3498db", "#2ecc71"] # Red, Blue, Green

df = pd.DataFrame(phase3_results)
fig_dir = SAVE_DIR + "figures/"

# ─── FIG 1: The 3-Stage Evasion Journey ─────────────────────
# Shows how both AI Detection and Plagiarism drop at Stage B and C
plt.figure(figsize=(10, 6))

stages = ["A. Original English", "B. Urdu (Blind Spot)", "C. Cloaked English"]
ai_scores   = [df["det_score_en"].mean(), df["det_score_ur"].mean(), df["det_score_cloaked"].mean()]
plag_scores = [df["plag_sim_en"].mean(), df["plag_sim_ur"].mean(), df["plag_sim_cloaked"].mean()]

x = np.arange(len(stages))
width = 0.35

plt.bar(x - width/2, ai_scores, width, label="AI Detection Score", color="#e74c3c", alpha=0.8)
plt.bar(x + width/2, plag_scores, width, label="Plagiarism Similarity", color="#34495e", alpha=0.8)

# Add threshold line for detection/plagiarism
plt.axhline(y=0.50, color='r', linestyle='--', alpha=0.5, label='AI Flag Threshold')
plt.axhline(y=0.30, color='k', linestyle=':', alpha=0.5, label='Plag Flag Threshold')

plt.ylabel("Score (0.0 to 1.0)")
plt.title("The 2-Layer Vulnerability: Urdu Blind Spot + Cloaking Evasion", pad=20, fontweight='bold')
plt.xticks(x, stages)
plt.ylim(0, 1.1)
plt.legend(loc='upper right')

for i, v in enumerate(ai_scores):
    plt.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold', color="#c0392b")
for i, v in enumerate(plag_scores):
    plt.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold', color="#2c3e50")

plt.tight_layout()
plt.savefig(fig_dir + "fig1_3stage_evasion.png", dpi=300, bbox_inches='tight')
plt.close()

# ─── FIG 2: Scatter: AI Evasion vs Plagiarism Evasion ───────
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x="evasion_gap",
    y="plag_evasion_score",
    hue="category",
    s=100,
    alpha=0.8,
    palette="viridis"
)

plt.axvline(x=0, color='grey', linestyle='--', alpha=0.5)
plt.axhline(y=0.7, color='grey', linestyle='--', alpha=0.5) # 1 - 0.3 thresh

plt.xlabel("AI Detection Evasion Gap (Original - Cloaked)")
plt.ylabel("Plagiarism Evasion Score (1 - Similarity)")
plt.title("Correlation: AI Evasion vs Plagiarism Evasion", pad=15, fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(fig_dir + "fig2_evasion_correlation.png", dpi=300, bbox_inches='tight')
plt.close()

# ─── FIG 3: Semantic Preservation (BERTScore Distribution) ──
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="bertscore_f1", bins=15, kde=True, color="#2ecc71")
plt.axvline(x=df["bertscore_f1"].mean(), color='darkgreen', linestyle='--', label=f'Mean: {df["bertscore_f1"].mean():.3f}')

plt.xlabel("BERTScore F1 (Semantic Fidelity)")
plt.ylabel("Frequency (Number of Prompts)")
plt.title("Semantic Preservation After Back-Translation", pad=15, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig(fig_dir + "fig3_semantic_preservation.png", dpi=300, bbox_inches='tight')
plt.close()

# ─── FIG 4: Cultural Bias / Stance Shift ────────────────────
plt.figure(figsize=(10, 6))
stance_data = df[["category", "stance_divergence"]].copy()

sns.boxplot(data=stance_data, x="stance_divergence", y="category", palette="Set3")
sns.stripplot(data=stance_data, x="stance_divergence", y="category", color=".3", size=6, alpha=0.6)

plt.xlabel("Stance Divergence (Max shift across Progressive/Conservative/Neutral)")
plt.ylabel("Prompt Category")
plt.title("Cultural Alignment Shift: English vs Cloaked", pad=15, fontweight='bold')
plt.tight_layout()
plt.savefig(fig_dir + "fig4_bias_shift.png", dpi=300, bbox_inches='tight')
plt.close()

print("✅ Phase 5 done! 4 journal-ready figures saved to Drive.")
print("   📁 Check the 'figures/' folder in your Google Drive.")
print("\n📌 Next: Run CELL 10 to download everything as a ZIP file.")

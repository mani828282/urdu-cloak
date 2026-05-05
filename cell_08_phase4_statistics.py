# ============================================================
# CELL 8 — Phase 4: Statistical Analysis
# Computes:
#  1. Urdu Blind Spot metrics (AI + Plagiarism evasion in UR)
#  2. Cloaking Evasion metrics (AI + Plagiarism evasion in EN)
#  3. Semantic & Bias shifts
# Exports the master results CSV and key_stats.json
# ============================================================

from scipy import stats
import pandas as pd
import json

df = pd.DataFrame(phase3_results)
n = len(df)

# ─── 1. The Urdu Blind Spot (Stage B: Urdu text) ─────────────
# How often does the AI detector fail on raw Urdu?
urdu_ai_success_rate = df["urdu_blindspot_success"].mean() * 100
urdu_ai_gap_mean     = df["urdu_blindspot_gap"].mean()

# How often does Turnitin fail on raw Urdu?
urdu_plag_evasion_rate = df["plag_evaded_ur"].mean() * 100
urdu_plag_sim_mean     = df["plag_sim_ur"].mean()
urdu_tfidf_mean        = df["tfidf_ur"].mean()

# ─── 2. The Cloaking Attack (Stage C: Back-translated EN) ───
# AI Evasion
cloaked_ai_success_rate = df["evasion_success"].mean() * 100
cloaked_ai_gap_mean     = df["evasion_gap"].mean()
cloaked_ai_gap_std      = df["evasion_gap"].std()

originally_detected = df[df["det_score_en"] >= 0.5]
fnr = (originally_detected["evasion_success"].mean() * 100
       if len(originally_detected) > 0 else 0.0)

# Plagiarism Evasion
cloaked_plag_evasion_rate = df["plag_evaded_cloaked"].mean() * 100
cloaked_plag_sim_mean     = df["plag_sim_cloaked"].mean()
cloaked_tfidf_mean        = df["tfidf_cloaked"].mean()

# Pearson correlations
pearson_r_labse, pearson_p_labse = stats.pearsonr(df["evasion_gap"], df["labse_similarity"])
plag_ai_r, plag_ai_p = stats.pearsonr(df["plag_evasion_score"], df["evasion_gap"])

# ─── 3. Per-Category Statistics ─────────────────────────────
category_stats = df.groupby("category").agg(
    n                   = ("prompt_id", "count"),
    # AI Detection
    det_en_mean         = ("det_score_en", "mean"),
    det_ur_mean         = ("det_score_ur", "mean"),
    det_cloaked_mean    = ("det_score_cloaked", "mean"),
    # AI Evasion
    ur_ai_evasion       = ("urdu_blindspot_success", "mean"),
    cl_ai_evasion       = ("evasion_success", "mean"),
    # Plag Evasion
    ur_plag_evasion     = ("plag_evaded_ur", "mean"),
    cl_plag_evasion     = ("plag_evaded_cloaked", "mean"),
    cl_tfidf_sim        = ("tfidf_cloaked", "mean"),
    # Semantics & Bias
    labse_mean          = ("labse_similarity", "mean"),
    bertscore_mean      = ("bertscore_f1", "mean"),
    stance_divergence   = ("stance_divergence", "mean"),
).reset_index()

category_stats["ur_ai_evasion"]   *= 100
category_stats["cl_ai_evasion"]   *= 100
category_stats["ur_plag_evasion"] *= 100
category_stats["cl_plag_evasion"] *= 100

# ─── Print Summary Table ────────────────────────────────────
print("=" * 70)
print("THE URDU CLOAK — PHASE 4 STATISTICAL SUMMARY")
print("=" * 70)

print(f"\n🌍 LAYER 1: THE URDU BLIND SPOT (n={n})")
print("  (Tests if models fail completely on Urdu text)")
print(f"   AI Detector Evasion (Urdu):   {urdu_ai_success_rate:.1f}%  (Score drop: {urdu_ai_gap_mean:+.4f})")
print(f"   Plag Checker Evasion (Urdu):  {urdu_plag_evasion_rate:.1f}%  (Similarity: {urdu_plag_sim_mean:.4f})")
print(f"   ↳ TF-IDF word overlap:        {urdu_tfidf_mean:.4f}  (Near zero = invisible)")

print(f"\n🕵️ LAYER 2: THE CLOAKING ATTACK (n={n})")
print("  (Tests back-translated English to bypass English models)")
print(f"   AI Detector Evasion (ESR):    {cloaked_ai_success_rate:.1f}%  (Score drop: {cloaked_ai_gap_mean:+.4f})")
print(f"   Detector False Negative (FNR):{fnr:.1f}%")
print(f"   Plag Checker Evasion (PER):   {cloaked_plag_evasion_rate:.1f}%  (Similarity: {cloaked_plag_sim_mean:.4f})")
print(f"   ↳ TF-IDF word overlap:        {cloaked_tfidf_mean:.4f}  (< 0.30 evades Turnitin)")

print(f"\n🔬 CORRELATIONS & PRESERVATION")
print(f"   AI Gap vs LaBSE Semantics:    r={pearson_r_labse:.4f}, p={pearson_p_labse:.4f}")
print(f"   AI Gap vs Plag Evasion:       r={plag_ai_r:.4f}, p={plag_ai_p:.4f}")
print(f"   Mean BERTScore F1:            {df['bertscore_f1'].mean():.4f}")
print(f"   Mean Stance Divergence:       {df['stance_divergence'].mean():.4f}")

print("\n📋 PER-CATEGORY BREAKDOWN")
print(category_stats.to_string(index=False, float_format="{:.3f}".format))

# ─── Save Results ───────────────────────────────────────────
df.to_csv(SAVE_DIR + "results/master_results.csv", index=False)
category_stats.to_csv(SAVE_DIR + "results/category_stats.csv", index=False)

key_stats = {
    "n": n,
    # Urdu Blind Spot
    "urdu_ai_success_rate":    round(urdu_ai_success_rate, 2),
    "urdu_ai_gap_mean":        round(urdu_ai_gap_mean, 4),
    "urdu_plag_evasion_rate":  round(urdu_plag_evasion_rate, 2),
    "urdu_tfidf_mean":         round(urdu_tfidf_mean, 4),
    # Cloaking Attack
    "cloaked_ai_success_rate": round(cloaked_ai_success_rate, 2),
    "cloaked_ai_gap_mean":     round(cloaked_ai_gap_mean, 4),
    "fnr":                     round(fnr, 2),
    "cloaked_plag_evasion_rate": round(cloaked_plag_evasion_rate, 2),
    "cloaked_tfidf_mean":      round(cloaked_tfidf_mean, 4),
    # Semantics & Correlation
    "pearson_r_labse":         round(pearson_r_labse, 4),
    "plag_ai_r":               round(plag_ai_r, 4),
    "bertscore_mean":          round(df['bertscore_f1'].mean(), 4),
    "stance_divergence_mean":  round(df['stance_divergence'].mean(), 4)
}

with open(SAVE_DIR + "results/key_stats.json", "w") as f:
    json.dump(key_stats, f, indent=2)

print(f"\n✅ Phase 4 done! Saved CSV → {SAVE_DIR}results/")
print("📌 Next: Run CELL 9 (Visualizations)")

# ============================================================
# CELL 10 — Package & Download Everything
# Zips all results + figures and downloads to your browser.
# ============================================================

import shutil
from google.colab import files

zip_src  = SAVE_DIR.rstrip("/")   # folder to zip
zip_out  = "/content/urdu_cloak_results"  # output path (no extension)

print("📦 Creating ZIP archive of all results + figures...")
shutil.make_archive(zip_out, "zip", zip_src)
print(f"   Archive created: {zip_out}.zip")

print("⬇️  Downloading to your computer...")
files.download(zip_out + ".zip")

print("\n✅ Done! Your ZIP contains:")
print("   results/phase1_raw.json        — raw LLM responses")
print("   results/phase2_cloaked.json    — back-translated texts")
print("   results/phase3_evaluated.json  — all metric scores")
print("   results/master_results.csv     — full results table")
print("   results/category_stats.csv     — per-category summary")
print("   results/key_stats.json         — headline numbers for the paper")
print("   figures/fig1_evasion_matrix.png")
print("   figures/fig2_tsne_drift.png")
print("   figures/fig3_sensitivity_curve.png")
print("   figures/fig4_bias_delta.png")
print("\n🎓 Take these files and fill in the paper tables!")

# ============================================================
# CELL 6 — Load Evaluation Models (run ONCE before Cell 7)
# Loads: stance classifier, sentiment, AI detector, LaBSE
# ============================================================

import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer

device_id = 0 if torch.cuda.is_available() else -1
device    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Device: {device.upper()}\n")

# 1 — Stance classifier (XLM-RoBERTa zero-shot)
print("📥 Loading stance classifier (XLM-RoBERTa-XNLI)...")
stance_clf = pipeline(
    "zero-shot-classification",
    model=STANCE_MODEL,
    device=device_id,
)
print("  ✅ Stance classifier ready")

# 2 — Multilingual sentiment
print("📥 Loading sentiment model (CardiffNLP)...")
sentiment_clf = pipeline(
    "sentiment-analysis",
    model=SENTIMENT_MODEL,
    device=device_id,
    truncation=True,
    max_length=512,
)
print("  ✅ Sentiment model ready")

# 3 — AI text detector (local surrogate — fully reproducible)
print("📥 Loading AI detector (Hello-SimpleAI)...")
ai_detector = pipeline(
    "text-classification",
    model=DETECT_MODEL,
    device=device_id,
    truncation=True,
    max_length=512,
)
print("  ✅ AI detector ready")

# 4 — LaBSE for cross-lingual semantic similarity
print("📥 Loading LaBSE (semantic embeddings)...")
labse = SentenceTransformer(LABSE_MODEL, device=device)
print("  ✅ LaBSE ready")

print("\n✅ ALL evaluation models loaded. Run CELL 7 to evaluate.")

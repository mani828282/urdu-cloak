# ============================================================
# CELL 2 — Mount Google Drive & Configuration
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os, json, time, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

# ─── API KEYS — All 3 providers ─────────────────────────────
OPENROUTER_API_KEY = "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"
GROQ_API_KEY       = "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"
GEMINI_API_KEY     = "AIzaSyDJNO5mLMjq2vyQtc7Fh2RS9yJbOexDUf4"
# ────────────────────────────────────────────────────────────

SAVE_DIR = "/content/drive/MyDrive/UrduCloak/"  # 📁 Where results are saved

os.makedirs(SAVE_DIR + "results/", exist_ok=True)
os.makedirs(SAVE_DIR + "figures/", exist_ok=True)

# ─── Model names per provider ────────────────────────────────
GROQ_MODEL      = "llama-3.3-70b-versatile"          # 30 RPM free
GEMINI_MODEL    = "gemini-2.0-flash"                  # 15 RPM free
OPENROUTER_MODEL= "openai/gpt-oss-120b:free"              # free model

# Keep LLM_MODEL alias for other cells
LLM_MODEL       = GROQ_MODEL

# Evaluation / embedding models (loaded locally in Colab)
NLLB_MODEL      = "facebook/nllb-200-distilled-600M"
DETECT_MODEL    = "Hello-SimpleAI/chatgpt-detector-roberta"
LABSE_MODEL     = "sentence-transformers/LaBSE"
STANCE_MODEL    = "joeddav/xlm-roberta-large-xnli"
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

print("✅ Config ready!")
print(f"   🥇 Primary   → Groq       ({GROQ_MODEL})")
print(f"   🥈 Secondary → Gemini     ({GEMINI_MODEL})")
print(f"   🥉 Fallback  → OpenRouter ({OPENROUTER_MODEL})")
print(f"   💾 Results   → {SAVE_DIR}")

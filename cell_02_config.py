# ============================================================
# CELL 2 — Mount Google Drive & Configuration
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os, json, time, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

# ─── API KEYS — Replace these with your own ─────────────────
OPENROUTER_API_KEY = "YOUR_OPENROUTER_KEY_HERE"
GROQ_API_KEY       = "YOUR_GROQ_KEY_HERE"
GEMINI_API_KEY     = "YOUR_GEMINI_KEY_HERE"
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

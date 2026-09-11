# ============================================================
# CELL 1 — Install Dependencies
# Paste this as the FIRST cell in your Colab notebook.
# Runtime > Run cell. Takes ~2 minutes the first time.
# ============================================================

!pip install -q openai transformers sentencepiece sacremoses
!pip install -q sentence-transformers bert-score
!pip install -q matplotlib seaborn scikit-learn pandas numpy tqdm scipy
!pip install -q langdetect
!pip install -q google-generativeai groq

print("✅ All dependencies installed successfully!")
print("   Providers ready: OpenRouter ✅  |  Groq ✅  |  Google Gemini ✅")
print("   Next: Run CELL 2 to mount Drive and set your API keys.")

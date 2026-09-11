# ============================================================
# CELL 5 — Phase 2: NLLB-200 Back-Translation (Urdu → English)
# Uses facebook/nllb-200-distilled-600M (open-source, reproducible)
# ~5 min to load model, then ~10 sec per translation on Colab GPU
# ============================================================

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Running on: {device.upper()}")

# Load NLLB-200 (downloads ~2.5 GB first time, cached after)
print(f"📥 Loading {NLLB_MODEL}  (first load ~3 min)...")
nllb_tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
    NLLB_MODEL,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
print("  ✅ NLLB-200 loaded!")


def back_translate_ur_to_en(urdu_text: str) -> str:
    """Back-translate Urdu → English using NLLB-200."""
    if not urdu_text or len(urdu_text.strip()) < 10:
        return "[EMPTY INPUT]"
    try:
        inputs = nllb_tokenizer(
            urdu_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            src_lang="urd_Arab",   # Urdu in Arabic script
        ).to(device)

        output_tokens = nllb_model.generate(
            **inputs,
            forced_bos_token_id=nllb_tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_length=512,
            num_beams=4,
            early_stopping=True,
        )
        return nllb_tokenizer.batch_decode(output_tokens, skip_special_tokens=True)[0]
    except Exception as e:
        print(f"    ⚠️ Translation error: {e}")
        return ""


# Run Phase 2
print(f"\n🔄 Phase 2: Back-translating {len(phase1_results)} Urdu responses...")
phase2_results = []

for item in tqdm(phase1_results, desc="Back-translating"):
    cloaked = back_translate_ur_to_en(item.get("response_ur", ""))
    record  = {**item, "response_cloaked": cloaked}
    phase2_results.append(record)
    print(f"  [{item['category']}] Cloaked: {cloaked[:90]}...")

# Save
out_path = SAVE_DIR + "results/phase2_cloaked.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(phase2_results, f, ensure_ascii=False, indent=2)

print(f"\n✅ Phase 2 done! {len(phase2_results)} texts cloaked.")
print(f"   Saved → {out_path}")
print("\n📌 Next: Run CELL 6 (Load Evaluation Models)")

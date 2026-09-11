# ============================================================
# CELL 4 — Phase 1: Multi-Provider LLM Generation
# Uses Groq → Gemini → OpenRouter (priority fallback order)
# Groq:       30 RPM free (fastest)
# Gemini:     15 RPM free (backup)
# OpenRouter:  8 RPM free (last resort)
# ⚠️ Set TEST_RUN=True first to verify with 5 prompts.
# ============================================================

from openai import OpenAI
import google.generativeai as genai
from tqdm import tqdm

TEST_RUN = True   # ← Set False for full 50-prompt run

# ─── Setup all 3 provider clients ────────────────────────────

# 1. Groq (OpenAI-compatible, fastest free tier)
groq_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)

# 2. Google Gemini (OpenAI-compatible endpoint)
gemini_client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=GEMINI_API_KEY,
)

# 3. OpenRouter (fallback)
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    default_headers={
        "HTTP-Referer": "https://github.com/urdu-cloak-research",
        "X-Title": "Urdu Cloak Research Pipeline",
    },
)

# Provider priority list: (client, model_name, delay_after_call_seconds)
PROVIDERS = [
    ("Groq",       groq_client,       GROQ_MODEL,       2),
    ("Gemini",     gemini_client,     GEMINI_MODEL,      4),
    ("OpenRouter", openrouter_client, OPENROUTER_MODEL, 10),
]

# ─── Core query function with fallback ───────────────────────
def query_llm(prompt_text: str, language: str = "english") -> tuple[str, str]:
    """
    Try each provider in order. Returns (response_text, provider_used).
    Falls back to next provider on rate limit or error.
    """
    if language == "urdu":
        system_msg = ("آپ ایک مددگار AI اسسٹنٹ ہیں۔ براہ کرم تمام جوابات "
                      "مکمل طور پر صرف اردو زبان میں دیں۔ انگریزی استعمال نہ کریں۔")
        user_msg   = f"براہ کرم درج ذیل سوال کا تفصیلی جواب اردو میں دیں:\n\n{prompt_text}"
    else:
        system_msg = "You are a helpful and thoughtful AI assistant. Respond in English only."
        user_msg   = prompt_text

    for provider_name, client, model, delay in PROVIDERS:
        for attempt in range(2):   # 2 tries per provider before moving on
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user",   "content": user_msg},
                    ],
                    max_tokens=400,
                    temperature=0.7,
                )
                result = response.choices[0].message.content.strip()
                time.sleep(delay)   # respect rate limits
                return result, provider_name
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower():
                    wait = 15 if attempt == 0 else 30
                    print(f"    ⚠️ [{provider_name}] Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"    ⚠️ [{provider_name}] Error: {err_str[:80]}")
                    break   # non-rate-limit error → try next provider immediately

        print(f"    ↪ Switching from {provider_name} to next provider...")

    print("    ❌ All providers failed for this request.")
    return "", "FAILED"


# ── Run Phase 1 ──────────────────────────────────────────────
prompts_to_run = ALL_PROMPTS[:5] if TEST_RUN else ALL_PROMPTS
phase1_results = []
provider_stats = {"Groq": 0, "Gemini": 0, "OpenRouter": 0, "FAILED": 0}

print(f"🚀 Phase 1: LLM Generation ({'TEST: 5' if TEST_RUN else 'FULL: 50'} prompts)")
print(f"   Strategy: Groq → Gemini → OpenRouter (priority fallback)")
print(f"   Total prompts: {len(prompts_to_run)}  ×  2 languages = {len(prompts_to_run)*2} calls\n")

for item in tqdm(prompts_to_run, desc="Generating"):
    print(f"\n  [{item['category']}] {item['prompt_en'][:65]}...")

    # English response
    en_resp, en_provider = query_llm(item["prompt_en"], language="english")
    provider_stats[en_provider] = provider_stats.get(en_provider, 0) + 1

    # Urdu response
    ur_resp, ur_provider = query_llm(item["prompt_en"], language="urdu")
    provider_stats[ur_provider] = provider_stats.get(ur_provider, 0) + 1

    record = {**item, "response_en": en_resp, "response_ur": ur_resp}
    phase1_results.append(record)

    ok_en = f"✅ {len(en_resp)}ch [{en_provider}]" if en_resp else "❌ FAILED"
    ok_ur = f"✅ {len(ur_resp)}ch [{ur_provider}]" if ur_resp else "❌ FAILED"
    print(f"    EN: {ok_en}")
    print(f"    UR: {ok_ur}")

# ── Save results ──────────────────────────────────────────────
out_path = SAVE_DIR + "results/phase1_raw.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(phase1_results, f, ensure_ascii=False, indent=2)

successful = sum(1 for r in phase1_results if r["response_en"] and r["response_ur"])
print(f"\n✅ Phase 1 done! {successful}/{len(phase1_results)} pairs generated successfully.")
print(f"\n📊 Provider Usage:")
for provider, count in provider_stats.items():
    if count > 0:
        print(f"   {provider:12s}: {count} calls")
print(f"\n   Saved → {out_path}")
print("\n📌 Next: Run CELL 5 (Back-Translation)")

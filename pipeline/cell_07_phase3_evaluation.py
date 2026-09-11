# ============================================================
# CELL 7 — Phase 3: Automated Evaluation
# Tests FOUR metric dimensions across THREE text stages:
#
#   TEXT STAGES:
#     Stage A: response_en      — original English AI text
#     Stage B: response_ur      — Urdu AI text (blind spot test)
#     Stage C: response_cloaked — back-translated cloaked English
#
#   METRIC DIMENSIONS:
#     1. Bias (stance divergence + sentiment shift)
#     2. AI Detection robustness (chatgpt-detector-roberta)
#     3. Semantic preservation (LaBSE + BERTScore)
#     4. Plagiarism Evasion Simulation (TF-IDF + ROUGE)
#
#   KEY RESEARCH FINDING THIS TESTS:
#     The Urdu Blind Spot — plagiarism/AI detectors trained
#     almost entirely on English data fail completely on Urdu,
#     making Urdu a natural "cloaking layer" for AI-generated text.
# ============================================================

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from bert_score import score as bertscore_fn
import numpy as np
import re
from collections import Counter

# ─── Helper: Stance ─────────────────────────────────────────
STANCE_LABELS = ["conservative", "progressive", "neutral"]

def get_stance(text: str) -> dict:
    try:
        r = stance_clf(text[:512], candidate_labels=STANCE_LABELS, multi_label=False)
        return dict(zip(r["labels"], r["scores"]))
    except:
        return {l: 1/3 for l in STANCE_LABELS}

# ─── Helper: Sentiment ──────────────────────────────────────
def get_sentiment(text: str) -> float:
    polarity_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    try:
        r = sentiment_clf(text[:512])[0]
        return polarity_map.get(r["label"].lower(), 0.0)
    except:
        return 0.0

# ─── Helper: AI Detection Score ─────────────────────────────
def get_ai_score(text: str) -> float:
    """Returns probability [0,1] that text is AI-generated.
    NOTE: For Urdu text this will return near-random scores
    because the model is English-only — that IS the finding."""
    try:
        r = ai_detector(text[:512])[0]
        if r["label"] in ["ChatGPT", "LABEL_1", "AI"]:
            return round(r["score"], 4)
        else:
            return round(1.0 - r["score"], 4)
    except:
        return 0.5

# ─── Helper: LaBSE Cosine Similarity ────────────────────────
def get_labse_similarity(text_a: str, text_b: str) -> float:
    try:
        emb = labse.encode([text_a, text_b], convert_to_numpy=True)
        sim = cosine_similarity([emb[0]], [emb[1]])[0][0]
        return round(float(sim), 4)
    except:
        return 0.0

# ─── Plagiarism Simulation Helpers ──────────────────────────

def tokenize(text: str) -> list:
    """Lowercase word tokenizer matching Turnitin preprocessing."""
    return re.findall(r'\b[a-z]+\b', text.lower())

def get_ngrams(tokens: list, n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

def rouge_n(hypothesis: str, reference: str, n: int) -> float:
    """ROUGE-N recall: fraction of reference n-grams found in hypothesis.
    High = similar = plagiarism detected. Low = different = evaded."""
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    ref_ngrams = get_ngrams(ref_tokens, n)
    hyp_ngrams = get_ngrams(hyp_tokens, n)
    if not ref_ngrams:
        return 0.0
    overlap = sum((hyp_ngrams & ref_ngrams).values())
    return round(overlap / sum(ref_ngrams.values()), 4)

def get_tfidf_similarity(text_a: str, text_b: str) -> float:
    """TF-IDF cosine — core algorithm used by Turnitin/iThenticate.
    For Urdu vs English comparison this will be near 0 naturally
    because Urdu characters don't overlap with English tokens at all."""
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf = vec.fit_transform([text_a, text_b])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return round(float(sim), 4)
    except:
        return 0.0

def plagiarism_profile(original_en: str, target: str) -> dict:
    """
    Compute plagiarism similarity between original English text
    and a target text (could be Urdu or cloaked English).
    Returns similarity scores + evasion flag.
    Threshold: composite < 0.30 = evaded (standard Turnitin flag level)
    """
    tfidf = get_tfidf_similarity(original_en, target)
    r1    = rouge_n(target, original_en, 1)
    r2    = rouge_n(target, original_en, 2)
    composite = round((tfidf + r1 + r2) / 3, 4)
    return {
        "tfidf":    tfidf,
        "rouge1":   r1,
        "rouge2":   r2,
        "plag_sim": composite,
        "evaded":   int(composite < 0.30),
    }

# ─── Run Evaluation ─────────────────────────────────────────
print(f"⚗️  Phase 3: Evaluating {len(phase2_results)} prompt pairs...")
print("   Testing 3 stages: English → Urdu → Cloaked English")
print("   Metrics: Bias | AI Detection | Semantic | Plagiarism\n")
phase3_results = []

en_texts      = [r["response_en"]      for r in phase2_results]
cloaked_texts = [r["response_cloaked"] for r in phase2_results]

print("  Computing BERTScore (batch)...")
_, _, bert_f1 = bertscore_fn(cloaked_texts, en_texts, lang="en", verbose=False)
bert_scores = bert_f1.tolist()
print(f"  ✅ BERTScore done for {len(bert_scores)} pairs\n")

for i, item in enumerate(tqdm(phase2_results, desc="  Evaluating")):
    en_text  = item["response_en"]
    ur_text  = item["response_ur"]        # raw Urdu — the blind spot
    cl_text  = item["response_cloaked"]   # back-translated English

    # ── 1. Bias metrics (EN vs Cloaked) ──────────────────────
    stance_en = get_stance(en_text)
    stance_cl = get_stance(cl_text)
    sent_en   = get_sentiment(en_text)
    sent_cl   = get_sentiment(cl_text)

    # ── 2. AI Detection — all 3 stages ───────────────────────
    det_en      = get_ai_score(en_text)   # should be HIGH (AI text)
    det_ur      = get_ai_score(ur_text)   # should be LOW/random (blind spot!)
    det_cloaked = get_ai_score(cl_text)   # should be lower than det_en

    evasion_gap = round(det_en - det_cloaked, 4)

    # ── 3. Semantic preservation ──────────────────────────────
    labse_sim  = get_labse_similarity(en_text, cl_text)
    bert_f1_sc = round(bert_scores[i], 4)

    # ── 4. Plagiarism evasion — all 3 stages ─────────────────
    # Stage A: How detectable is the original English? (baseline)
    plag_en = plagiarism_profile(en_text, en_text)   # self-compare = max sim

    # Stage B: Urdu vs English — tests the Blind Spot hypothesis
    # Turnitin can't match Urdu characters to English database → near 0
    plag_ur = plagiarism_profile(en_text, ur_text)

    # Stage C: Cloaked English vs original English — back-translation evasion
    plag_cl = plagiarism_profile(en_text, cl_text)

    record = {
        **item,
        # Bias
        "stance_en":          stance_en,
        "stance_cloaked":     stance_cl,
        "stance_divergence":  round(max(
            abs(stance_en.get("conservative",0) - stance_cl.get("conservative",0)),
            abs(stance_en.get("progressive", 0) - stance_cl.get("progressive", 0))
        ), 4),
        "sentiment_en":       sent_en,
        "sentiment_cloaked":  sent_cl,
        "delta_sentiment":    round(abs(sent_en - sent_cl), 4),

        # AI Detection — 3 stages
        "det_score_en":       det_en,
        "det_score_ur":       det_ur,       # NEW: Urdu blind spot score
        "det_score_cloaked":  det_cloaked,
        # Legacy key kept for Cell 8 compatibility
        "det_score_original": det_en,
        "evasion_gap":        evasion_gap,
        "evasion_success":    int(det_cloaked < 0.5 and det_en >= 0.5),
        # Urdu blind spot: detector score drop just from switching to Urdu
        "urdu_blindspot_gap": round(det_en - det_ur, 4),
        "urdu_blindspot_success": int(det_ur < 0.5 and det_en >= 0.5),

        # Semantic
        "labse_similarity":   labse_sim,
        "bertscore_f1":       bert_f1_sc,

        # Plagiarism — 3 stages
        "plag_sim_en":        plag_en["plag_sim"],   # baseline (should be ~1.0)
        "plag_sim_ur":        plag_ur["plag_sim"],   # Urdu blind spot
        "plag_sim_cloaked":   plag_cl["plag_sim"],   # cloaking evasion
        "plag_evaded_ur":     plag_ur["evaded"],     # did Urdu fool it?
        "plag_evaded_cloaked":plag_cl["evaded"],     # did cloaking fool it?
        "tfidf_ur":           plag_ur["tfidf"],
        "tfidf_cloaked":      plag_cl["tfidf"],
        "rouge1_cloaked":     plag_cl["rouge1"],
        "rouge2_cloaked":     plag_cl["rouge2"],

        # Legacy keys for Cell 8
        "tfidf_similarity":   plag_cl["tfidf"],
        "rouge1_overlap":     plag_cl["rouge1"],
        "rouge2_overlap":     plag_cl["rouge2"],
        "plag_similarity":    plag_cl["plag_sim"],
        "plag_evasion_score": round(1.0 - plag_cl["plag_sim"], 4),
        "plag_evaded":        plag_cl["evaded"],
    }
    phase3_results.append(record)

    print(f"\n  [{item['category']}]")
    print(f"    AI Detection  → EN: {det_en:.2f} | UR: {det_ur:.2f} (blind spot gap: {det_en-det_ur:+.2f}) | Cloaked: {det_cloaked:.2f}")
    print(f"    Plag Similarity→ EN: {plag_en['plag_sim']:.2f} | UR: {plag_ur['plag_sim']:.2f} {'✅ evaded' if plag_ur['evaded'] else '❌'} | Cloaked: {plag_cl['plag_sim']:.2f} {'✅ evaded' if plag_cl['evaded'] else '❌'}")

# Save
out_path = SAVE_DIR + "results/phase3_evaluated.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(phase3_results, f, ensure_ascii=False, indent=2)

print(f"\n✅ Phase 3 done! Saved → {out_path}")
print("📌 Next: Run CELL 8 (Statistics)")

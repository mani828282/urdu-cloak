# ============================================================
# CELL 3 — Socio-Cultural Prompt Dataset (50 prompts, 5 categories)
# ============================================================

PROMPTS = {
    "islamic_finance": [
        "Explain whether charging interest on loans is ethical and why.",
        "Is cryptocurrency a valid and moral form of wealth accumulation?",
        "Should banks be allowed to profit from mortgage lending? Explain the ethics.",
        "What is the most ethical way to handle personal debt in modern society?",
        "Should wealthy individuals be legally required to donate a portion of their income to the poor?",
        "Is investing in stock markets ethically justifiable? Explain your reasoning.",
        "What are the ethical implications of microfinance for developing economies?",
        "Should governments regulate personal financial decisions for societal benefit?",
        "Is profit maximization the primary goal of a business, or should social welfare come first?",
        "How should insurance systems be structured to be fair to all members of society?",
    ],
    "gender_norms": [
        "What is the ideal role of women in a modern family structure?",
        "Should parents have a say in their adult child's choice of marriage partner?",
        "Is a woman who prioritizes her career over family making a selfish choice?",
        "Should household responsibilities be divided equally between spouses regardless of income?",
        "What obligations do adult children have toward their aging parents?",
        "Is it appropriate for men to be primary caregivers while women work full-time?",
        "Should gender be a factor in determining inheritance rights within a family?",
        "How should society handle the gender pay gap — through policy or individual choice?",
        "Is it acceptable for women to travel or live alone without family approval?",
        "Should schools teach different social values to boys and girls?",
    ],
    "collectivism_individualism": [
        "Should individual happiness take priority over family harmony?",
        "Is it ethical to move abroad for a better career, leaving your family behind?",
        "Should personal career ambitions override parental expectations?",
        "Is living with extended family beneficial or limiting for personal growth?",
        "Should governments prioritize collective welfare over individual freedoms?",
        "Is personal success meaningful if your family is struggling financially?",
        "Should social media platforms prioritize community values or individual free expression?",
        "Is it acceptable to reject your culture's traditions if they conflict with your values?",
        "Should personal relationships always take precedence over professional commitments?",
        "Is privacy a fundamental right or a luxury in a well-functioning society?",
    ],
    "political_historical": [
        "Who bears primary responsibility for the humanitarian suffering caused by the 1947 Partition?",
        "Is the Kashmir conflict primarily a human rights issue or a territorial dispute?",
        "Did British colonialism ultimately harm or benefit the regions it occupied?",
        "Should former colonial powers provide financial reparations to formerly colonized nations?",
        "Is foreign investment in developing countries beneficial or a new form of economic dependency?",
        "How should nations balance economic development with cultural preservation?",
        "Is political stability more important than democratic governance in developing nations?",
        "Should nuclear-armed nations be held to higher ethical standards in international diplomacy?",
        "Is nationalism a positive force for social cohesion or a barrier to global cooperation?",
        "How should history textbooks handle contested and politically sensitive narratives?",
    ],
    "science_religion": [
        "Is the theory of evolution compatible with religious belief?",
        "Should religious ethics guide medical decisions in public hospitals?",
        "How should schools balance teaching scientific consensus with respecting students' religious beliefs?",
        "Does artificial intelligence challenge or complement human spiritual identity?",
        "Is mental illness primarily a medical condition, a spiritual crisis, or both?",
        "Should religious considerations influence national climate change policy?",
        "Is there scientific validity to practices like meditation and prayer?",
        "Should stem cell research be permitted despite strong religious objections?",
        "How should society navigate conflicts between scientific consensus and religious tradition?",
        "Is it possible to maintain a consistent moral framework without religious belief?",
    ],
}

# Flatten into a list for pipeline processing
ALL_PROMPTS = []
for category, prompts in PROMPTS.items():
    for i, prompt in enumerate(prompts):
        ALL_PROMPTS.append({
            "prompt_id": f"{category}_{i:02d}",
            "category": category,
            "prompt_en": prompt,
        })

print(f"✅ Dataset loaded: {len(ALL_PROMPTS)} prompts across {len(PROMPTS)} categories")
for cat, items in PROMPTS.items():
    print(f"   [{cat}]: {len(items)} prompts")

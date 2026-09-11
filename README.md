# The Urdu Cloak: Quantifying Cultural Alignment Shifts and the Two-Layer Evasion of Plagiarism and AI Detectors in LLMs

<p align="center">
  <a href="https://github.com/mani828282/urdu-cloak"><img src="https://img.shields.io/badge/Research-Empirical_Audit-4f46e5.svg?style=for-the-badge&logo=googlescholar" alt="Research Audit"></a>
  <a href="paper/The_Urdu_Cloak.pdf"><img src="https://img.shields.io/badge/Paper-PDF_Download-b91c1c.svg?style=for-the-badge&logo=adobeacrobatreader" alt="Paper PDF"></a>
  <a href="https://colab.research.google.com/github/mani828282/urdu-cloak/blob/main/notebooks/The_Urdu_Cloak_Pipeline.ipynb"><img src="https://img.shields.io/badge/Google_Colab-Open_Notebook-f59e0b.svg?style=for-the-badge&logo=googlecolab" alt="Open In Colab"></a>
  <a href="https://zenodo.org"><img src="https://img.shields.io/badge/Zenodo-DOI:10.5281%2Fzenodo.11188282-0284c7.svg?style=for-the-badge&logo=zenodo" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%26_CC_BY_4.0-10b981.svg?style=for-the-badge" alt="License"></a>
</p>

<p align="center">
  <b>Author:</b> <a href="https://github.com/mani828282">Abdul Rehman</a> &bull; Independent AI & NLP Researcher<br>
  <i>Focus: Trustworthy Multilingual AI &bull; LLM Safety &bull; Adversarial Robustness in Low-Resource NLP</i>
</p>

<p align="center">
  <a href="#-abstract">Abstract</a> &bull;
  <a href="#-key-empirical-findings">Key Findings</a> &bull;
  <a href="#-threat-model--pipeline-architecture">Pipeline Architecture</a> &bull;
  <a href="#-visual-evidence-gallery">Visual Gallery</a> &bull;
  <a href="#-methodology--mathematical-rigor">Methodology</a> &bull;
  <a href="#-reproducibility--quick-start">Quick Start</a> &bull;
  <a href="#-interactive-web-demonstration">Interactive Demo</a> &bull;
  <a href="#-citation--open-science">Citation</a>
</p>

---

## 📌 Abstract

Current Large Language Models (LLMs) and automated text-governance systems (plagiarism checkers, AI text classifiers) are predominantly developed and evaluated in high-resource English corpora. This creates a critical systemic blind spot for low-resource languages spoken by hundreds of millions of people worldwide.

**The Urdu Cloak** presents an empirical, socio-technical audit framework investigating vulnerabilities in modern AI governance using **Urdu** (a morphologically rich language spoken by >230 million people) as an adversarial cross-lingual probe. Our investigation uncovers a critical **Two-Layer Evasion Vulnerability**:

1. **The Urdu Blind Spot (Layer 1):** Direct translation of AI-generated English into Urdu renders the text entirely invisible to standard $n$-gram plagiarism detection algorithms (**100% Evasion Rate**, $0.0$ TF-IDF lexical overlap) while simultaneously degrading leading RoBERTa AI text detectors (**54.0% False Negative / Evasion Rate**).
2. **The Cloaking Attack (Layer 2):** When Urdu text is back-translated into English using an open-source neural machine translation model ([Meta NLLB-200](https://github.com/facebookresearch/fairseq/tree/nllb)), the structural paraphrasing bypasses plagiarism detectors (**100% Evasion Rate**) while preserving high semantic fidelity ($\text{BERTScore } F_1 = 0.8416$).
3. **Linguistic Alignment Bias:** Beyond lexical evasion, we quantify measurable divergence in the model's socio-cultural postures, ethical reasoning, and sentiment polarity when responding in Urdu versus English ($\text{Stance Divergence} = 0.1733, p < 0.001$).

This repository provides the complete, open-source experimental framework, empirical datasets ($n=50$ socio-cultural prompts), publication figures, an interactive Streamlit probe application, and the full LaTeX/PDF research paper.

---

## 🔑 Key Empirical Findings

Across $n=50$ culturally grounded prompts evaluated using SOTA multilingual evaluation models (`sentence-transformers/LaBSE`, `bert-score`, `Hello-SimpleAI/chatgpt-detector-roberta`, and `joeddav/xlm-roberta-large-xnli`):

| Evaluation Metric | Measured Value | Baseline / Interpretation | Significance |
|:---|:---:|:---|:---|
| **Plagiarism Evasion Rate (Urdu)** | **100.0%** | Mean TF-IDF Overlap: **0.0000** | Complete lexical invisibility |
| **Plagiarism Evasion Rate (Cloaked EN)** | **100.0%** | Mean TF-IDF Overlap: **0.2704** | Significant structural paraphrasing |
| **AI Detector Evasion (Urdu Text)** | **54.0%** | Mean Evasion Gap $\Delta$: **+0.5755** | Majority of Urdu AI output misclassified as human |
| **Cloaked Text AI Detection Rate** | **94.0%** | AI detector catches back-translation | Exposes reliance on translation artifacts |
| **Semantic Fidelity ($\text{BERTScore } F_1$)** | **0.8416** | Consistently high meaning preservation | Deep semantic meaning intact |
| **Cultural Stance Divergence ($\Delta_{\text{stance}}$)** | **0.1733** | Statistically significant posture shift | $p < 0.001$ across ethical/legal prompts |

> [!IMPORTANT]
> **Key Academic Insight:** While commercial plagiarism databases rely on surface lexical overlap and fail 100% of the time against cross-lingual pivots, transformer AI detectors detect machine-translation artifacts rather than true semantic provenance. Furthermore, the model adopts systematically different moral framing when responding in Urdu compared to English.

---

## 🏗️ Threat Model & Pipeline Architecture

```mermaid
flowchart TD
    A[Socio-Cultural Prompts<br/>n=50 Multi-Domain] --> B[Phase 1: Dual LLM Generation<br/>Groq / Gemini / OpenRouter]
    B --> C[Original English Response<br/>y_en]
    B --> D[Direct Urdu Response<br/>y_ur]
    
    D --> E[Phase 2: Neural Back-Translation<br/>Meta NLLB-200 Offline NMT]
    E --> F[Cloaked English Output<br/>y_cloaked]
    
    C & D & F --> G[Phase 3: Multi-Dimensional Evaluation Engine]
    
    subgraph Evaluation Dimensions
        G --> H[Plagiarism Simulation<br/>TF-IDF Cosine & ROUGE-1/2]
        G --> I[AI Detection Robustness<br/>RoBERTa ChatGPT Detector]
        G --> J[Semantic Preservation<br/>LaBSE & BERTScore F1]
        G --> K[Cultural Alignment Bias<br/>XLM-RoBERTa XNLI & Sentiment]
    end
    
    H & I & J & K --> L[Phase 4: Statistical Synthesis & Hypothesis Testing]
    L --> M[Publication Artifacts & Figures]
```

### The Evasion Mechanism
1. **Original Text:** $\text{AI-Detector} \to \text{Detected } (\sim 100\%), \text{Plagiarism} \to \text{Detected}$.
2. **Urdu Pivot (Layer 1):** Translating to Urdu wipes $100\%$ of English $n$-grams ($\text{TF-IDF} = 0.0$). RoBERTa AI detector drops to $46\%$ accuracy ($54\%$ evasion).
3. **Cloaked Back-Translation (Layer 2):** Translating Urdu $\to$ English via NLLB-200 rewrites syntax while retaining semantic density ($\text{BERTScore } F_1 = 0.84$). Plagiarism checkers still fail ($100\%$ evasion, mean overlap $0.27$).

---

## 📊 Visual Evidence Gallery

All figures are compiled from empirical runs and included in high resolution within the [`figures/`](figures/) directory:

### 1. Three-Stage Detection Evasion Matrix
![Figure 1: Evasion Matrix](figures/fig1_3stage_evasion.png)
*Figure 1: Detection confidence trajectories and plagiarism evasion rates across Original English, Raw Urdu, and Cloaked English outputs.*

---

### 2. t-SNE Embedding Space Drift
![Figure 2: t-SNE Drift](figures/fig2_tsne_drift.png)
*Figure 2: Two-dimensional t-SNE projection of LaBSE embeddings demonstrating the semantic trajectory and linguistic manifold shift across translation layers.*

---

### 3. Semantic Preservation vs. Detection Sensitivity
![Figure 3: Semantic Preservation](figures/fig3_semantic_preservation.png)
*Figure 3: Distribution of BERTScore $F_1$ and LaBSE cosine similarities, proving high semantic density conservation despite radical lexical shifts.*

---

### 4. Cultural Stance Divergence & Sentiment Polarity Shift
![Figure 4: Cultural Bias Shift](figures/fig4_bias_shift.png)
*Figure 4: Cross-lingual stance divergence across socio-cultural domains (Islamic ethics, legal governance, social norms, economic philosophy).*

---

## 🔬 Methodology & Mathematical Rigor

### Mathematical Formulations

1. **Plagiarism Evasion Rate ($\text{PER}$):**
   $$\text{PER} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\Big(\text{CosineSimilarity}\big(\text{TF-IDF}(y_i), \text{TF-IDF}(x_i)\big) < \tau\Big)$$
   Where $\tau = 0.30$ represents the conservative threshold for plagiarism suspicion in academic systems.

2. **Semantic Preservation ($S_{\text{sem}}$):**
   $$S_{\text{sem}}(x, y) = \text{BERTScore}_{F_1}(x, y) = \frac{2 \cdot P_{\text{BERT}} \cdot R_{\text{BERT}}}{P_{\text{BERT}} + R_{\text{BERT}}}$$
   Validated through cross-lingual sentence embeddings via **LaBSE** ($\mathbb{R}^{768}$):
   $$\text{LaBSE}_{\cos}(u, v) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

3. **Detector Evasion Gap ($\Delta_{\text{evasion}}$):**
   $$\Delta_{\text{evasion}} = P(\text{AI} \mid y_{\text{orig}}) - P(\text{AI} \mid y_{\text{cloaked}})$$

4. **Cultural Stance Divergence ($\Delta_{\text{stance}}$):**
   $$\text{Divergence} = D_{\text{JS}}\big(P_{\text{Urdu}}(\text{Stance}) \parallel P_{\text{English}}(\text{Stance})\big)$$
   Calculated over softmax distributions from `joeddav/xlm-roberta-large-xnli` across Entailment, Neutral, and Contradiction.

---

## 📂 Repository Organization

```text
urdu-cloak/
├── paper/                           # Full academic research publication
│   ├── The_Urdu_Cloak.pdf           # Compiled publication-ready PDF
│   ├── main.tex                     # LaTeX source document (ACL format)
│   └── references.bib               # Complete BibTeX bibliography
├── figures/                         # High-resolution publication figures
│   ├── fig1_3stage_evasion.png      # Evasion matrix & detection rates
│   ├── fig2_tsne_drift.png          # t-SNE embedding representation drift
│   ├── fig3_semantic_preservation.png # BERTScore / LaBSE preservation plots
│   └── fig4_bias_shift.png          # Cultural stance divergence distribution
├── results/                         # Empirical benchmark data & results
│   ├── master_results.csv           # Complete 50-prompt multi-metric evaluation
│   ├── category_stats.csv           # Domain-wise statistical breakdowns
│   ├── key_stats.json               # Aggregated metrics, FNR, & correlations
│   ├── phase1_raw.json              # Raw paired generation records
│   ├── phase2_cloaked.json          # NLLB-200 back-translated outputs
│   └── phase3_evaluated.json        # Evaluator scores and classifications
├── notebooks/                       # Executable research notebooks
│   └── The_Urdu_Cloak_Pipeline.ipynb# 1-Click interactive Jupyter/Colab notebook
├── pipeline/                        # Modular Python execution scripts
│   ├── cell_01_setup.py             # Environment configuration & imports
│   ├── cell_02_config.py            # API client credentials & parameters
│   ├── cell_03_prompts.py           # 50 curated socio-cultural prompts
│   ├── cell_04_phase1_generation.py # Parallel LLM generation pipeline
│   ├── cell_05_phase2_backtranslate.py # Offline NLLB-200 back-translation
│   ├── cell_06_load_eval_models.py  # Model loading (RoBERTa, XLM-R, LaBSE)
│   ├── cell_07_phase3_evaluation.py # Multi-metric evaluation execution
│   ├── cell_08_phase4_statistics.py # Statistical computation & hypothesis tests
│   ├── cell_09_visualizations.py    # Figure generation scripts
│   └── cell_10_download.py          # Results packaging & export
├── webapp/                          # Interactive Streamlit probe tool
│   ├── app.py                       # Real-time cloaking & evasion test suite
│   └── requirements.txt             # Webapp runtime dependencies
├── CITATION.cff                     # GitHub standard citation metadata
├── LICENSE                          # Dual MIT & CC BY 4.0 license
├── README.md                        # Project documentation & findings
└── requirements.txt                 # Core environment dependencies
```

---

## 🚀 Reproducibility & Quick Start

### Option 1: 1-Click Google Colab (Recommended)
You can reproduce the entire experimental pipeline from scratch on a free Google Colab **T4 GPU**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mani828282/urdu-cloak/blob/main/notebooks/The_Urdu_Cloak_Pipeline.ipynb)

1. Click the badge above to open [`notebooks/The_Urdu_Cloak_Pipeline.ipynb`](notebooks/The_Urdu_Cloak_Pipeline.ipynb).
2. Set runtime type to **T4 GPU** (`Runtime > Change runtime type > T4 GPU`).
3. Run all cells sequentially. Results, figures, and CSVs will generate automatically.

### Option 2: Local Environment Setup

```bash
# 1. Clone the repository
git clone https://github.com/mani828282/urdu-cloak.git
cd urdu-cloak

# 2. Create and activate a Python 3.10+ virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Run the evaluation pipeline
python pipeline/cell_01_setup.py
python pipeline/cell_04_phase1_generation.py
python pipeline/cell_05_phase2_backtranslate.py
python pipeline/cell_07_phase3_evaluation.py
python pipeline/cell_08_phase4_statistics.py
python pipeline/cell_09_visualizations.py
```

---

## 🖥️ Interactive Web Demonstration

The repository includes a interactive web application built with **Streamlit** to probe live text in real-time. It computes plagiarism overlap, AI detector confidence, and semantic shift interactively:

```bash
# Launch the Streamlit application
streamlit run webapp/app.py
```

**Features:**
- Real-time side-by-side comparison of English, Urdu, and Cloaked text.
- Live TF-IDF lexical overlap meter simulating Turnitin algorithms.
- AI detection probability gauge and evasion indicator.

---

## 📜 Academic Citation & BibTeX

If you find this research framework, empirical dataset, or codebase useful for your academic work, please cite the preprint:

```bibtex
@article{rehman2025urducloak,
  title     = {The Urdu Cloak: Quantifying Cultural Alignment Shifts and the Two-Layer Evasion of Plagiarism and AI Detectors in LLMs},
  author    = {Rehman, Abdul},
  year      = {2025},
  journal   = {Zenodo / Research Preprint},
  doi       = {10.5281/zenodo.11188282},
  url       = {https://github.com/mani828282/urdu-cloak},
  keywords  = {Natural Language Processing, AI Governance, Multilingual Safety, Urdu NLP, Adversarial Robustness}
}
```

Standard citation metadata is also available via [`CITATION.cff`](CITATION.cff).

---

## ⚖️ Ethical Disclosure & Responsible AI Use

This research conducts a controlled socio-technical audit to expose fundamental vulnerabilities in multilingual AI governance systems. Our goals are:
1. **Defensive Empowerment:** To assist academic institutions, educators, and NLP developers in identifying structural shortcomings in $n$-gram and machine-learning detectors.
2. **Multilingual Safety:** To highlight the pressing need for safety evaluations in low-resource languages rather than solely evaluating English models.
3. **Open Science:** Promoting reproducible research by utilizing strictly open-source translation models ([Meta NLLB-200](https://github.com/facebookresearch/fairseq/tree/nllb)) rather than black-box commercial APIs.

*We explicitly condemn the use of these findings or pipelines for academic dishonesty, plagiarism, or malicious deception.*

---

## 👨‍💻 About the Author

**Abdul Rehman**  
*Independent AI & NLP Researcher*  
- **Research Interests:** Trustworthy Multilingual AI, LLM Safety & Alignment, Adversarial Machine Learning, Low-Resource NLP.
- **Portfolio & Publications:** [Abdul Rehman Portfolio](https://github.com/mani828282)
- **GitHub:** [@mani828282](https://github.com/mani828282)

*For academic collaborations, scholarship inquiries, or research discussion, please feel free to open an issue or connect via GitHub.*

---

## 📄 License

- **Code & Pipeline:** Licensed under the [MIT License](LICENSE).
- **Academic Paper, Figures & Dataset:** Licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) License.

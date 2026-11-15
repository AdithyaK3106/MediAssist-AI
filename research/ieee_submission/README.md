# MediAssist AI — IEEE Conference Paper Submission Package

This directory contains the complete, publication-ready **IEEE Conference Format** LaTeX template, manuscript, and BibTeX bibliography for **MediAssist AI**.

---

## 📁 Package Contents

| File | Description |
| :--- | :--- |
| `main.tex` | Master IEEEtran LaTeX source document with complete two-column formatting, author blocks, abstract, methodology, equations, benchmarks (Tables I, II, III), ethical considerations, and conclusion. |
| `references.bib` | Complete BibTeX bibliography containing 12 citations (Nature, NEJM, JAMA, ACM, IEEE/ACM, Qwen, etc.) with verified DOIs. |
| `README.md` | Compilation and Overleaf submission instructions. |

---

## 🚀 How to Import into Overleaf (1-Click)

1. Navigate to [Overleaf](https://www.overleaf.com/).
2. Click **New Project** $\rightarrow$ **Upload Project**.
3. Select and upload the `ieee_submission.zip` file located in `research/` (or upload `main.tex` and `references.bib` directly into a blank IEEE project).
4. In Overleaf, set the compiler to **pdfLaTeX** (default) and click **Recompile**.
5. Your camera-ready 2-column IEEE Conference PDF will generate cleanly.

---

## 💻 Local Compilation (LaTeX / TeX Live / MiKTeX)

To compile the manuscript from your local terminal:

```bash
cd research/ieee_submission
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Output: `main.pdf`

---

## 📊 Key Highlights Included in Manuscript

- **5-Layer Defense-in-Depth Architecture**:
  - $\mathcal{L}_1$: Qwen 2.5 7B Constrained JSON Parser (symptoms, timeline, language).
  - $\mathcal{L}_2$: Deterministic Pre-Inference Emergency Safety Firewall (100% EEA, 0.00% MER).
  - $\mathcal{L}_3$: Domain-Adapted PubMedBERT Transformer Classifier ($K=36$ conditions, Softmax + Entropy uncertainty).
  - $\mathcal{L}_4$: Clinical Decision Layer (Urgency tiers, strict home-care suppression, Bangalore hospital routing).
  - $\mathcal{L}_5$: Constrained Empathetic Bilingual Generator (English & Hindi).
- **Empirical Results**:
  - **Top-1 Accuracy**: **98.93%** (vs 66.29% baseline)
  - **Top-3 Differential Recall**: **99.89%** (vs 84.27% baseline)
  - **Macro F1**: **98.94%** | **Weighted F1**: **98.93%**
  - **Test Loss**: **0.0468**
  - **Edge Footprint**: RTX 4060 Laptop GPU, 5.1GB VRAM, 1.2s turn latency.

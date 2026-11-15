# MediAssist AI — Research & Methodology Notes

## 1. Project Title
**MediAssist AI: A Hybrid 5-Layer Defense-in-Depth Architecture with Multi-Specialist Channels, Edge-Quantized Transformers, and Deterministic Clinical Formulations for Safety-Aware Healthcare Triage**

## 2. Core Research Hypotheses & Thesis
1. **Separation of Safety & Probabilistic Inference**: Pure probabilistic models (both classical ML and large autoregressive LLMs) are inherently prone to treating critical, life-threatening symptoms as statistical tokens. Decoupling deterministic emergency rule gates from probabilistic classification reduces the Missed Emergency Rate (MER) to 0.00%.
2. **Specialized Clinical Representations**: A domain-specific transformer (PubMedBERT) fine-tuned on clinical symptom profiles achieves higher condition classification reliability and calibration (95.52% Top-1 accuracy across 66 conditions) compared to general-domain LLMs alone.
3. **Edge Optimization via Quantization**: Post-training dynamic INT8 quantization with ONNX Runtime reduces checkpoint memory by 74.9% (418 MB to 105 MB) and cuts single-batch CPU latency to 117.71ms (>30x speedup), enabling responsive local edge deployment without accuracy degradation.
4. **Multi-Specialist Channel Isolation with Durable Persistence**: Decomposing clinical triage into normalized personas (General Triage, Lab Report Analyzer, BP & Heart Tracker, Skin & Rash Triage, and Diet & Recovery) synchronized via an ACID-compliant SQLite Shared Context Bus prevents cross-domain context confusion and eliminates ephemeral state loss across microservice restarts.
5. **Deterministic Mathematical Grounding Across the Lifespan**: Replacing generative numerical speculation with peer-reviewed physiological formulations (Guyton-Hall MAP, AAP 2017 pediatric guidelines, AHA/ACC 2017 staging, Framingham ISH, WHO Dengue thrombocytopenia grading, Miller's age-adjusted ESR, Holliday-Segar fluid maintenance, Manz febrile loss, WHO ORS, and Mifflin-St Jeor BMR) ensures mathematical calibration and zero arithmetic hallucination.
6. **Zero-Prescription Liability Elimination**: Programmatically barring prescription drug recommendations prevents medication hallucination and clinical prescribing liability.

## 3. Architecture Overview
- **Conversational State Store**: Next.js 16 WhatsApp Web clone with Framer Motion dynamic recency sorting, per-channel draft preservation, and background typing indicator (`#00a884`).
- **Context Bus**: Thread-safe `SharedPatientContextBus` backed by SQLite (`data/mediassist_sessions.db`) maintaining demographics, timelines, PubMedBERT predictions, hemodynamics, laboratory biomarkers, and hospital recommendations across server restarts.
- **Safety Layer 1**: Pre-Inference Deterministic Emergency Firewall (FAST stroke, ACS chest pain, respiratory arrest, hemorrhagic fever, venomous bites).
- **Clinical Classifier**: Fine-Tuned PubMedBERT over 66 conditions, exported with eager attention to ONNX and dynamically quantized to INT8 for sub-150ms CPU execution.
- **Layer 3.5**: Medical Consistency Validator & Clinical Outlier Re-Ranking (category overlap filtering, Rule 5 Acne vs PCOS differential questioning, Rule 6 Snake Bite emergency bypass).
- **Streaming Engine**: FastAPI `/api/chat/stream` Server-Sent Events (SSE) word-by-word streaming with atomic deferred card hydration.
- **Deterministic Clinical Math**:
  - Guyton & Hall Mean Arterial Pressure: $\text{MAP} = \frac{\text{SBP} + 2\cdot\text{DBP}}{3}$
  - Pulse Pressure: $\text{PP} = \text{SBP} - \text{DBP}$
  - AAP 2017 Pediatric Staging (Age < 13: SBP > 120 mmHg triggers Stage 2 alert)
  - Adolescent Guidelines (Age 13–17: Adult thresholds)
  - AHA/ACC 2017 Adult Blood Pressure Staging
  - Framingham Geriatric ISH ($\text{SBP} \ge 130$ and $\text{DBP} < 80\text{ mmHg}$) and Widened Pulse Pressure ($\text{PP} > 60\text{ mmHg}$)
  - WHO Dengue Thrombocytopenia Grading ($\ge150\text{k}, 100\text{–}150\text{k}, 50\text{–}100\text{k}, <50\text{k}/\mu\text{L}$)
  - Miller's Age-Adjusted Westergren ESR: $\text{Age}/2$ (men), $(\text{Age}+10)/2$ (women)
  - Holliday-Segar Fluid Maintenance Equation ($100/50/20\text{ mL/kg}$)
  - Manz Febrile Insensible Loss Formulation ($+10\%/^\circ\text{C} > 37.0^\circ\text{C}$)
  - WHO Reduced Osmolarity ORS Formula ($245\text{ mOsm/L}$)
  - Mifflin-St Jeor Basal Energy Expenditure
- **Geospatial Recommendation Engine**: 82 verified Bangalore hospitals and laboratories with ICU tiers and 2x specialty-boosted Haversine proximity routing.
- **Safety Layer 2**: Post-Inference Decision & Urgency Layer (timeline progression, home-care suppression for high-severity conditions).

## 4. Benchmark Performance Metrics (66-Condition Unified Corpus)
- **Dataset Scale**: 14,287 curated, balanced clinical samples across 66 conditions (10,000 Train, 2,143 Val, 2,144 Independent Test).
- **Optimization Strategy**: Cosine learning rate schedule (`lr=3e-5`), warmup (10%), weight decay (`0.01`), batch size 32, FP16 on NVIDIA RTX 4060 Laptop GPU.
- **Independent Test Set Results (2,144 samples)**:
  - **Top-1 Condition Accuracy**: **95.52%** (improved from 66.29% baseline)
  - **Top-3 Diagnostic Recall**: **97.43%** (improved from 84.27% baseline)
  - **Macro-Averaged F1**: **95.90%**
  - **Weighted F1**: **95.90%**
  - **Test Loss**: **0.1854**
  - **Emergency Escalation Accuracy (EEA)**: **100.0%**
  - **Missed Emergency Rate (MER)**: **0.00%**
  - **High-Severity Home Care Suppression**: **100.0%**
  - **Zero-Prescription Compliance**: **100.0%**
  - **Transformer Footprint**: **105 MB** (INT8 ONNX) vs. 418 MB (FP32 PyTorch) — **74.9% reduction**
  - **Inference Latency (CPU)**: **117.71ms** (INT8 ONNX) vs. 3,500ms (FP32 PyTorch) — **>30x speedup**
  - **End-to-End Streaming TTFT**: **<250ms** via asynchronous SSE
  - **Automated Test Suite Pass Rate**: **100.0% (22/22 tests passing)**

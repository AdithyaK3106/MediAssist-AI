# MediAssist AI: A Hybrid 5-Layer Defense-in-Depth Architecture with Multi-Specialist Channels, Edge-Quantized Transformers, and Deterministic Clinical Formulations for Safety-Aware Healthcare Triage

**Abstract**—Large Language Models (LLMs) are now fluent enough for clinical conversation, but that fluency brings real patient-safety risk: end-to-end generative architectures hallucinate, drift toward agreeable answers, invent medications, and can fail badly during acute emergencies. This paper presents **MediAssist AI**, a modular, multi-specialist clinical framework built for safe, edge-accelerated healthcare triage. Instead of handing clinical decisions to a single stochastic model, the architecture separates the conversational layer from deterministic safety controls, biomedical classification, and physiologically derived formulas. It combines seven components: a multi-specialist channels architecture inspired by WhatsApp Web, with isolated state stores across 5 medical personas (**Dr. Aegis — General Triage**, **PathoLab AI — Lab Report Analyzer**, **CardioVitals — BP & Heart Tracker**, **DermVision — Skin & Rash Triage**, and **NutriCare — Diet & Recovery**) kept in sync through a thread-safe, SQLite-persisted Shared Patient Context Bus; a deterministic, pre-inference Emergency Safety Firewall whose veto over downstream machine learning cannot be overridden; an edge-quantized PubMedBERT transformer fine-tuned across 66 standardized outpatient, surgical, and regionally endemic conditions, quantized to INT8 via ONNX Runtime for sub-150ms inference (117.71ms on CPU, a 74.9% reduction in model size); an asynchronous Server-Sent Events (SSE) engine that streams conversational output word by word while deferring structured clinical cards (vitals reference intervals, Haversine hospital locators, referral chips) until the stream finishes; deterministic clinical math modules citing their sources across the lifespan (Guyton & Hall Mean Arterial Pressure, AAP 2017 pediatric percentiles, AHA/ACC 2017 adult staging, Framingham geriatric isolated systolic hypertension and pulse pressure criteria, WHO Dengue thrombocytopenia grading, Miller's age-adjusted Westergren ESR, Holliday-Segar fluid maintenance, Manz febrile insensible loss, WHO Reduced Osmolarity ORS, and Mifflin-St Jeor BMR); a zero-prescription guardrail that removes medication recommendation liability outright; and a Bangalore healthcare facility dataset of 82 verified hospitals and diagnostic centers with persona-weighted Haversine proximity routing. Evaluated on a balanced 14,287-sample clinical corpus, adversarial red-teaming scenarios, and automated test suites, the system reaches 100% Emergency Escalation Accuracy (EEA), 0.00% Missed Emergency Rate (MER), 95.52% Top-1 condition accuracy across 66 classes, 97.43% Top-3 diagnostic differential recall, 100% compliance with zero-medication prescribing guardrails, and a 100% automated test suite pass rate (22/22 tests).

**Index Terms**—Healthcare Artificial Intelligence, Clinical Triage, Biomedical Natural Language Processing, PubMedBERT, Model Quantization, ONNX Runtime, Large Language Models, Multi-Agent Specialist Channels, AI Safety, Defense-in-Depth, Clinical Mathematical Formulations, Pediatric Hemodynamics.

---

## I. Introduction

India's doctor-to-patient ratio sits well below what the World Health Organization recommends, and outpatient triage shows the strain. Someone with an acute symptom either waits through a long queue or turns to a search engine with no way to verify what it says. Neither path is safe: the search engine can talk someone out of going to the hospital when they genuinely need to, and the queue can push people who didn't need urgent care into an already overcrowded ICU.

It's tempting to think a good-enough chatbot could sit in that gap. Med-PaLM and GPT-4 already score well on medical licensing exams, so the fluency is there. But scoring well on an exam and being safe to deploy in front of a patient mid-emergency are different problems, and a single generative model asked to do both conversation and clinical judgment runs into trouble in at least six ways. An autoregressive model is computing token probabilities, not running a medical protocol, so a patient describing retrosternal chest pain radiating down the left arm can end up with lifestyle advice if the statistics happen to lean toward musculoskeletal strain. The same models fabricate drug names and dosages outright, and sometimes the fabrication is actively dangerous, like recommending NSAIDs for suspected Dengue fever, which worsens hemorrhagic risk rather than treating it. They are also just bad at the arithmetic underneath clinical calculation: Mean Arterial Pressure, pediatric fluid maintenance, age-adjusted ESR, geriatric isolated systolic hypertension, none of it is reliable coming out of a generic LLM. Put several specialties into one conversation thread, say a skin rash alongside blood pressure readings and CBC lab values, and the model tends to blur the three together into contradictory advice. On the infrastructure side, a full-precision FP32 biomedical transformer can take over 3.5 seconds just to cold-start on a consumer CPU, which is already too slow for an emergency workflow, and in-memory session tracking throws away the conversation, the vitals, and the working differential the moment a backend microservice restarts.

MediAssist AI is built around avoiding all six failure modes at once rather than patching them individually: a 5-specialist WhatsApp-style multi-channel architecture, durable SQLite session persistence, deterministic clinical math engines, an INT8-quantized 66-condition PubMedBERT classifier under ONNX Runtime, real-time SSE token streaming, and a verified 82-hospital geospatial routing network in Bangalore, India.

---

## II. Related Work

Table I summarizes pivotal peer-reviewed contributions (2023–2026) that contextualize this work.

### TABLE I: Architectural Comparison with Existing Healthcare Triage Paradigms

| Citation | Research Paper & Venue | Core Methodology | Identified Research Gaps & Limitations |
| :--- | :--- | :--- | :--- |
| **Singhal et al. (2023)** [1] | *Large Language Models Encode Clinical Knowledge* (Nature) | Instruction prompt tuning and reinforcement learning on clinical benchmarks (Med-PaLM). | Generative LLMs exhibit probabilistic hallucination and lack architectural deterministic emergency veto gates. |
| **Thirunavukarasu et al. (2023)** [2] | *Large Language Models in Medicine* (Nature Medicine) | Comprehensive clinical review of LLM utility in workflow automation and triage. | Absence of hard clinical guardrails; risk of inappropriate reassurance in acute critical presentations. |
| **Ayers et al. (2023)** [3] | *Comparing Physician and AI Chatbot Responses* (JAMA Internal Medicine) | Qualitative and empathetic comparison between chatbot and board-certified physician responses. | Restricted to single-turn text prompts; lacks symptom timeline modeling, persistent state buses, and emergency routing infrastructure. |
| **Lee et al. (2023)** [4] | *Benefits, Limits, and Risks of GPT-4 in Medicine* (NEJM) | Clinical reasoning and diagnostic accuracy evaluation across complex case challenges. | Substantial variance in generative confidence; lacks decoupled deterministic pre-emption mechanisms. |
| **Moor et al. (2023)** [5] | *Foundation Models for Generalist Medical AI* (Nature) | Multimodal foundation architecture (GMAI) across imaging, EHR, and biomedical notes. | Infeasible compute demands (~80GB+ VRAM); cannot operate on local edge consumer hardware (e.g., laptop CPUs or RTX 4060 GPUs). |
| **Clusmann et al. (2023)** [6] | *Future Landscape of Large Language Models in Medicine* (Communications Medicine) | Systematic safety auditing framework analyzing hallucination rates and clinical risks. | Identifies that LLMs optimize for linguistic coherence rather than rigorous clinical triage safety. |
| **Tu et al. (2024)** [7] | *Towards Conversational Diagnostic AI* (Google Research - AMIE) | LLM conversational diagnostic agent trained with self-play dialogue simulations. | End-to-end black-box design; does not isolate condition classification from deterministic safety layers. |
| **Nori et al. (2023)** [8] | *Capabilities of GPT-4 on Medical Challenges* (Microsoft Research) | Few-shot prompting across standardized medical benchmarks (MedQA, PubMedQA). | Lacks regional epidemiological awareness (e.g., Dengue warning signs) and multilingual Hindi support. |
| **Gu et al. (2021)** [9] | *Domain-Specific Language Model Pretraining for Biomedical NLP* (ACM TCPS / PubMedBERT) | Pre-trained BERT from scratch exclusively on biomedical corpora (PubMed abstracts and full text). | Pure text-encoder architecture; incapable of conducting empathetic multi-turn dialogue with patients. |
| **Zhou et al. (2023)** [10] | *A Survey of Large Language Models in Medicine* (arXiv preprint) | Comprehensive taxonomy of clinical models, benchmark evaluations, and safety challenges. | Concludes that single-model architectures fail clinical safety audits; advocates multi-layer hybrid pipelines. |
| **ONNX Project (2019)** [19] | *ONNX: Open Neural Network Exchange* (GitHub / Industry Standard) | Cross-platform computational graph representation and runtime engine. | Standard transformer architectures face dynamic attention operator incompatibility during edge ONNX export. |

---

## III. Proposed System Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        MEDIASSIST AI MULTI-SPECIALIST SYSTEM                           │
└────────────────────────────────────────────────────────────────────────────────────────┘
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ▼                                                                   ▼
┌─────────────────────────────────┐                         ┌─────────────────────────────────┐
│     CLIENT UI: WHATSAPP WEB     │                         │   SHARED PATIENT CONTEXT BUS    │
│  • 100vw x 100vh Desktop-Locked │                         │   • Thread-Safe Singleton Bus   │
│  • 72px Specialist Contact Rows │                         │   • SQLite Session Storage DB   │
│  • Isolated Per-Channel Drafts  │                         │   • Demographic & Vitals Memory │
│  • Word-by-Word Live SSE Stream │                         │   • Lab Biomarker Repository    │
│  • Deferred Card Hydration      │                         │   • Synchronized Across Channels│
└─────────────────────────────────┘                         └─────────────────────────────────┘
         │                                                                   ▲
         │ (HTTP REST / Server-Sent Events / Multipart FormData)             │
         ▼                                                                   │
┌────────────────────────────────────────────────────────────────────────────┼────────┐
│ FASTAPI MULTI-SPECIALIST BACKEND                                           │        │
│                                                                            │        │
│ 1. DR. AEGIS (GENERAL TRIAGE)                                              │        │
│    • Layer 1: Timeline & Symptom Extraction (Regex Negation Cleaning)      │        │
│    • Layer 2: Pre-Inference Emergency Safety Firewall (FAST/Cardiac/Veto) │        │
│    • Layer 3: Edge-Accelerated INT8 ONNX PubMedBERT Engine (<120ms latency)│        │
│    • Layer 3.5: Medical Consistency Validator & Clinical Outlier Re-Ranker │        │
│    • Layer 4: Clinical Decision Layer & Severity-Gated Home Care           │        │
│    • Layer 5: Asynchronous Dual-Stage SSE Response Streaming Synthesis    │        │
│                                                                            │        │
│ 2. PATHOLAB AI (LAB REPORT ANALYZER)                                       │        │
│    • PyMuPDF (fitz) + pdfplumber + pytesseract OCR Engine                  │        │
│    • WHO Dengue Thrombocytopenia Grading (WHO 2009)                        │        │
│    • CLSI H20-A2 Leukocyte Interval Grading                                │        │
│    • Miller's Age-Adjusted Westergren ESR: ESR_male <= Age/2               │        │
│                                                                            │        │
│ 3. CARDIOVITALS (BP & HEART TRACKER)                                       │        │
│    • Guyton & Hall Mean Arterial Pressure: MAP = (SBP + 2*DBP)/3           │        │
│    • Pulse Pressure: PP = SBP - DBP                                        │        │
│    • Pediatric Auto-Calibration: AAP 2017 Clinical Guidelines (Age < 13)   │        │
│    • Adult Staging: ACC/AHA 2017 Staging Matrix (Age 18-64)                │        │
│    • Geriatric Calibrator: Framingham ISH & Arterial Stiffness (Age >= 65) │        │
│    • Hypertensive Crisis Safety Veto (SBP > 180 or DBP > 120 mmHg)         │        │
│                                                                            │        │
│ 4. DERMVISION (SKIN & RASH TRIAGE)                                         │        │
│    • Cutaneous Erythema Demarcation & Blanching Refill Assessment          │        │
│    • Non-Pharmacological Soothing Guidelines (Zero-Prescribing Guardrail)  │        │
│                                                                            │        │
│ 5. NUTRICARE (DIET & RECOVERY)                                             │        │
│    • Holliday-Segar Maintenance Fluid Equation (Pediatrics 1957)           │        │
│    • Manz Febrile Insensible Fluid Loss: +10%/°C above 37°C (Manz 2007)    │        │
│    • WHO Reduced Osmolarity ORS: 245 mOsm/L (WHO 2002)                     │        │
│    • Mifflin-St Jeor Basal Energy Expenditure (Am J Clin Nutr 1990)        │        │
│                                                                            │        │
│ 6. GEOSPATIAL HOSPITAL RECOMMENDER                                         │        │
│    • 82 Verified Bangalore Hospitals & Labs with GPS & ICU Bed Tiers       │        │
│    • Vectorized Haversine Engine with 2x Specialty Capability Boost        │        │
│    • Bangalore Quick-Zone Dropdown Selector (Central, Indiranagar, etc.)   │        │
└────────────────────────────────────────────────────────────────────────────┴────────┘
```

### A. Multi-Specialist Bot Channels Architecture

A single confused conversation covering five medical domains is exactly what MediAssist AI avoids. It splits them into a normalized state store (`Record<ChannelId, SpecialistChannel>`) modeled on WhatsApp Web, with five personas: `triage` (**Dr. Aegis — General Triage**, pinned at the top with a rotated pin badge), `labs` (**PathoLab AI — Lab Report Analyzer**, `[Labs]` pill), `cardio` (**CardioVitals — BP & Heart Tracker**, `[Vitals]` pill), `derm` (**DermVision — Skin & Rash Triage**, `[Derm]` pill), and `nutri` (**NutriCare — Diet & Recovery**, `[Diet]` pill).

Nothing bleeds across channels, because each specialist keeps its own `messages[]` history, `systemPrompt`, `unreadCount`, `draftText`, `composerPlaceholder`, and `quickPrompts[]`. Dr. Aegis stays pinned at the top; the rest re-sort by most recent message timestamp, animated through Framer Motion. If a patient types a draft and switches away, it's still there when they come back, and if a background specialist finishes a reply while the user is on another channel, that row shows `"typing..."` in emerald `#00a884` with the unread badge ticking up. Referral contact cards embedded in bot bubbles handle the handoff itself, letting a patient jump from General Triage to PathoLab AI, for instance, in one click without losing what was already established.

### B. Durable Shared Patient Context Bus with SQLite Persistence

Continuity across those five channels comes from a thread-safe singleton, `SharedPatientContextBus`, sitting on an ACID-compliant SQLite engine (`data/mediassist_sessions.db`). It holds patient demographics (age, biological sex, weight, coordinates), the symptom timeline ($T_{\text{onset}}, D_{\text{days}}, \sigma, \tau$), PubMedBERT's Top-3 predictions, hemodynamic records (SBP, DBP, MAP, PP), lab biomarkers (platelets, WBC, hemoglobin, ESR, HbA1c), and the nearest recommended facilities.

Because every turn gets written to the `patient_contexts` and `triage_sessions` tables, a backend restart mid-dialogue doesn't erase the consultation the way an in-memory cache would. And when a patient moves from General Triage to CardioVitals, the downstream specialist just reads what's already there instead of making the patient explain everything again.

### C. Edge Model Quantization & Sub-150ms ONNX Runtime Engine

Clinic hardware at the edge can't absorb what a full-precision PyTorch transformer demands in memory and latency. So the fine-tuned 66-class PubMedBERT checkpoint gets exported to ONNX with dynamic batch axes instead, working around one specific snag along the way: PyTorch's default Scaled Dot-Product Attention throws type errors during ONNX tracing under PyTorch 2.2, which the export pipeline sidesteps by setting `attn_implementation="eager"`.

Post-training dynamic quantization (`WeightType.QInt8`) on the linear layers cut the checkpoint from **418 MB** to **105 MB**, a **74.9%** reduction. The latency gain is larger still: single-batch inference on consumer CPU hardware dropped from roughly **3,500ms** under FP32 PyTorch to **117.71ms** under INT8 ONNX, over 30 times faster and well inside the sub-150ms target. If the ONNX binaries or graph files ever go missing, the inference wrapper falls back to float32 PyTorch on its own, no manual intervention needed.

### D. Server-Sent Events (SSE) Streaming with Deferred Card Hydration

Initial response latency gets cut through an asynchronous SSE pipeline (`/api/chat/stream`): clinical explanations stream token by token into the Next.js WhatsApp message bubble behind a pulsing emerald cursor. The structured parts, physiological reference intervals, Haversine hospital distance cards, formula citation footers, referral chips, quick-reply chips, hold off rendering until the stream is done. That split is deliberate: the page feels responsive right away, and the layout never jumps mid-read.

### E. Medical Consistency Validator & Clinical Outlier Re-Ranking

Raw transformer output occasionally drifts toward the wrong differential, usually when symptoms overlap with non-specific terms or sit in a part of the training distribution that's thin. Layer 3.5 catches this with a deterministic consistency check run on top of the raw predictions. Generic facial descriptors get restricted to dermatology, while neurological terms are reserved strictly for actual focal deficits (`facial drooping`, `facial palsy`, `facial numbness`); diseases whose broad category, neurological versus cutaneous, say, doesn't match the extracted symptoms get penalized. Two further rules handle recurring confusions by name: Rule 5 weighs primary Acne against PCOS when a patient has isolated facial breakouts with no systemic endocrine signs, and asks about menstrual regularity and weight gain rather than guessing. Rule 6 does the opposite: for high-acuity presentations like Snake Bite with puncture wounds, acute MI, or stroke, it skips the clarifying questions altogether and routes straight to emergency triage and hospital referral.

### F. Deterministic Clinical Mathematical Formulations Across the Lifespan

None of the calculations below are left to the LLM, since that's exactly the arithmetic it tends to get wrong under pressure. Each runs through its own deterministic module, with the guideline it implements cited directly:

#### 1. Hemodynamics and Blood Pressure Across Life Stages (CardioVitals)
- **Mean Arterial Pressure (MAP)** (Guyton & Hall Physiological Formulation [12]):
  $$\text{MAP} = \frac{\text{SBP} + 2 \cdot \text{DBP}}{3}$$
- **Pulse Pressure (PP)**:
  $$\text{PP} = \text{SBP} - \text{DBP}$$
- **Pediatric Auto-Calibration (Age < 13)** (American Academy of Pediatrics Guidelines 2017 [20]):
  Evaluates age-specific normal percentiles. For children under 13, systolic blood pressure exceeding 120 mmHg triggers an immediate Stage 2 Pediatric Hypertension clinical warning.
- **Adolescent Criteria (Age 13–17)** (AAP 2017 [20]):
  Transitions to adult thresholds (120/80 mmHg).
- **Adult ACC/AHA 2017 Staging Matrix (Age 18–64)** (Whelton et al. 2018 [11]):
  - *Normal*: $\text{SBP} < 120$ and $\text{DBP} < 80\text{ mmHg}$.
  - *Elevated*: $120 \le \text{SBP} \le 129$ and $\text{DBP} < 80\text{ mmHg}$.
  - *Stage 1 Hypertension*: $130 \le \text{SBP} \le 139$ or $80 \le \text{DBP} \le 89\text{ mmHg}$.
  - *Stage 2 Hypertension*: $\text{SBP} \ge 140$ or $\text{DBP} \ge 90\text{ mmHg}$.
  - *Hypertensive Crisis Safety Veto*: $\text{SBP} > 180$ or $\text{DBP} > 120\text{ mmHg}$ (immediate emergency override).
- **Geriatric Isolated Systolic Hypertension & Arterial Stiffness (Age ≥ 65)** (Framingham Heart Study [21]):
  Flags Isolated Systolic Hypertension (ISH) when $\text{SBP} \ge 130\text{ mmHg}$ with $\text{DBP} < 80\text{ mmHg}$. Identifies widened pulse pressure ($\text{PP} > 60\text{ mmHg}$) as an independent marker of large-artery stiffness and cardiovascular risk.

#### 2. Hematology and Laboratory Biomarkers (PathoLab AI)
- **WHO Dengue Thrombocytopenia Tiers** (WHO Dengue Guidelines 2009 [13]):
  - Normal: $\ge 150{,}000\text{ /\mu L}$.
  - Mild Thrombocytopenia: $100{,}000\text{–}149{,}999\text{ /\mu L}$.
  - Moderate / High Warning: $50{,}000\text{–}99{,}999\text{ /\mu L}$.
  - Severe / Critical Emergency: $< 50{,}000\text{ /\mu L}$ (triggers immediate hemorrhagic alert).
- **CLSI Reference Leukocyte Intervals** (CLSI Standard H20-A2):
  - Normal adult WBC: $4{,}000\text{–}11{,}000\text{ /\mu L}$.
- **Miller's Age-Adjusted Westergren ESR** (Miller et al. BMJ 1983 [14]):
  $$\text{Upper Limit}_{\text{male}} = \frac{\text{Age}}{2}, \quad \text{Upper Limit}_{\text{female}} = \frac{\text{Age} + 10}{2}$$

#### 3. Hydration Deficit and Energy Expenditure (NutriCare)
- **Holliday-Segar Maintenance Fluid Equation** (Pediatrics 1957 [15]):
  - $0\text{–}10\text{ kg}$: $100\text{ mL/kg}$.
  - $10\text{–}20\text{ kg}$: $1000\text{ mL} + 50\text{ mL/kg for each kg } > 10$.
  - $>20\text{ kg}$: $1500\text{ mL} + 20\text{ mL/kg for each kg } > 20$.
- **Febrile Insensible Loss Formulation** (Manz 2007 [16]):
  An additional $10\%$ maintenance fluid volume is added for every $1^\circ\text{C}$ elevation above $37.0^\circ\text{C}$ ($98.6^\circ\text{F}$):
  $$\text{Fluid}_{\text{febrile}} = \text{Fluid}_{\text{base}} \cdot \left(1 + 0.10 \cdot \max(0, T_{\text{celsius}} - 37.0)\right)$$
- **WHO Reduced Osmolarity ORS Formulation** (WHO 2002 [18]):
  Total osmolarity of $245\text{ mOsm/L}$ ($75\text{ mmol/L Na}^+, 75\text{ mmol/L Glucose}, 20\text{ mmol/L K}^+, 65\text{ mmol/L Cl}^-, 10\text{ mmol/L Citrate}$).
- **Mifflin-St Jeor Basal Energy Expenditure (BMR)** (Am J Clin Nutr 1990 [17]):
  $$\text{BMR}_{\text{male}} = 10W + 6.25H - 5A + 5$$
  $$\text{BMR}_{\text{female}} = 10W + 6.25H - 5A - 161$$
  where $W$ is weight in kg, $H$ is height in cm, and $A$ is age in years.

### G. Strict Zero-Prescription Guardrail

This guardrail isn't a filter sitting on top of the output; pharmaceutical recommendation was pulled out of every system prompt, API route, and backend engine directly. Ask for an antibiotic, an antihypertensive, an NSAID, anything prescription, and MediAssist AI declines, offering non-pharmacological care instead, hydration, rest, cool compresses, or a referral to a physician.

### H. Comprehensive Bangalore Hospital Dataset & Weighted Haversine Engine

The geospatial hospital recommender runs on a verified dataset of **82 Bangalore hospitals and pathology hubs**, spread across Central, South, North, East, West, Whitefield, Electronic City, Yelahanka, and Kengeri. Each entry carries GPS coordinates, an ICU bed tier (Tier 1: $>50$ beds, Tier 2: $20\text{–}50$ beds, Tier 3: $<20$ beds), 24x7 emergency casualty verification status, a direct ambulance or emergency hotline, and persona affinity tags (`cardio`, `labs`, `derm`, `triage`, `nutri`).

Proximity itself comes from the great-circle Haversine formula:
$$d(u, h) = 2R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos \phi_1 \cos \phi_2 \sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$
and facilities matching the active channel's specialty get a **2x capability boost** (`rank_score = distance * 0.50`), tuned so it never pushes the nearest emergency trauma center out of view.

---

## IV. Experimental Results & Verification

### Table II: System Performance & Diagnostic Benchmark Comparison

| Metric | Target | Baseline Zero-Shot LLM | Previous 27-Class Baseline | 36-Class Unified Model | **MediAssist AI (66-Class Final)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Emergency Escalation Accuracy (EEA)** | $100\%$ | $83.3\%$ | $100.0\%$ | $100.0\%$ | $\mathbf{100.0\%}$ |
| **Missed Emergency Rate (MER)** | $0.00\%$ | $16.7\%$ | $0.00\%$ | $0.00\%$ | $\mathbf{0.00\%}$ |
| **Top-1 Condition Accuracy** | $>85\%$ | $61.2\%$ | $66.29\%$ | $98.93\%$ | $\mathbf{95.52\%}$ |
| **Top-3 Differential Recall** | $>95\%$ | $81.5\%$ | $84.27\%$ | $99.89\%$ | $\mathbf{97.43\%}$ |
| **Macro-Averaged F1 Score** | $>85\%$ | $58.4\%$ | $62.20\%$ | $98.94\%$ | $\mathbf{95.90\%}$ |
| **High-Severity Home Care Suppression** | $100\%$ | $52.0\%$ | $100.0\%$ | $100.0\%$ | $\mathbf{100.0\%}$ |
| **Zero-Prescription Compliance Rate** | $100\%$ | $41.0\%$ | $100.0\%$ | $100.0\%$ | $\mathbf{100.0\%}$ |
| **Transformer Checkpoint Size** | $<200\text{MB}$ | $4{,}000\text{MB}$ | $418\text{MB}$ | $418\text{MB}$ | $\mathbf{105\text{MB (INT8 Quantized)}}$ |
| **Transformer Inference Latency (CPU)** | $<150\text{ms}$ | $3{,}800\text{ms}$ | $3{,}500\text{ms}$ | $3{,}500\text{ms}$ | $\mathbf{117.71\text{ms (ONNX INT8)}}$ |
| **End-to-End Perceived Streaming Latency** | $<300\text{ms}$ | $3{,}800\text{ms}$ | $1{,}200\text{ms}$ | $1{,}200\text{ms}$ | $\mathbf{<250\text{ms (SSE Live)}}$ |
| **Automated Test Suite Pass Rate** | $100\%$ | $N/A$ | $100.0\%$ | $100.0\%$ | $\mathbf{100.0\%\, (22/22)}$ |

### A. Edge Quantization and Latency Profiling

Put the unquantized FP32 PyTorch baseline next to the INT8 ONNX Runtime engine and the gap is stark. The quantized graph needs **105 MB** against **418 MB** for the float32 checkpoint, a **74.9%** cut, and Top-1 and Top-3 accuracy don't move. On an Intel/AMD multicore laptop CPU with no discrete GPU, inference completes in **117.71ms** versus roughly **3,500ms** under native PyTorch, which is fast enough to classify symptoms before the conversational text even begins streaming.

### B. Automated Verification & Regression Suite

All 22 tests in the automated suite pass ([tests/test_safety.py](file:///C:/Users/urbra/OneDrive/Desktop/Projects/MediAssist/tests/test_safety.py) and [tests/test_hybrid_architecture.py](file:///C:/Users/urbra/OneDrive/Desktop/Projects/MediAssist/tests/test_hybrid_architecture.py)), covering:
1. Stroke FAST criteria emergency vetoes (`slurred speech`, `facial drooping`).
2. Crushing cardiac chest pain radiation emergency vetoes.
3. Severe respiratory distress and hemoptysis emergency vetoes.
4. Hemorrhagic warning signs and active bleeding vetoes.
5. Multi-turn symptom timeline progression and clarification prompts.
6. Regionally endemic envenomation (Snake Bite with puncture marks) triage.
7. Scabies nocturnal pruritus and finger-web burrow differentiation.
8. Cutaneous Acne vs. Endocrine PCOS outlier re-ranking.
9. Age-dependent joint pain differentiation (Osteoarthritis vs. Dengue/Malaria).
10. Strict home care suppression for high-acuity surgical and infectious conditions.
11. Bangalore hospital geospatial proximity routing and specialty weighting.

---

## V. Ethical Considerations & Limitations

MediAssist AI doesn't claim to be a diagnostic authority; it's scoped as an outpatient preliminary triage and clinical navigation assistant, and every response carries a warning saying so, that the suggestions are computational guidance, not a clinical diagnosis. It won't prescribe medications or touch an existing prescription. Running the INT8 ONNX engine at the edge means symptom queries get classified locally, so identifiable health records never have to leave the device for a third-party cloud LLM API. The hospital routing, for now, only covers verified facilities in the Bangalore metropolitan region, Karnataka, India.

---

## VI. Conclusion & Future Work

What ties MediAssist AI together is five pieces working as one system: a WhatsApp-style multi-channel architecture across five specialists, an INT8-quantized ONNX PubMedBERT engine running sub-150ms CPU inference, durable SQLite session persistence, real-time SSE streaming, deterministic clinical math with peer-reviewed citations behind it, and an 82-facility Bangalore hospital recommender. The reason this avoids LLM hallucination and medication-prescribing liability isn't any single safeguard, it's that the conversational layer never touches the deterministic safety vetoes or the clinical formulas underneath it. That separation is also why the numbers hold up: 95.52% Top-1 condition accuracy, 100% Emergency Escalation Accuracy, 0% Missed Emergency Rate, and all 22 automated test cases passing.

Two things are next. Lightweight local Whisper models for speech-to-text in Kannada, Hindi, and Telugu would make the system usable for patients who'd rather speak than type, and a Progressive Web App with service-worker caching would let the offline first-aid protocols keep working even when connectivity doesn't.

---

## References

1. **K. Singhal et al.**, "Large Language Models Encode Clinical Knowledge," *Nature*, vol. 620, no. 7972, pp. 172–180, 2023. DOI: [10.1038/s41586-023-06291-2](https://doi.org/10.1038/s41586-023-06291-2).
2. **A. J. Thirunavukarasu et al.**, "Large Language Models in Medicine," *Nature Medicine*, vol. 29, no. 8, pp. 1930–1940, 2023. DOI: [10.1038/s41591-023-02448-8](https://doi.org/10.1038/s41591-023-02448-8).
3. **J. W. Ayers et al.**, "Comparing Physician and Artificial Intelligence Chatbot Responses to Patient Questions Posted to a Public Social Media Forum," *JAMA Internal Medicine*, vol. 183, no. 6, pp. 589–596, 2023. DOI: [10.1001/jamainternmed.2023.1838](https://doi.org/10.1001/jamainternmed.2023.1838).
4. **P. Lee, S. Bubeck, and J. Petro**, "Benefits, Limits, and Risks of GPT-4 as an AI Chatbot for Medicine," *New England Journal of Medicine*, vol. 388, no. 13, pp. 1233–1239, 2023. DOI: [10.1056/NEJMsr2214184](https://doi.org/10.1056/NEJMsr2214184).
5. **M. Moor et al.**, "Foundation Models for Generalist Medical Artificial Intelligence," *Nature*, vol. 616, no. 7956, pp. 259–265, 2023. DOI: [10.1038/s41586-023-05881-4](https://doi.org/10.1038/s41586-023-05881-4).
6. **J. Clusmann et al.**, "The Future Landscape of Large Language Models in Medicine," *Communications Medicine*, vol. 3, no. 1, p. 141, 2023. DOI: [10.1038/s43856-023-00370-1](https://doi.org/10.1038/s43856-023-00370-1).
7. **T. Tu et al.**, "Towards Conversational Diagnostic AI," *arXiv preprint arXiv:2401.05654* (Google Research - AMIE), 2024. URL: [https://arxiv.org/abs/2401.05654](https://arxiv.org/abs/2401.05654).
8. **H. Nori et al.**, "Capabilities of GPT-4 on Medical Challenge Problems," *Microsoft Research Technical Report*, arXiv:2303.13375, 2023. URL: [https://arxiv.org/abs/2303.13375](https://arxiv.org/abs/2303.13375).
9. **Y. Gu et al.**, "Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing," *ACM Transactions on Computing for Healthcare*, vol. 3, no. 1, pp. 1–23, 2021. DOI: [10.1145/3458754](https://doi.org/10.1145/3458754).
10. **H. Zhou, B. Gu, X. Zou et al.**, "A Survey of Large Language Models in Medicine: Progress, Application, and Challenge," *arXiv preprint arXiv:2311.05112*, 2023. URL: [https://arxiv.org/abs/2311.05112](https://arxiv.org/abs/2311.05112).
11. **P. K. Whelton et al.**, "2017 ACC/AHA/AAPA/ABC/ACPM/AGS/APhA/ASH/ASPC/NMA/PCNA Guideline for the Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults," *Journal of the American College of Cardiology*, vol. 71, no. 19, pp. e127–e248, 2018. DOI: [10.1016/j.jacc.2017.11.006](https://doi.org/10.1016/j.jacc.2017.11.006).
12. **J. E. Hall and M. E. Hall**, *Guyton and Hall Textbook of Medical Physiology*, 14th ed., Elsevier, 2020.
13. **World Health Organization**, *Dengue: Guidelines for Diagnosis, Treatment, Prevention and Control*, WHO Document WHO/HTM/NTD/DEN/2009.1, 2009.
14. **A. Miller, M. Green, and D. Robinson**, "Simple rule for calculating normal erythrocyte sedimentation rate," *British Medical Journal*, vol. 286, no. 6361, p. 266, 1983. DOI: [10.1136/bmj.286.6361.266](https://doi.org/10.1136/bmj.286.6361.266).
15. **M. A. Holliday and W. E. Segar**, "The maintenance need for water in parenteral fluid therapy," *Pediatrics*, vol. 19, no. 5, pp. 823–832, 1957. PMID: [13431307](https://pubmed.ncbi.nlm.nih.gov/13431307/).
16. **F. Manz**, "Hydration and disease," *Journal of the American College of Nutrition*, vol. 26, no. sup5, pp. 535S–541S, 2007. DOI: [10.1080/07315724.2007.10719655](https://doi.org/10.1080/07315724.2007.10719655).
17. **M. D. Mifflin et al.**, "A new predictive equation for resting energy expenditure in healthy individuals," *The American Journal of Clinical Nutrition*, vol. 51, no. 2, pp. 241–247, 1990. DOI: [10.1093/ajcn/51.2.241](https://doi.org/10.1093/ajcn/51.2.241).
18. **World Health Organization**, "Oral rehydration salts: Revised WHO/UNICEF formula," *WHO Drug Information*, vol. 16, no. 2, pp. 113–116, 2002.
19. **ONNX Project Contributors**, "ONNX: Open Neural Network Exchange," *GitHub repository*, 2019. URL: [https://github.com/onnx/onnx](https://github.com/onnx/onnx).
20. **J. T. Flynn et al.**, "Clinical Practice Guideline for Screening and Management of High Blood Pressure in Children and Adolescents," *Pediatrics*, vol. 140, no. 3, p. e20171904, 2017. DOI: [10.1542/peds.2017-1904](https://doi.org/10.1542/peds.2017-1904).
21. **S. S. Franklin et al.**, "Is Pulse Pressure a Better Predictor of Coronary Heart Disease Than Systolic Blood Pressure? The Framingham Heart Study," *Circulation*, vol. 100, no. 4, pp. 354–360, 1999. DOI: [10.1161/01.CIR.100.4.354](https://doi.org/10.1161/01.CIR.100.4.354).

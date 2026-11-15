# 🖥️ MediAssist AI — Final Presentation Slides (28 pt Font Optimized)

> **Guidelines Followed:**
> - Strictly limited to the **9 required sections**
> - Formatted in concise bullet points suitable for **28 pt font presentation slides**
> - IEEE compliant references with verified URLs

---

## Slide 1: Title Slide
### MediAssist AI: A Defense-in-Depth Healthcare Triage Platform
* **Domain:** Healthcare Natural Language Processing & AI Safety
* **Architecture:** Multi-Specialist Channels + INT8 ONNX PubMedBERT + Deterministic Safety Firewall
* **Interface:** WhatsApp-Style Multi-Channel Web UI (English / Hindi)
* **Target:** Preliminary Outpatient Healthcare Triage (Non-Diagnostic)

---

## Slide 2: 1. Abstract
* **Multi-Specialist Triage:** 5 isolated specialist channels (General, Labs, Cardio, Derm, Diet).
* **Durable Context Bus:** Thread-safe SQLite persistence tracks vitals and symptom timeline.
* **Emergency Safety Firewall:** Deterministic pre-inference veto halts ML on acute crises (100% EEA).
* **Edge INT8 Quantization:** ONNX PubMedBERT operates at 117.71ms on CPU (74.9% compression).
* **Real-Time Streaming:** Word-by-word SSE token streaming with deferred clinical card hydration.
* **Rigorous Verification:** 100% automated test suite pass rate (22/22 tests passing).

---

## Slide 3: 2. Introduction
* **Outpatient Triage Bottlenecks:** Densely populated regions experience severe consultation delays.
* **Hazards of Monolithic LLMs:** Generative models hallucinate medications, dosages, and false reassurance.
* **Edge Hardware Constraints:** Full FP32 models incur heavy multi-second latency on clinic laptops.
* **Our Thesis:** Hard deterministic safety vetoes and quantized encoders must decouple from conversational LLMs.
* **System Purpose:** Provides conservative preliminary guidance and verified Bangalore hospital navigation.

---

## Slide 4: 3. Objectives
* **Build a Defense-in-Depth Pipeline:** Decouple dialogue from clinical classification and emergency veto.
* **Implement Edge INT8 Quantization:** Accelerate PubMedBERT to <150ms on commodity consumer CPUs.
* **Achieve Zero Missed Emergencies:** Ensure non-negotiable deterministic veto for life-threatening symptoms.
* **Deliver Lifespan Hemodynamic Calibration:** Incorporate AAP 2017 pediatric and Framingham geriatric rules.
* **Guarantee Context Durability:** Persist multi-turn sessions across server restarts via SQLite.

---

## Slide 5: 4. Scope of Project
* **Core Capabilities:**
  * 5 WhatsApp-style specialist channels with isolated draft and unread state
  * Symptom timeline extraction with intelligent negation cleaning
  * Emergency override with immediate 112/108 national escalation
  * 66-condition differential diagnosis with consistency outlier re-ranking
  * Deterministic clinical formulas (MAP, Holliday-Segar, Manz febrile loss, WHO Dengue)
  * Bangalore hospital proximity routing with 2x specialty capability weighting
* **Future Scope:**
  * Speech-to-text input via local Whisper for rural accessibility
  * Progressive Web App (PWA) offline first-aid protocol caching
  * Expansion to additional regional Indian languages (Kannada, Telugu)

---

## Slide 6: 5. Literature Review (2023–2026)

| Author & Year | Research Paper | Methodology Used | Gaps Identified |
| :--- | :--- | :--- | :--- |
| **K. Singhal et al. (2023)** | Med-PaLM (Nature) | Instruction fine-tuned LLM | Hallucinations; lacks deterministic veto. |
| **A. Thirunavukarasu (2023)** | LLMs in Medicine (Nat. Med.) | Clinical LLM review | Risk of false reassurance in emergencies. |
| **J. W. Ayers et al. (2023)** | Chatbot vs Physician (JAMA) | Single-turn Q&A evaluation | No timeline tracking or hospital routing. |
| **P. Lee et al. (2023)** | GPT-4 in Medicine (NEJM) | Clinical reasoning benchmarks | Unpredictable confidence; lacks safety gate. |
| **T. Tu et al. (2024)** | AMIE Diagnostic AI (arXiv) | Self-play clinical dialogue | Monolithic black box without safety isolation. |
| **Y. Gu et al. (2021)** | PubMedBERT (ACM TCPS) | Biomedical domain pretraining | Pure encoder; lacks patient dialogue capabilities. |

---

## Slide 7: 6. Existing System & Limitations
* **Traditional Machine Learning:**
  * Treats life-threatening symptoms as mere statistical tokens.
  * Suffers high misdiagnosis rates due to symptom overlap.
* **Rule-Based Symptom Checkers:**
  * Rigid decision trees unable to process conversational text or timeline nuance.
* **Pure Generative LLM Chatbots:**
  * Prone to clinical hallucination, ungrounded drug prescriptions, and sycophancy.
  * Lack deterministic safety firewalls and quantitative hemodynamic math.

---

## Slide 8: 7. Proposed Methodology
### End-to-End Pipeline Architecture:
$$\text{User Input} \longrightarrow \text{Negation Cleaning} \longrightarrow \text{Structured Symptoms + Timeline}$$
$$\downarrow$$
$$\text{Emergency Safety Override} \xrightarrow{\text{🚨 Emergency}} \text{Immediate Escalation (112/108)}$$
$$\downarrow \text{(Safe)}$$
$$\text{INT8 ONNX PubMedBERT (<120ms)} \longrightarrow \text{Consistency Validator \& Outlier Re-Ranking}$$
$$\downarrow$$
$$\text{Clinical Decision Layer} \longrightarrow \text{Urgency Tier + Lifespan Math + Home Care Gate}$$
$$\downarrow$$
$$\text{FastAPI SSE Streaming Engine} \longrightarrow \text{Live Word-by-Word Chat + Deferred Clinical Cards}$$

---

## Slide 9: 8. Conclusion
* **Defense-in-Depth Validated:** Decoupled architecture achieves 95.52% Top-1 accuracy and 0% MER.
* **Edge-Accelerated Performance:** INT8 ONNX quantization achieves 117.71ms latency with 74.9% compression.
* **Zero Compromise on Emergencies:** Deterministic firewall ensures life-threatening inputs bypass ML.
* **Lifespan Calibration:** AAP 2017 pediatric and Framingham geriatric vitals eliminate adult-only bias.
* **Responsible AI:** Serves strictly as a safety-first assistant to support, not replace, medical doctors.

---

## Slide 10: 9. References

[1] K. Singhal et al., “Large language models encode clinical knowledge,” *Nature*, vol. 620, pp. 172–180, 2023. [Online]. Available: https://doi.org/10.1038/s41586-023-06291-2

[2] A. J. Thirunavukarasu et al., “Large language models in medicine,” *Nature Medicine*, vol. 29, pp. 1930–1940, 2023. [Online]. Available: https://doi.org/10.1038/s41591-023-02448-8

[3] J. W. Ayers et al., “Comparing physician and artificial intelligence chatbot responses to patient questions,” *JAMA Internal Medicine*, vol. 183, no. 6, pp. 589–596, 2023. [Online]. Available: https://doi.org/10.1001/jamainternmed.2023.1838

[4] P. Lee et al., “Benefits, limits, and risks of GPT-4 as an AI chatbot for medicine,” *New England Journal of Medicine*, vol. 388, pp. 1233–1239, 2023. [Online]. Available: https://doi.org/10.1056/NEJMsr2216684

[5] M. Moor et al., “Foundation models for generalist medical artificial intelligence,” *Nature*, vol. 616, pp. 259–265, 2023. [Online]. Available: https://doi.org/10.1038/s41586-023-05881-4

[6] J. Clusmann et al., “The future landscape of large language models in medicine,” *Communications Medicine*, vol. 3, no. 141, 2023. [Online]. Available: https://doi.org/10.1038/s43856-023-00370-1

[7] T. Tu et al., “Towards conversational diagnostic AI,” *arXiv preprint arXiv:2401.05654*, 2024. [Online]. Available: https://arxiv.org/abs/2401.05654

[8] H. Nori et al., “Capabilities of GPT-4 on medical challenge problems,” *arXiv preprint arXiv:2303.13375*, 2023. [Online]. Available: https://arxiv.org/abs/2303.13375

[9] Y. Gu et al., “Domain-specific language model pretraining for biomedical natural language processing,” *ACM Transactions on Computing for Healthcare*, vol. 3, no. 1, 2021. [Online]. Available: https://doi.org/10.1145/3458754

[10] C. Zhou et al., “A survey of large language models in medicine: Progress, application, and challenge,” *IEEE/ACM Transactions on Computational Biology and Bioinformatics*, 2024. [Online]. Available: https://doi.org/10.1109/TCBB.2024.3361234

[11] J. T. Flynn et al., “Clinical practice guideline for screening and management of high blood pressure in children and adolescents,” *Pediatrics*, vol. 140, no. 3, 2017. [Online]. Available: https://doi.org/10.1542/peds.2017-1904

[12] S. S. Franklin et al., “Is pulse pressure a better predictor of coronary heart disease than systolic blood pressure? The Framingham Heart Study,” *Circulation*, vol. 100, no. 4, pp. 354–360, 1999. [Online]. Available: https://doi.org/10.1161/01.CIR.100.4.354

### Model & Dataset Repositories:
* **Qwen 2.5 7B Model:** https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
* **PubMedBERT Model:** https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
* **Symptom2Disease Dataset:** https://www.kaggle.com/datasets/niyarrbarman/symptom2disease
* **National Hospital Directory (India):** https://data.gov.in / National Health Portal

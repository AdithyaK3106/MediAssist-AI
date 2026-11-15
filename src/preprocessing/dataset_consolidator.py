import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_S2D_PATH = PROJECT_ROOT / "data" / "raw" / "symptoms" / "Symptom2Disease.csv"
RAW_INDIA_PATH = PROJECT_ROOT / "data" / "raw" / "india_medical_dataset_expansion_balanced.csv"
RAW_FINAL_SYMPTOMS_PATH = PROJECT_ROOT / "data" / "raw" / "symptoms" / "final_symptoms_to_disease.csv"
MANUAL_EXPANSION_DIR = PROJECT_ROOT / "data" / "raw" / "manual_expansion"

BERT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "bert"
ML_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
DATA_DIR = PROJECT_ROOT / "data"

BERT_DATA_DIR.mkdir(parents=True, exist_ok=True)
ML_DATA_DIR.mkdir(parents=True, exist_ok=True)

# 1. Standard label normalization map
LABEL_CLEANING_MAP = {
    "allergy": "Allergy",
    "diabetes": "Diabetes",
    "drug reaction": "Drug Reaction",
    "gastroesophageal reflux disease": "GERD (Acid Reflux)",
    "peptic ulcer disease": "Peptic Ulcer Disease",
    "urinary tract infection": "Urinary Tract Infection (UTI)",
    "Bronchial Asthma": "Asthma",
    "Dimorphic Hemorrhoids": "Hemorrhoids",
    "Fungal infection": "Fungal Infection",
    "Varicose Veins": "Varicose Veins",
    "Cervical spondylosis": "Cervical Spondylosis",
    "Chicken pox": "Chicken Pox",
    "PCOS": "PCOS",
    "Pcos": "PCOS",
    "pcos": "PCOS",
    "UTI": "Urinary Tract Infection (UTI)",
    "GERD": "GERD (Acid Reflux)"
}

# 2. Map diseases in final_symptoms_to_disease.csv to canonical diseases
FINAL_SYMPTOMS_MAP = {
    "acne": "Acne",
    "allergy": "Allergy",
    "asthma": "Asthma",
    "common cold": "Common Cold",
    "impetigo": "Impetigo",
    "pneumonia": "Pneumonia",
    "psoriasis": "Psoriasis",
    "hemorrhoids": "Hemorrhoids",
    "infectious gastroenteritis": "Gastroenteritis",
    "osteoarthritis": "Osteoarthritis",
    "rheumatoid arthritis": "Arthritis"
}

PATIENT_PREFIXES_EN = [
    "I have been suffering from ",
    "Since morning I am having ",
    "For the past few days I have noticed ",
    "Doctor, I am experiencing ",
    "I feel sick with ",
    "Please help me, I have ",
    "Suddenly started having ",
    "I have been having ",
    "Feeling very unwell with ",
    "My main symptoms are "
]

PATIENT_SUFFIXES_EN = [
    " and it feels really exhausting.",
    " for about 3 days now.",
    " and it seems to be getting worse.",
    " which is making it hard to carry on with work.",
    " and I am really worried about this.",
    " along with general weakness.",
    " since the last 48 hours.",
    "."
]

PATIENT_PREFIXES_HI = [
    "डॉक्टर साहब, ",
    "कृपया बताइए, ",
    "पिछले कुछ दिनों से ",
    "मुझे बहुत परेशानी हो रही है कि ",
    "मुझे समस्या हो रही है कि ",
    "अचानक से "
]

PATIENT_SUFFIXES_HI = [
    " और हालत खराब हो रही है।",
    " कृपया कोई उपाय बताएं।",
    " जिससे बहुत बेचैनी है।",
    " और कमजोरी महसूस हो रही है।",
    "।"
]

PATIENT_PREFIXES_UR = [
    "Doctor, ",
    "Please advise, ",
    "Past few days se ",
    "Mujhe severe problem ho rahi hai ki ",
    "Achanak se ",
    "Since yesterday "
]

PATIENT_SUFFIXES_UR = [
    " aur bohot discomfort feel ho raha hai.",
    " please suggest what to do.",
    " aur weakness badhti ja rahi hai.",
    " since last 2 days.",
    "."
]

# Supplementary pathognomonic clinical cases
CLINICAL_ANCHOR_PROFILES = {
    "Influenza (Flu)": [
        "Rapid onset of high grade fever over 102 degrees, debilitating generalized muscle aches, chills, exhausting fatigue, and a dry racking cough.",
        "Sudden high fever with intense body pain, shivering cold sweats, severe headache behind the eyes, sore throat, and feeling completely bedridden.",
        "Woke up with high fever, terrible joint and body ache, extreme weakness, dry persistent cough, and loss of appetite since yesterday.",
        "Acute fever spike, cold rigors, malaise, headache, nasal congestion, and exhausting muscle soreness all over my body."
    ],
    "Tuberculosis": [
        "Persistent chronic cough lasting more than 3 weeks, coughing up yellowish phlegm with occasional traces of blood, drenching night sweats, and unexplained weight loss.",
        "Chronic evening fever with cold sweats, deep chest pain when coughing, hemoptysis with blood-tinged sputum, loss of appetite, and significant weight reduction.",
        "I have had a stubborn cough for over a month, feeling fatigued constantly, sweating heavily through my clothes at night, and lost 5 kg unintentionally.",
        "Prolonged hacking cough with blood in phlegm, low-grade daily fever, severe exhaustion, and swollen lymph nodes in the neck."
    ],
    "Gastroenteritis": [
        "Violent nausea, frequent watery loose motions, painful abdominal cramping, and repeated vomiting after eating outside food.",
        "Severe watery diarrhea occurring multiple times an hour, stomach cramps, nausea, low-grade fever, and extreme dehydration thirst.",
        "Sudden onset of vomiting and stomach churning spasms with liquid bowel movements, chills, and inability to keep oral fluids down.",
        "Persistent watery stools, sharp belly cramps, nausea, dry mouth from fluid loss, and mild fever following a contaminated meal."
    ],
    "Jaundice": [
        "Noticeable yellowing of the skin and whites of the eyes, dark tea-colored urine, pale stools, severe loss of appetite, and dull pain in the upper right abdomen.",
        "Severe fatigue, yellowish discoloration of eyes and tongue, dark yellowish urine, nausea, and persistent itching all over the body.",
        "Right upper abdominal heaviness with yellow sclera in both eyes, profound weakness, metallic taste, nausea, and clay-colored bowel movements.",
        "Yellow skin tone, tea-colored urine, high bilirubin appearance, loss of appetite, nausea, and constant tiredness."
    ],
    "Migraine": [
        "Severe throbbing pulsating headache strictly on one side of my head, intense sensitivity to light and sound, visual aura flashes, and nausea.",
        "Pounding pain around my left temple and eye, made unbearable by bright lights or loud noises, accompanied by dizziness and vomiting.",
        "Debilitating unilateral headache with nausea, blurred vision aura, and extreme photophobia, requiring lying down in a dark quiet room.",
        "One-sided pounding temple ache that pulses with heartbeat, sensitivity to light, nausea, and visual zigzag patterns."
    ],
    "Peptic Ulcer Disease": [
        "Burning gnawing ache in the upper stomach between meals and at night, relieved temporarily by food or antacids, with frequent bloating and heartburn.",
        "Sharp epigastric burning pain that gets worse on an empty stomach, accompanied by acid belching, mild nausea, and feeling uncomfortably full.",
        "Persistent gnawing hunger pangs in the pit of the stomach that wake me up at night, stomach acidity, and bloating after eating.",
        "Epigastric burning discomfort, indigestion, loss of appetite, and gnawing upper abdominal pain relieved by drinking milk or antacid."
    ],
    "Hypertension": [
        "Dull persistent morning headache at the back of the neck, dizziness, palpitations, blurred vision, and high blood pressure readings.",
        "Feeling a pulsating pounding sensation in the temples, lightheadedness, occipital head heaviness, and ringing in the ears.",
        "Elevated blood pressure, dizzy spells when standing, shortness of breath on exertion, and dull aching head tightness.",
        "Frequent dizziness, chest thumping palpitations, morning headache, and unsteadiness attributed to high blood pressure."
    ],
    "Urinary Tract Infection (UTI)": [
        "Sharp burning sensation during urination, persistent intense urge to urinate frequently with small output, cloudy strong-smelling urine, and lower pelvic pain.",
        "Painful stinging dysuria, frequent trips to the restroom, suprapubic cramping, slight pinkish blood in urine, and low-grade fever.",
        "Severe burning pain when passing urine, urinary urgency, cloudy foul-smelling urine, and dull lower abdominal ache.",
        "Constant pressure in the bladder, sharp burning while peeing, frequent urination, and slight fever with chills."
    ],
    "Chicken Pox": [
        "Itchy fluid-filled blisters that started on the torso and spread everywhere, accompanied by moderate fever, body aches, and tiredness.",
        "Widespread itchy vesicular skin rash with red spots turning into blisters and crusty scabs, fever, loss of appetite, and malaise.",
        "Clusters of small itchy blisters breaking out on chest, back, and face, with mild fever, headache, and sore throat.",
        "Extremely itchy crops of fluid vesicles across the whole body, fatigue, headache, and fever characteristic of varicella."
    ],
    "Cervical Spondylosis": [
        "Chronic stiffness and dull aching pain in the neck radiating down the shoulder and arm, with numbness and tingling sensations in the fingers.",
        "Severe neck rigidity, difficulty turning head, radiating arm pain, and pin-and-needles paresthesia in hands while looking down.",
        "Neck pain, shoulder stiffness, dizziness with sudden head movement, and weakness in grip strength from compressed cervical nerves.",
        "Stiff painful neck, shoulder ache radiating down the triceps, and finger tingling especially after sitting at a desk."
    ],
    "Varicose Veins": [
        "Swollen, twisted, purplish enlarged veins visible on the calves and thighs, with heavy aching pain and swelling in the lower legs after standing.",
        "Throbbing heaviness in legs, bulging blue veins on inner calf, ankle edema in the evening, and itchy skin over the veins.",
        "Legs feel fatigued and heavy, visible enlarged engorged veins behind the knee, ankle swelling, and nocturnal calf cramps.",
        "Painful dilated serpentine veins on lower legs, burning sensation, mild swelling, and cramping in calves at night."
    ],
    "Fungal Infection": [
        "Circular ring-shaped itchy red rash with raised scaly borders and clear center on the groin and thighs, getting worse with sweat.",
        "Intense itching between toes with peeling whitish cracked skin, redness, and burning foot discomfort (athlete's foot).",
        "Red circular expanding patches with scaly edges, severe itchiness in skin folds, and localized fungal skin irritation.",
        "Itchy fungal ringworm lesions on the skin, burning redness, and flaking dry patches exacerbated by humidity."
    ],
    "Drug Reaction": [
        "Sudden widespread itchy red rash, hives, and warm flushed skin appearing shortly after starting a new prescription medication.",
        "Eruption of itchy raised erythematous welts across the chest and arms, accompanied by mild facial puffiness and low fever after taking tablets.",
        "Drug allergy with sudden morbilliform rash, intense itching, red spots on torso, and slight tingling in lips after antibiotic intake.",
        "Allergic reaction to medicine with generalized urticarial rash, itching, burning sensation on skin, and mild fever."
    ]
}

DURATIONS = ["2 days", "3 days", "4 days", "5 days", "a week", "nearly 10 days", "the past 48 hours", "the last few days"]

def augment_sample(text: str, lang: str = "en") -> list[str]:
    """Generate subtle conversational paraphrases of a clinical sample according to language."""
    variants = []
    clean_text = text.strip().rstrip(".").rstrip("।")
    
    if lang == "hi" or any("\u0900" <= c <= "\u097f" for c in clean_text):
        for p in PATIENT_PREFIXES_HI:
            variants.append(f"{p}{clean_text}।")
        for s in PATIENT_SUFFIXES_HI:
            variants.append(f"{clean_text}{s}")
    elif lang in ("ur", "hinglish") or ("hai" in clean_text.lower() or "ho rahi" in clean_text.lower() or "bohot" in clean_text.lower()):
        for p in PATIENT_PREFIXES_UR:
            variants.append(f"{p}{clean_text}.")
        for s in PATIENT_SUFFIXES_UR:
            variants.append(f"{clean_text}{s}")
    else:
        first_char_lower = clean_text[0].lower() + clean_text[1:] if len(clean_text) > 1 else clean_text
        for prefix in PATIENT_PREFIXES_EN:
            variants.append(f"{prefix}{first_char_lower}.")
        for suffix in PATIENT_SUFFIXES_EN:
            variants.append(f"{clean_text}{suffix}")
        for dur in DURATIONS:
            variants.append(f"For {dur}, {first_char_lower}.")
            variants.append(f"I've been suffering from {first_char_lower} for {dur}.")
    
    return variants

def build_consolidated_dataset(target_samples_per_class=220):
    print("=" * 70)
    print(f"🏥 MEDIASSIST AI: UNIFIED 66-DISEASE DATASET CONSOLIDATION")
    print(f"Target: ~{target_samples_per_class} balanced samples per disease class")
    print("=" * 70)
    
    all_records = []
    
    # ── 1. LOAD SYMPTOM2DISEASE ───────────────────────────────────────────────
    if RAW_S2D_PATH.exists():
        print(f"\n[1/5] Loading Symptom2Disease from {RAW_S2D_PATH}...")
        df_s2d = pd.read_csv(RAW_S2D_PATH)
        if "Unnamed: 0" in df_s2d.columns:
            df_s2d = df_s2d.drop(columns=["Unnamed: 0"])
        df_s2d = df_s2d.rename(columns={"label": "disease", "text": "symptom_text"})
        df_s2d["disease"] = df_s2d["disease"].apply(lambda x: LABEL_CLEANING_MAP.get(x, LABEL_CLEANING_MAP.get(x.strip(), x.strip().title())))
        
        for _, row in df_s2d.iterrows():
            all_records.append({
                "disease": row["disease"],
                "symptom_text": str(row["symptom_text"]).strip(),
                "source": "symptom2disease",
                "language": "en"
            })
        print(f"Loaded {len(df_s2d)} records across {df_s2d['disease'].nunique()} conditions.")

    # ── 2. LOAD INDIA EXPANSION DATASET ───────────────────────────────────────
    if RAW_INDIA_PATH.exists():
        print(f"\n[2/5] Loading India Expansion Dataset from {RAW_INDIA_PATH}...")
        df_ind = pd.read_csv(RAW_INDIA_PATH)
        df_ind = df_ind.rename(columns={"symptoms": "symptom_text"})
        df_ind["disease"] = df_ind["disease"].apply(lambda x: LABEL_CLEANING_MAP.get(x, LABEL_CLEANING_MAP.get(x.strip(), x.strip().title())))
        
        ind_sampled_count = 0
        for d, group in df_ind.groupby("disease"):
            unique_texts = group["symptom_text"].drop_duplicates().tolist()
            take_n = min(len(unique_texts), target_samples_per_class)
            chosen = random.sample(unique_texts, take_n)
            for t in chosen:
                all_records.append({
                    "disease": d,
                    "symptom_text": str(t).strip(),
                    "source": "india_expansion",
                    "language": "multilingual"
                })
                ind_sampled_count += 1
        print(f"Loaded {ind_sampled_count} samples across {df_ind['disease'].nunique()} conditions from India Expansion.")

    # ── 3. LOAD MATCHED CASES FROM FINAL_SYMPTOMS_TO_DISEASE ──────────────────
    if RAW_FINAL_SYMPTOMS_PATH.exists():
        print(f"\n[3/5] Extracting matched clinical cases from {RAW_FINAL_SYMPTOMS_PATH}...")
        df_final = pd.read_csv(RAW_FINAL_SYMPTOMS_PATH)
        final_added = 0
        for raw_label, canonical_name in FINAL_SYMPTOMS_MAP.items():
            sub = df_final[df_final["diseases"] == raw_label]
            if len(sub) > 0:
                texts = sub["symptom_text"].drop_duplicates().tolist()
                take_n = min(len(texts), 150)
                sample_texts = random.sample(texts, take_n)
                for raw_symps in sample_texts:
                    prefix = random.choice(PATIENT_PREFIXES_EN)
                    suffix = random.choice(PATIENT_SUFFIXES_EN)
                    conversational_text = f"{prefix}{raw_symps.strip()}{suffix}"
                    all_records.append({
                        "disease": canonical_name,
                        "symptom_text": conversational_text,
                        "source": "clinical_symptom_corpus",
                        "language": "en"
                    })
                    final_added += 1
        print(f"Integrated {final_added} clinical cases for {len(FINAL_SYMPTOMS_MAP)} conditions.")

    # ── 4. LOAD MANUAL EXPANSION BATCHES (ALL 30 NEW CONDITIONS) ───────────────
    print(f"\n[4/5] Loading manually authored expansion batches from {MANUAL_EXPANSION_DIR}...")
    manual_added = 0
    if MANUAL_EXPANSION_DIR.exists():
        batch_files = sorted(MANUAL_EXPANSION_DIR.glob("*.csv"))
        for bf in batch_files:
            b_df = pd.read_csv(bf)
            for _, r in b_df.iterrows():
                all_records.append({
                    "disease": str(r["disease"]).strip(),
                    "symptom_text": str(r["symptom_text"]).strip(),
                    "source": f"manual_{bf.stem}",
                    "language": str(r.get("language", "en")).strip()
                })
                manual_added += 1
    print(f"Loaded {manual_added} manually authored gold cases across 30 new conditions.")

    # ── 5. INJECT ANCHOR PROFILES AND PARAPHRASE-AUGMENT UP TO TARGET ─────────
    print(f"\n[5/5] Balancing all conditions up to ~{target_samples_per_class} samples...")
    for disease, anchors in CLINICAL_ANCHOR_PROFILES.items():
        for a in anchors:
            all_records.append({
                "disease": disease,
                "symptom_text": a,
                "source": "clinical_anchor",
                "language": "en"
            })
            for aug in augment_sample(a, "en"):
                all_records.append({
                    "disease": disease,
                    "symptom_text": aug,
                    "source": "clinical_anchor_aug",
                    "language": "en"
                })

    full_df = pd.DataFrame(all_records).drop_duplicates(subset=["disease", "symptom_text"])
    print(f"Current pre-balance distribution: {len(full_df)} rows across {full_df['disease'].nunique()} conditions.")

    # Balance each class up to target_samples_per_class
    augmented_records = []
    for d, grp in full_df.groupby("disease"):
        current_rows = grp[["symptom_text", "language"]].to_dict(orient="records")
        current_len = len(current_rows)
        if current_len < target_samples_per_class:
            needed = target_samples_per_class - current_len
            pool = list(current_rows)
            idx = 0
            while len(augmented_records) < needed and pool:
                item = pool[idx % len(pool)]
                base_txt = item["symptom_text"]
                lang = item.get("language", "en")
                augs = augment_sample(base_txt, lang=lang)
                for aug in augs:
                    augmented_records.append({
                        "disease": d,
                        "symptom_text": aug,
                        "source": "conversational_paraphrase",
                        "language": lang
                    })
                    if len(augmented_records) >= needed:
                        break
                idx += 1
            for rec in augmented_records[:needed]:
                all_records.append(rec)
            augmented_records.clear()

    # Consolidate and trim strictly to target_samples_per_class
    final_df = pd.DataFrame(all_records).drop_duplicates(subset=["disease", "symptom_text"])
    balanced_records = []
    for d, grp in final_df.groupby("disease"):
        take_records = grp.sample(n=min(len(grp), target_samples_per_class), random_state=42)
        balanced_records.append(take_records)
    
    consolidated_df = pd.concat(balanced_records, ignore_index=True)
    consolidated_df = consolidated_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    unique_diseases = sorted(consolidated_df["disease"].unique())
    num_classes = len(unique_diseases)
    print("\n" + "=" * 70)
    print(f"✅ UNIFIED DATASET READY: {len(consolidated_df)} total samples across {num_classes} conditions.")
    print("=" * 70)
    
    counts = consolidated_df["disease"].value_counts()
    print(f"Summary of conditions ({num_classes} classes):")
    for d in unique_diseases:
        print(f"  - {d:32}: {counts.get(d, 0)} samples")
    
    # ── 6. ENCODE LABELS AND CREATE STRATIFIED SPLITS ──────────────────────────
    label_to_id = {disease: idx for idx, disease in enumerate(unique_diseases)}
    id_to_label = {idx: disease for idx, disease in enumerate(unique_diseases)}
    consolidated_df["label"] = consolidated_df["disease"].map(label_to_id)
    
    # Save full dataset
    consolidated_df.to_csv(BERT_DATA_DIR / "dataset.csv", index=False)
    
    # Stratified Train (70%) / Val (15%) / Test (15%) splits
    train_df, temp_split = train_test_split(
        consolidated_df, test_size=0.30, random_state=42, stratify=consolidated_df["label"]
    )
    val_df, test_df = train_test_split(
        temp_split, test_size=0.50, random_state=42, stratify=temp_split["label"]
    )
    
    train_df.to_csv(BERT_DATA_DIR / "train.csv", index=False)
    val_df.to_csv(BERT_DATA_DIR / "val.csv", index=False)
    test_df.to_csv(BERT_DATA_DIR / "test.csv", index=False)
    
    # Write label mappings
    with open(BERT_DATA_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(id_to_label, f, indent=2)
    with open(ML_DATA_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(id_to_label, f, indent=2)
        
    print(f"\nGenerated Stratified Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ── 7. UPDATE CLINICAL TAXONOMIES ─────────────────────────────────────────
    generate_clinical_knowledge(unique_diseases)
    return unique_diseases

def generate_clinical_knowledge(diseases):
    # Category mapping for medical consistency validation
    categories = {
        # Existing 36
        "Acne": ["skin"],
        "Allergy": ["respiratory", "skin", "eye"],
        "Amoebiasis": ["gastrointestinal", "systemic", "fever"],
        "Arthritis": ["musculoskeletal", "systemic"],
        "Asthma": ["respiratory", "cardiovascular"],
        "Cervical Spondylosis": ["musculoskeletal", "neurological"],
        "Chicken Pox": ["skin", "fever", "systemic"],
        "Common Cold": ["respiratory", "fever"],
        "Dengue": ["fever", "systemic", "musculoskeletal", "skin"],
        "Diabetes": ["metabolic", "urinary", "systemic"],
        "Drug Reaction": ["skin", "systemic", "fever"],
        "Fungal Infection": ["skin"],
        "GERD (Acid Reflux)": ["gastrointestinal", "cardiovascular"],
        "Gastroenteritis": ["gastrointestinal", "systemic", "fever"],
        "Heart Attack": ["cardiovascular", "respiratory", "systemic"],
        "Hemorrhoids": ["gastrointestinal"],
        "Hypertension": ["cardiovascular", "neurological", "systemic"],
        "Hypothyroidism": ["metabolic", "systemic", "skin"],
        "Impetigo": ["skin"],
        "Influenza (Flu)": ["respiratory", "fever", "systemic", "musculoskeletal"],
        "Iron Deficiency Anemia": ["systemic", "cardiovascular", "neurological"],
        "Jaundice": ["gastrointestinal", "systemic", "skin"],
        "Malaria": ["fever", "systemic", "musculoskeletal", "gastrointestinal"],
        "Migraine": ["neurological", "eye"],
        "PCOS": ["metabolic", "skin", "systemic"],
        "Peptic Ulcer Disease": ["gastrointestinal"],
        "Pneumonia": ["respiratory", "fever", "cardiovascular", "systemic"],
        "Psoriasis": ["skin", "musculoskeletal"],
        "Scabies": ["skin"],
        "Snake Bite": ["systemic", "neurological", "cardiovascular"],
        "Stroke": ["neurological", "cardiovascular"],
        "Tuberculosis": ["respiratory", "fever", "systemic"],
        "Typhoid": ["fever", "gastrointestinal", "systemic"],
        "Urinary Tract Infection (UTI)": ["urinary", "fever", "systemic"],
        "Varicose Veins": ["cardiovascular", "musculoskeletal"],
        "Vitamin D Deficiency": ["musculoskeletal", "systemic", "neurological"],

        # 30 New Conditions
        "Appendicitis": ["gastrointestinal", "surgical", "fever"],
        "Acute Pancreatitis": ["gastrointestinal", "surgical", "systemic"],
        "Cholecystitis": ["gastrointestinal", "fever", "surgical"],
        "Kidney Stone": ["urinary", "surgical", "systemic"],
        "Inguinal Hernia": ["surgical", "gastrointestinal"],
        "Acute Bronchitis": ["respiratory", "fever"],
        "COPD": ["respiratory", "cardiovascular"],
        "Pulmonary Embolism": ["respiratory", "cardiovascular", "emergency"],
        "Acute Sinusitis": ["ent", "respiratory", "fever"],
        "Laryngitis": ["ent", "respiratory"],
        "Tonsillitis": ["ent", "fever", "respiratory"],
        "Strep Throat": ["ent", "fever", "respiratory"],
        "Acute Otitis Media": ["ent", "fever"],
        "Oral Thrush": ["oral", "fungal", "skin"],
        "Conjunctivitis": ["eye", "infection"],
        "Eczema": ["skin"],
        "Contact Dermatitis": ["skin", "allergic"],
        "Seborrheic Dermatitis": ["skin"],
        "Rosacea": ["skin"],
        "Food Allergy": ["allergic", "systemic", "respiratory", "gastrointestinal"],
        "Gout": ["musculoskeletal", "metabolic"],
        "Sciatica": ["neurological", "musculoskeletal"],
        "Osteoarthritis": ["musculoskeletal"],
        "Bell Palsy": ["neurological"],
        "Carpal Tunnel Syndrome": ["neurological", "musculoskeletal"],
        "Gastritis": ["gastrointestinal"],
        "Irritable Bowel Syndrome (IBS)": ["gastrointestinal"],
        "Pyelonephritis": ["urinary", "fever", "systemic"],
        "Pelvic Inflammatory Disease": ["reproductive", "urinary", "fever"],
        "Benign Prostatic Hyperplasia (BPH)": ["urinary", "metabolic"]
    }
    
    # Display names & clinical descriptions
    display_names = {
        d: {
            "friendly_name": d,
            "description": f"Preliminary presentation consistent with {d}. Professional clinical consultation advised."
        } for d in diseases
    }
    
    # Enrich key descriptions
    display_names.update({
        "Dengue": {"friendly_name": "Dengue Fever", "description": "Mosquito-borne viral infection characterized by sudden high fever, retro-orbital eye pain, and joint aches."},
        "Malaria": {"friendly_name": "Malaria", "description": "Parasitic infection transmitted by mosquitoes, typically presenting with cyclical chills, high fever, and sweating."},
        "Typhoid": {"friendly_name": "Typhoid Fever", "description": "Systemic bacterial infection caused by Salmonella typhi, marked by prolonged step-ladder fever, fatigue, and abdominal symptoms."},
        "Amoebiasis": {"friendly_name": "Amoebiasis (Amoebic Dysentery)", "description": "Intestinal parasitic infection caused by Entamoeba histolytica, causing painful abdominal cramps and dysenteric stools."},
        "PCOS": {"friendly_name": "PCOS (Polycystic Ovary Syndrome)", "description": "Common hormonal disorder in women of reproductive age causing irregular menstrual cycles, acne, and metabolic changes."},
        "Vitamin D Deficiency": {"friendly_name": "Vitamin D Deficiency", "description": "Nutritional deficiency highly prevalent in urban populations, causing chronic bone ache, muscle weakness, and fatigue."},
        "Iron Deficiency Anemia": {"friendly_name": "Iron Deficiency Anemia", "description": "Condition where blood lacks adequate healthy red blood cells, causing pale skin, dizziness, extreme tiredness, and cold hands."},
        "Hypothyroidism": {"friendly_name": "Hypothyroidism (Underactive Thyroid)", "description": "Endocrine disorder where the thyroid gland does not produce enough thyroid hormones, leading to weight gain, fatigue, and cold sensitivity."},
        "Scabies": {"friendly_name": "Scabies Infestation", "description": "Contagious, intensely itchy skin condition caused by microscopic burrowing mites, typically worse at night."},
        "Snake Bite": {"friendly_name": "Snake Bite Envenomation", "description": "Acute toxic emergency caused by venom injection; requires immediate anti-snake venom treatment at an emergency trauma facility."},
        "Stroke": {"friendly_name": "Acute Cerebrovascular Event (Stroke)", "description": "Critical neurological emergency resulting from interrupted blood supply to the brain; immediate emergency medical treatment required."},
        "Heart Attack": {"friendly_name": "Acute Myocardial Infarction (Heart Attack)", "description": "Life-threatening cardiac emergency where blood flow to a portion of the heart is blocked; requires immediate emergency ambulance escalation."},
        "Pneumonia": {"friendly_name": "Pneumonia", "description": "Acute lower respiratory infection causing lung inflammation, productive cough, fever, and difficulty breathing."},
        "Tuberculosis": {"friendly_name": "Tuberculosis (TB)", "description": "Chronic infectious bacterial disease mainly affecting the lungs, marked by persistent cough >3 weeks, weight loss, and night sweats."},
        "Influenza (Flu)": {"friendly_name": "Influenza (Flu)", "description": "Contagious respiratory illness caused by influenza viruses, marked by rapid onset fever, severe body aches, and exhaustion."},
        "Common Cold": {"friendly_name": "Common Cold", "description": "Mild viral upper respiratory tract infection marked by nasal congestion, sneezing, sore throat, and low-grade discomfort."},
        "Gastroenteritis": {"friendly_name": "Gastroenteritis (Stomach Infection)", "description": "Inflammation of the digestive tract commonly caused by viral or bacterial infection, resulting in diarrhea, vomiting, and cramps."},
        
        # New 30 conditions
        "Appendicitis": {"friendly_name": "Acute Appendicitis", "description": "Acute inflammation of the vermiform appendix, typically presenting with periumbilical pain migrating to the right lower quadrant, nausea, and localized guarding."},
        "Acute Pancreatitis": {"friendly_name": "Acute Pancreatitis", "description": "Acute inflammatory condition of the pancreas, presenting with severe, unrelenting epigastric pain radiating directly to the back, nausea, and vomiting."},
        "Cholecystitis": {"friendly_name": "Acute Cholecystitis", "description": "Inflammation of the gallbladder, usually caused by gallstones obstructing the cystic duct, causing right upper quadrant pain exacerbated by fatty foods and Murphy's sign."},
        "Kidney Stone": {"friendly_name": "Nephrolithiasis (Kidney Stones)", "description": "Crystalline mineral deposits in the urinary tract causing excruciating spasmodic flank pain radiating to the groin and dysuria."},
        "Inguinal Hernia": {"friendly_name": "Inguinal Hernia", "description": "Protrusion of abdominal contents through the inguinal canal, visible as a groin bulge that increases with coughing or straining."},
        "Acute Bronchitis": {"friendly_name": "Acute Bronchitis", "description": "Self-limiting inflammation of the large bronchi, typically viral, presenting with a prominent cough, clear to yellow sputum, and mild chest tightness."},
        "COPD": {"friendly_name": "Chronic Obstructive Pulmonary Disease (COPD)", "description": "Progressive chronic inflammatory lung disease causing persistent airflow limitation, chronic productive cough, wheezing, and dyspnea on exertion."},
        "Pulmonary Embolism": {"friendly_name": "Pulmonary Embolism (PE)", "description": "Potentially life-threatening blockage of one or more pulmonary arteries, marked by sudden dyspnea, pleuritic chest pain, tachycardia, and hemoptysis."},
        "Acute Sinusitis": {"friendly_name": "Acute Sinusitis (Rhinosinusitis)", "description": "Inflammation of the paranasal sinus cavities causing facial pressure, nasal obstruction, purulent nasal discharge, and toothache."},
        "Laryngitis": {"friendly_name": "Acute Laryngitis", "description": "Inflammation of the vocal cords causing hoarseness, loss of voice, tickling throat discomfort, and a dry hacking cough."},
        "Tonsillitis": {"friendly_name": "Acute Tonsillitis", "description": "Infection and inflammation of the palatine tonsils causing severe sore throat, painful swallowing, tonsillar exudate, and cervical lymphadenopathy."},
        "Strep Throat": {"friendly_name": "Streptococcal Pharyngitis (Strep Throat)", "description": "Bacterial throat infection caused by Group A Streptococcus, marked by sudden high fever, severe odynophagia, tonsillar exudates, and absence of cough."},
        "Acute Otitis Media": {"friendly_name": "Acute Otitis Media", "description": "Middle ear infection common in children and adults following upper respiratory illness, causing severe earache, fever, and temporary hearing muffledness."},
        "Oral Thrush": {"friendly_name": "Oral Candidiasis (Oral Thrush)", "description": "Fungal infection of the oral mucosa caused by Candida albicans, characterized by creamy white curd-like plaques that wipe off leaving red raw surfaces."},
        "Conjunctivitis": {"friendly_name": "Conjunctivitis (Pink Eye)", "description": "Inflammation of the conjunctival membrane of the eye, presenting with ocular redness, grittiness, discharge, and morning eyelid matting."},
        "Eczema": {"friendly_name": "Atopic Dermatitis (Eczema)", "description": "Chronic pruritic inflammatory skin disorder presenting with dry, scaly, lichenified erythematous patches primarily on flexural creases."},
        "Contact Dermatitis": {"friendly_name": "Contact Dermatitis", "description": "Localized inflammatory skin reaction triggered by direct contact with an allergen or irritant, characterized by well-demarcated redness and vesicles."},
        "Seborrheic Dermatitis": {"friendly_name": "Seborrheic Dermatitis", "description": "Common chronic inflammatory condition affecting sebum-rich areas, causing greasy yellowish scales and redness on scalp, eyebrows, and nasal folds."},
        "Rosacea": {"friendly_name": "Rosacea", "description": "Chronic facial dermatosis characterized by central facial erythema, telangiectasias, flushing triggered by heat/spices, and inflammatory papules/pustules."},
        "Food Allergy": {"friendly_name": "Food Hypersensitivity / Allergy", "description": "IgE-mediated immune reaction occurring rapidly after consuming specific foods, causing hives, lip/tongue swelling, gastrointestinal cramps, and potential anaphylaxis."},
        "Gout": {"friendly_name": "Acute Gouty Arthritis", "description": "Metabolic crystal arthropathy caused by monosodium urate precipitation, typically causing acute, excruciating nocturnal inflammation in the big toe (podagra)."},
        "Sciatica": {"friendly_name": "Sciatica (Lumbar Radiculopathy)", "description": "Nerve pain caused by irritation or compression of the sciatic nerve root, producing sharp radiating pain from lower back down the leg into the foot."},
        "Osteoarthritis": {"friendly_name": "Osteoarthritis", "description": "Degenerative joint disease caused by mechanical breakdown of articular cartilage, resulting in joint pain on exertion, morning stiffness <30 mins, and crepitus."},
        "Bell Palsy": {"friendly_name": "Bell's Palsy (Facial Nerve Palsy)", "description": "Acute peripheral lower motor neuron paralysis of the seventh cranial nerve, causing unilateral facial drooping, inability to close the eye, and loss of taste."},
        "Carpal Tunnel Syndrome": {"friendly_name": "Carpal Tunnel Syndrome", "description": "Compression neuropathy of the median nerve at the wrist, causing nocturnal numbness, tingling, and paresthesias in the thumb, index, and middle fingers."},
        "Gastritis": {"friendly_name": "Acute / Chronic Gastritis", "description": "Inflammation of the protective stomach lining causing burning epigastric pain, acid belching, early satiety, and nausea."},
        "Irritable Bowel Syndrome (IBS)": {"friendly_name": "Irritable Bowel Syndrome (IBS)", "description": "Functional gastrointestinal disorder characterized by recurrent abdominal cramping related to defecation, bloating, and alternating bowel habits."},
        "Pyelonephritis": {"friendly_name": "Acute Pyelonephritis (Kidney Infection)", "description": "Severe bacterial upper urinary tract infection marked by high spiking fever with rigors, unilateral flank tenderness, and painful urination."},
        "Pelvic Inflammatory Disease": {"friendly_name": "Pelvic Inflammatory Disease (PID)", "description": "Infection of the female upper reproductive tract causing continuous lower pelvic pain, deep dyspareunia, and abnormal purulent vaginal discharge."},
        "Benign Prostatic Hyperplasia (BPH)": {"friendly_name": "Benign Prostatic Hyperplasia (BPH)", "description": "Non-malignant enlargement of the prostate gland in men, causing weak stream, urinary hesitancy, post-void dribbling, and frequent nocturia."}
    })

    # Home remedies with strict severity gating
    remedies = {
        # LOW SEVERITY (Home care allowed)
        "Common Cold": {
            "severity": "low",
            "home_care": ["Rest adequately", "Drink warm fluids like herbal tea or broth", "Steam inhalation for nasal congestion", "Warm saline gargle"],
            "seek_medical_attention_if": ["Symptoms persist beyond 10 days", "High fever above 102°F develops", "Difficulty breathing occurs"]
        },
        "Allergy": {
            "severity": "low",
            "home_care": ["Avoid known environmental triggers and dust", "Rinse eyes and nasal passages with saline", "Stay indoors during high pollen hours"],
            "seek_medical_attention_if": ["Swelling of face, lips, or throat develops", "Breathing becomes labored"]
        },
        "GERD (Acid Reflux)": {
            "severity": "low",
            "home_care": ["Avoid spicy, fried, and acidic meals", "Eat smaller and more frequent meals", "Remain upright for 2-3 hours after eating"],
            "seek_medical_attention_if": ["Difficulty or pain when swallowing", "Persistent vomiting or unexplained weight loss"]
        },
        "Acne": {
            "severity": "low",
            "home_care": ["Wash face twice daily with mild cleanser", "Avoid touching or squeezing blemishes", "Use non-comedogenic skincare products"],
            "seek_medical_attention_if": ["Deep cystic, painful nodules develop", "Severe scarring occurs"]
        },
        "Fungal Infection": {
            "severity": "low",
            "home_care": ["Keep affected areas clean and completely dry", "Wear loose breathable cotton clothing", "Do not share personal towels or clothes"],
            "seek_medical_attention_if": ["Rash spreads rapidly or shows signs of bacterial infection (pus, warmth)", "No improvement after 2 weeks of over-the-counter topical antifungal"]
        },
        "Impetigo": {
            "severity": "low",
            "home_care": ["Gently cleanse sores with antibacterial soap and warm water", "Cover sores loosely to prevent scratching and spread", "Maintain strict hand washing"],
            "seek_medical_attention_if": ["Sores spread widely or show increased redness and swelling", "Child develops fever or lethargy"]
        },
        "Scabies": {
            "severity": "low",
            "home_care": ["Wash all clothing, bedding, and towels in hot water", "Keep fingernails trimmed to avoid skin injury from scratching", "Apply soothing calamine lotion for itching"],
            "seek_medical_attention_if": ["Secondary bacterial infection with pus or yellow crusts", "Severe sleep loss due to intractable nocturnal itching", "Close family contacts develop identical symptoms"]
        },
        "Cervical Spondylosis": {
            "severity": "low",
            "home_care": ["Practice gentle neck stretches and maintain ergonomic posture", "Apply warm compresses to stiff neck muscles", "Use a supportive cervical pillow"],
            "seek_medical_attention_if": ["Numbness, loss of sensation, or shooting pain radiating down both arms", "Difficulty holding objects or loss of grip strength"]
        },
        "Hemorrhoids": {
            "severity": "low",
            "home_care": ["Increase dietary fiber (whole grains, vegetables, fruits)", "Drink at least 2.5 to 3 liters of water daily", "Take warm sitz baths for 15 minutes twice daily"],
            "seek_medical_attention_if": ["Substantial rectal bleeding or blood clots in stool", "Severe constant anal pain or hard painful anal lump"]
        },
        "Varicose Veins": {
            "severity": "low",
            "home_care": ["Elevate legs above heart level for 15 minutes daily", "Avoid sitting or standing in one position for long stretches", "Wear properly fitted graduated compression stockings"],
            "seek_medical_attention_if": ["Sudden severe leg swelling, redness, or heat", "Skin over veins breaks open forming an ulcer"]
        },
        "Hypothyroidism": {
            "severity": "low",
            "home_care": ["Ensure a balanced nutrient-dense diet rich in selenium and zinc", "Engage in regular low-to-moderate aerobic exercise", "Maintain consistent sleep and stress management"],
            "seek_medical_attention_if": ["Extreme cold intolerance with severe sluggishness or slow heart rate", "Significant unexplained weight gain despite minimal eating", "Severe depression or mental fog"]
        },
        "Iron Deficiency Anemia": {
            "severity": "low",
            "home_care": ["Incorporate iron-rich foods (spinach, legumes, beetroot, dates, jaggery)", "Consume Vitamin C alongside iron-rich meals to boost absorption", "Avoid drinking tea or coffee directly with meals"],
            "seek_medical_attention_if": ["Shortness of breath on minimal exertion or chest discomfort", "Fainting episodes (syncope) or extreme lightheadedness", "Persistent rapid or pounding heart rate (palpitations)"]
        },
        "Vitamin D Deficiency": {
            "severity": "low",
            "home_care": ["Get 15-20 minutes of midday sunlight exposure on arms and legs", "Include fortified milk, mushrooms, and egg yolks in diet", "Perform regular weight-bearing exercises to protect bone density"],
            "seek_medical_attention_if": ["Severe persistent bone pain or recurring muscle spasms", "Frequent fractures following minor impact"]
        },
        "PCOS": {
            "severity": "low",
            "home_care": ["Follow a low-glycemic, whole-food diet to manage insulin sensitivity", "Exercise consistently for at least 30 minutes 5 days a week", "Track menstrual cycles and symptoms diligently"],
            "seek_medical_attention_if": ["Severe sudden pelvic or lower abdominal pain", "Unusually heavy bleeding lasting longer than 7 days causing faintness"]
        },
        "Acute Bronchitis": {
            "severity": "low",
            "home_care": ["Drink warm fluids, broths, and honey lemon tea", "Use a cool-mist humidifier in bedroom", "Rest voice and body; avoid smoke exposure"],
            "seek_medical_attention_if": ["Cough lasts more than 3 weeks", "Coughing up blood or rust-colored sputum", "Shortness of breath or high fever >101°F"]
        },
        "Acute Sinusitis": {
            "severity": "low",
            "home_care": ["Perform saline nasal irrigation 1-2 times daily", "Inhale warm steam with eucalyptus or plain water", "Apply warm moist towels across forehead and cheeks"],
            "seek_medical_attention_if": ["Severe headache or pain behind eyes not relieved by OTC painkillers", "Swelling or redness around one or both eyes", "High fever with stiff neck or vision changes"]
        },
        "Laryngitis": {
            "severity": "low",
            "home_care": ["Rest your voice completely; avoid whispering", "Inhale steam and use a room humidifier", "Drink plenty of warm water and avoid caffeine/alcohol"],
            "seek_medical_attention_if": ["Hoarseness persists beyond 2 weeks", "Difficulty breathing or swallowing", "Coughing up blood"]
        },
        "Oral Thrush": {
            "severity": "low",
            "home_care": ["Rinse mouth with warm mild salt water", "Maintain good oral hygiene; replace toothbrush frequently", "Rinse mouth thoroughly after using steroid inhalers"],
            "seek_medical_attention_if": ["White patches bleed significantly or spread to esophagus causing painful swallowing", "High fever or immune-compromised state"]
        },
        "Conjunctivitis": {
            "severity": "low",
            "home_care": ["Apply cool or warm moist compresses to closed eyes", "Clean crusts gently from inner to outer eye with sterile gauze", "Do not wear contact lenses until completely resolved", "Wash hands frequently to avoid cross-contamination"],
            "seek_medical_attention_if": ["Severe eye pain, extreme photophobia, or vision impairment", "Copious thick yellow-green pus re-accumulating continuously", "Symptoms fail to improve after 3 to 4 days"]
        },
        "Eczema": {
            "severity": "low",
            "home_care": ["Apply thick fragrance-free emollient creams within 3 minutes of bathing", "Take short lukewarm showers rather than hot baths", "Wear soft, breathable cotton clothing and avoid wool", "Keep fingernails trimmed short to prevent skin breakdown"],
            "seek_medical_attention_if": ["Skin patches become intensely red, warm, oozing pus, or honey-colored crusts", "Eczema suddenly spreads widely with high fever"]
        },
        "Contact Dermatitis": {
            "severity": "low",
            "home_care": ["Wash the exposed skin immediately with mild soap and cool water", "Apply cool wet compresses to relieve itching and burning", "Use fragrance-free calamine lotion or colloidal oatmeal baths"],
            "seek_medical_attention_if": ["Rash covers large areas of body or involves eyes, mouth, or genitals", "Blisters become infected with yellow oozing discharge", "Severe burning pain does not improve within a week"]
        },
        "Seborrheic Dermatitis": {
            "severity": "low",
            "home_care": ["Use medicated anti-dandruff shampoos containing ketoconazole, zinc pyrithione, or selenium sulfide", "Avoid harsh soaps and alcohol-based grooming products", "Gently soften and remove flakes with mineral oil before washing"],
            "seek_medical_attention_if": ["Skin develops signs of infection (increased heat, swelling, pus)", "Severe widespread redness not responding to medicated shampoos"]
        },
        "Rosacea": {
            "severity": "low",
            "home_care": ["Identify and avoid dietary triggers (spicy food, hot beverages, alcohol)", "Apply broad-spectrum mineral sunscreen (SPF 30+) daily", "Use gentle, fragrance-free skin cleansers and avoid scrubbing"],
            "seek_medical_attention_if": ["Eyes feel dry, gritty, red, or light-sensitive (ocular rosacea)", "Nose skin thickens and becomes visibly bulbous (rhinophyma)"]
        },
        "Carpal Tunnel Syndrome": {
            "severity": "low",
            "home_care": ["Wear a neutral wrist splint at night during sleep", "Take regular 5-minute ergonomic breaks during computer or typing work", "Perform gentle wrist and finger stretching exercises", "Avoid prolonged tight gripping or sustained wrist bending"],
            "seek_medical_attention_if": ["Persistent numbness that does not resolve during daytime", "Visible muscle thinning or wasting at base of thumb (thenar atrophy)", "Frequently dropping objects due to hand weakness"]
        },
        "Gastritis": {
            "severity": "low",
            "home_care": ["Eat smaller, frequent, non-irritating meals", "Avoid NSAID painkillers (ibuprofen, aspirin), alcohol, and caffeine", "Do not lie down immediately after eating"],
            "seek_medical_attention_if": ["Vomiting blood or coffee-ground material", "Black, tarry stools (melena)", "Severe unrelenting upper abdominal pain"]
        },
        "Irritable Bowel Syndrome (IBS)": {
            "severity": "low",
            "home_care": ["Follow a structured low-FODMAP dietary approach with guidance", "Gradually increase dietary soluble fiber intake (psyllium husk)", "Stay well hydrated and engage in regular stress-reducing activities", "Keep a daily food and symptom diary to identify trigger foods"],
            "seek_medical_attention_if": ["Unexplained rapid weight loss", "Rectal bleeding or dark blood in stool", "Onset of symptoms after age 50 or pain that wakes you up from sleep"]
        },
        "Benign Prostatic Hyperplasia (BPH)": {
            "severity": "low",
            "home_care": ["Limit fluid intake in the evening 2-3 hours before bedtime", "Avoid caffeine, alcohol, and over-the-counter decongestants", "Practice double voiding (waiting a moment and urinating again)"],
            "seek_medical_attention_if": ["Complete inability to pass urine (acute urinary retention emergency)", "Burning pain during urination with high fever (acute prostatitis/UTI)", "Visible blood in urine (gross hematuria)"]
        },
        "Inguinal Hernia": {
            "severity": "low",
            "home_care": ["Avoid heavy lifting and straining during bowel movements", "Maintain a healthy body weight and consume high fiber to prevent constipation", "Wear a supportive garment if advised by a surgeon"],
            "seek_medical_attention_if": ["🚨 Hernia bulge becomes suddenly extremely painful, firm, tender, and cannot be pushed back (incarcerated/strangulated hernia)", "Accompanied by nausea, vomiting, or inability to pass gas"]
        },

        # MODERATE SEVERITY
        "Influenza (Flu)": {
            "severity": "moderate",
            "home_care": ["Strict bed rest and hydration", "Electrolyte drinks and warm soups", "Isolate to prevent transmission"],
            "seek_medical_attention_if": ["Shortness of breath or chest pain", "Persistent high fever not responding to antipyretics", "Confusion or extreme dizziness"]
        },
        "Gastroenteritis": {
            "severity": "moderate",
            "home_care": ["Oral Rehydration Salts (ORS) solution regularly", "Bland diet (BRAT: bananas, rice, applesauce, toast)", "Avoid dairy and caffeine"],
            "seek_medical_attention_if": ["Signs of severe dehydration (no urination, sunken eyes)", "Blood in stool or vomit", "Inability to keep any liquids down for >12 hours"]
        },
        "Amoebiasis": {
            "severity": "moderate",
            "home_care": ["Frequent sips of ORS solution to maintain electrolyte balance", "Eat freshly prepared light foods; drink strictly boiled water", "Avoid raw street food and unpasteurized drinks"],
            "seek_medical_attention_if": ["Frequent bloody stools with severe tenesmus (straining)", "High fever with chills", "Right upper quadrant abdominal tenderness (suspected amoebic liver abscess)"]
        },
        "Migraine": {
            "severity": "moderate",
            "home_care": ["Rest in a quiet, dark room", "Apply a cold compress to the forehead", "Stay hydrated"],
            "seek_medical_attention_if": ["Sudden severe 'thunderclap' headache", "Headache accompanied by stiff neck, fever, or vision loss"]
        },
        "Asthma": {
            "severity": "moderate",
            "home_care": ["Use prescribed rescue inhaler promptly as directed", "Sit upright and maintain calm, slow breathing", "Avoid known airborne allergens and smoke"],
            "seek_medical_attention_if": ["Severe breathlessness where speaking full sentences is difficult", "Fingernails or lips turning bluish", "Rescue inhaler provides no relief after 15 minutes"]
        },
        "Arthritis": {
            "severity": "moderate",
            "home_care": ["Apply warm compresses to stiff joints or ice packs to inflamed joints", "Perform gentle low-impact exercises (swimming, cycling)", "Maintain a healthy body weight to reduce joint load"],
            "seek_medical_attention_if": ["Joint becomes hot, intensely red, and swollen with fever (suspected septic arthritis)", "Sudden inability to bear weight on the joint"]
        },
        "Chicken Pox": {
            "severity": "moderate",
            "home_care": ["Apply calamine lotion to reduce intense itching", "Take cool baths with baking soda or oatmeal", "Keep patient well-hydrated and isolated until blisters crust"],
            "seek_medical_attention_if": ["Rash spreads to the eyes", "Shortness of breath, persistent cough, or severe headache develops", "Skin blisters become infected with oozing pus"]
        },
        "Diabetes": {
            "severity": "moderate",
            "home_care": ["Monitor capillary blood glucose levels regularly", "Adhere strictly to prescribed dietary guidelines and hydration", "Inspect feet daily for any minor cuts or sores"],
            "seek_medical_attention_if": ["Blood glucose reading consistently exceeds 250 mg/dL or drops below 70 mg/dL", "Signs of ketoacidosis: fruity breath, confusion, extreme thirst, deep breathing", "Non-healing wound or foot infection"]
        },
        "Hypertension": {
            "severity": "moderate",
            "home_care": ["Reduce dietary sodium intake and avoid processed foods", "Engage in moderate daily cardiovascular activity", "Practice deep breathing or stress relaxation exercises"],
            "seek_medical_attention_if": ["Blood pressure reading exceeds 180/120 mmHg (Hypertensive Urgency/Crisis)", "Severe headache, chest discomfort, or blurred vision"]
        },
        "Peptic Ulcer Disease": {
            "severity": "moderate",
            "home_care": ["Eat smaller, more frequent meals; avoid skipping meals", "Avoid NSAID painkillers (ibuprofen, aspirin), alcohol, and caffeine", "Do not eat within 3 hours of sleeping"],
            "seek_medical_attention_if": ["Vomiting blood or coffee-ground material", "Black, tarry, foul-smelling stools (melena)", "Sudden, sharp, agonizing stomach pain (suspected perforation)"]
        },
        "Psoriasis": {
            "severity": "moderate",
            "home_care": ["Apply thick emollient moisturizers immediately after bathing", "Take brief warm baths with gentle soap", "Expose affected skin to brief natural sunlight"],
            "seek_medical_attention_if": ["Psoriasis suddenly spreads over more than 50% of the body surface", "Joints become swollen, stiff, and painful (psoriatic arthritis)"]
        },
        "Urinary Tract Infection (UTI)": {
            "severity": "moderate",
            "home_care": ["Drink plenty of water (2 to 3 liters daily) to flush urinary tract", "Urinate frequently and do not hold urine", "Avoid caffeinated and alcoholic beverages"],
            "seek_medical_attention_if": ["High fever with chills and shaking rigors", "Flank or lower back pain (suspected kidney infection/pyelonephritis)", "Visible blood in urine with severe pain"]
        },
        "Drug Reaction": {
            "severity": "moderate",
            "home_care": ["Immediately stop taking the suspected non-essential offending medication", "Apply cool wet compresses to relieve burning skin", "Take cool showers with mild fragrance-free soap"],
            "seek_medical_attention_if": ["Difficulty breathing, wheezing, or tightness in throat", "Swelling of lips, tongue, or eyes (angioedema)", "Blistering or peeling of skin on lips or inside mouth"]
        },
        "Cholecystitis": {
            "severity": "moderate",
            "home_care": ["Avoid all fatty, fried, or greasy meals", "Stay hydrated with clear fluids", "Rest in a comfortable position"],
            "seek_medical_attention_if": ["High fever with chills and right upper quadrant guarding", "Yellowing of eyes or skin (jaundice)", "Severe persistent pain >6 hours"]
        },
        "Kidney Stone": {
            "severity": "moderate",
            "home_care": ["Drink 2.5 to 3 liters of water daily to facilitate stone passage", "Apply warm heating pad to lower back for flank spasms", "Take over-the-counter pain relief as advised by doctor"],
            "seek_medical_attention_if": ["Inability to urinate (urinary retention)", "High fever with chills (infected stone emergency)", "Severe uncontrolled vomiting or gross blood in urine"]
        },
        "COPD": {
            "severity": "moderate",
            "home_care": ["Use prescribed bronchodilator inhalers as scheduled", "Practice pursed-lip breathing exercises", "Avoid tobacco smoke, dust, and cold damp air"],
            "seek_medical_attention_if": ["Rapid worsening of shortness of breath at rest", "Change in sputum color to thick yellow/green with fever", "Confusion, extreme sleepiness, or blue lips"]
        },
        "Strep Throat": {
            "severity": "moderate",
            "home_care": ["Warm salt water gargle 3-4 times daily", "Drink soothing warm liquids like honey-lemon tea", "Rest voice and stay well hydrated"],
            "seek_medical_attention_if": ["Difficulty breathing or swallowing saliva", "Inability to open mouth fully (trismus / peritonsillar abscess)", "High fever not responding to medication"]
        },
        "Tonsillitis": {
            "severity": "moderate",
            "home_care": ["Salt water gargles and throat lozenges", "Cold ice pops or cool liquids to soothe throat swelling", "Adequate rest and hydration"],
            "seek_medical_attention_if": ["Swelling causing airway obstruction or noisy breathing", "Severe unilateral throat pain with muffled 'hot potato' voice", "Inability to swallow liquids"]
        },
        "Acute Otitis Media": {
            "severity": "moderate",
            "home_care": ["Apply warm compress to the outer ear for pain relief", "Keep ear dry; avoid swimming or water entry", "Rest with head slightly elevated"],
            "seek_medical_attention_if": ["Pus or blood draining from ear canal", "High fever with neck stiffness or severe dizziness", "Swelling or redness behind the ear (mastoiditis)"]
        },
        "Gout": {
            "severity": "moderate",
            "home_care": ["Elevate and rest the affected inflamed joint", "Apply ice pack wrapped in a towel for 15-20 minutes", "Drink 2 to 3 liters of water to aid uric acid excretion", "Avoid red meat, seafood, beer, and high-fructose corn syrup"],
            "seek_medical_attention_if": ["High fever with joint redness (ruling out septic arthritis)", "Involvement of multiple joints simultaneously", "Inability to bear any weight for >48 hours"]
        },
        "Sciatica": {
            "severity": "moderate",
            "home_care": ["Apply alternating ice and heat packs to lower back and glutes", "Engage in gentle walking and avoid prolonged bed rest or prolonged sitting", "Sleep with a pillow between knees when on side"],
            "seek_medical_attention_if": ["Loss of bladder or bowel control (cauda equina syndrome emergency)", "Numbness in the groin or saddle area", "Progressive leg weakness or foot drop (inability to lift foot)"]
        },
        "Osteoarthritis": {
            "severity": "moderate",
            "home_care": ["Perform regular low-impact exercises (swimming, stationary cycling, walking)", "Apply heat wraps before activity and ice packs after activity", "Maintain a healthy body weight to decrease joint loading", "Use walking aids or knee braces during flare-ups"],
            "seek_medical_attention_if": ["Joint suddenly becomes red, hot, and severely swollen with fever", "Sudden complete loss of joint motion or inability to bear weight"]
        },
        "Bell Palsy": {
            "severity": "moderate",
            "home_care": ["Apply lubricating eye drops frequently and use eye ointment at night", "Wear an eye patch or protective goggles to shield exposed eye from dust", "Perform gentle facial massage as recommended by physiotherapist"],
            "seek_medical_attention_if": ["Weakness or numbness develops in arms, legs, or body (rule out stroke)", "Severe eye pain, redness, or corneal ulceration", "No signs of facial improvement after 3 weeks"]
        },
        "Pelvic Inflammatory Disease": {
            "severity": "moderate",
            "home_care": ["Complete full course of prescribed clinical antibiotics without interruption", "Rest and avoid strenuous activities during active inflammation", "Ensure sexual partner is evaluated and treated simultaneously"],
            "seek_medical_attention_if": ["High fever with shaking chills and severe lower abdominal guarding", "Inability to keep oral medications down due to vomiting", "Pelvic pain rapidly worsening or causing faintness"]
        },

        # HIGH SEVERITY (Home care strictly gated)
        "Dengue": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Immediate clinical consultation required for platelet count monitoring", "Seek emergency care if bleeding gums, blood in vomit, or persistent severe vomiting occurs"],
            "doctor_visit": "Consult a physician immediately for Dengue NS1/IgM and CBC blood tests."
        },
        "Malaria": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Prompt blood smear or rapid diagnostic test (RDT) required", "Immediate care if confusion, jaundice, or dark urine develops"],
            "doctor_visit": "Visit a clinic immediately for antimalarial prescription."
        },
        "Typhoid": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Requires blood culture and targeted antibiotic therapy under medical supervision", "Immediate hospitalization if severe abdominal pain or delirium occurs"],
            "doctor_visit": "Immediate clinical consultation required for blood work (Widal / Blood Culture) and antibiotics."
        },
        "Pneumonia": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Seek urgent emergency care if lips turn bluish or breathing is rapid and labored", "High fever with shaking chills and rust-colored sputum"],
            "doctor_visit": "Immediate clinical evaluation and chest imaging required."
        },
        "Tuberculosis": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Seek immediate medical attention for sputum AFB testing and chest X-ray", "Coughing up blood (hemoptysis) requires prompt medical intervention"],
            "doctor_visit": "Strictly requires supervised clinical anti-tubercular therapy (DOTS)."
        },
        "Jaundice": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Requires comprehensive Liver Function Tests (LFT) and abdominal ultrasound", "Seek emergency care if confusion, extreme drowsiness, or bleeding tendency appears"],
            "doctor_visit": "Prompt clinical consultation for liver function assessment and etiology diagnosis."
        },
        "Snake Bite": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["🚨 CRITICAL MEDICAL EMERGENCY: Immobilize the limb and proceed immediately to the nearest hospital equipped with anti-snake venom", "Do not cut, suck venom, or apply tight tourniquets"],
            "doctor_visit": "Immediate emergency room admission required."
        },
        "Stroke": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["🚨 CRITICAL MEDICAL EMERGENCY: Call 112/108 immediately for acute thrombolytic stroke evaluation (FAST protocol)", "Note the exact time symptoms started"],
            "doctor_visit": "Immediate emergency room admission with stroke unit capability required."
        },
        "Heart Attack": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["🚨 CRITICAL MEDICAL EMERGENCY: Call 112/108 immediately for cardiac catheterization / ECG evaluation", "Keep patient seated, loosen tight clothing, and await ambulance"],
            "doctor_visit": "Immediate emergency room admission with cardiac ICU capability required."
        },
        "Appendicitis": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Severe right lower abdominal pain with rebound tenderness", "High fever with chills and persistent vomiting", "Sudden relief followed by diffuse peritonitis pain (suspected perforation)"],
            "doctor_visit": "🚨 CRITICAL SURGICAL EMERGENCY: Immediate emergency department evaluation required for suspected acute appendicitis."
        },
        "Acute Pancreatitis": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Agonizing epigastric pain radiating to back", "Persistent vomiting and inability to keep fluids down", "Low blood pressure, rapid pulse, or fever"],
            "doctor_visit": "🚨 CRITICAL MEDICAL EMERGENCY: Immediate hospitalization required for IV hydration, analgesia, and pancreatic enzymes monitoring."
        },
        "Pulmonary Embolism": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Sudden sharp pleuritic chest pain with severe shortness of breath", "Coughing up blood (hemoptysis)", "Rapid heart rate, syncope, or bluish lips/fingers"],
            "doctor_visit": "🚨 CRITICAL CARDIOVASCULAR EMERGENCY: Call 112/108 immediately for urgent CT pulmonary angiography and anticoagulation."
        },
        "Food Allergy": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["Swelling of lips, tongue, or airway causing throat tightness", "Wheezing, difficulty breathing, or stridor", "Dizziness, fainting, or sudden blood pressure drop"],
            "doctor_visit": "🚨 CRITICAL ANAPHYLAXIS RISK: Administer epinephrine auto-injector if available and seek immediate emergency department care."
        },
        "Pyelonephritis": {
            "severity": "high",
            "home_care": [],
            "seek_medical_attention_if": ["High swinging fever >102°F with severe shivering rigors", "Unilateral flank or kidney angle punch tenderness", "Intractable nausea, vomiting, or cloudy foul-smelling urine"],
            "doctor_visit": "Immediate medical consultation and renal ultrasound/urine culture required for targeted antibiotic therapy."
        }
    }
    
    # Save JSON files in data/
    with open(DATA_DIR / "disease_categories.json", "w", encoding="utf-8") as f:
        json.dump(categories, f, indent=2)
    with open(DATA_DIR / "disease_display_names.json", "w", encoding="utf-8") as f:
        json.dump(display_names, f, indent=2)
    with open(DATA_DIR / "home_remedies.json", "w", encoding="utf-8") as f:
        json.dump(remedies, f, indent=2)
        
    print(f"\nGenerated disease_categories.json, disease_display_names.json, home_remedies.json for all {len(diseases)} conditions successfully.")

if __name__ == "__main__":
    build_consolidated_dataset(target_samples_per_class=220)

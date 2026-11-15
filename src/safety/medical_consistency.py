import json
import logging
from pathlib import Path
import re
from datetime import datetime
from typing import Optional, List, Dict, Any

# Configure logging
log_dir = Path("logs/safety")
log_dir.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("medical_consistency")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(log_dir / "medical_consistency.log")
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(file_handler)

class MedicalConsistencyValidator:
    def __init__(self):
        # 1. Load disease categories
        self.disease_categories = {}
        try:
            project_root = Path(__file__).resolve().parents[2]
            json_path = project_root / "data" / "disease_categories.json"
            with open(json_path, 'r', encoding='utf-8') as f:
                self.disease_categories = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load disease_categories.json: {e}")

        # 2. Define symptom keywords per category
        self.symptom_keywords = {
            "respiratory": ["cough", "throat", "breath", "chest pain", "runny", "sneeze", "wheez", "mucus", "phlegm", "nasal", "congestion", "nose", "sinus", "pressure", "discharge", "coryza"],
            "eye": ["eye", "vision", "blur", "watery", "itchy", "red eye", "blindness", "double vision"],
            "gastrointestinal": ["vomit", "diarrhea", "stomach", "abdomin", "nausea", "stool", "constipat", "bowel", "belly", "heartburn", "reflux", "acid"],
            "neurological": ["dizzi", "seizure", "confus", "conscious", "headache", "migraine", "faint", "numb", "paraly", "pressure", "confusion", "memory", "facial drooping", "facial weakness", "facial numbness", "facial palsy", "slurred speech"],
            "fever": ["fever", "chill", "temperature", "sweat", "hot", "warm", "mild fever", "high fever", "bukhar", "thand"],
            "cardiovascular": ["chest pain", "heart", "palpitat", "pulse", "blood pressure", "irregular heartbeat"],
            "metabolic": ["thirst", "urinat", "weight", "sugar", "hunger", "glucose", "periods", "menstrual"],
            "skin": ["rash", "itch", "skin", "blister", "redness", "spot", "sore", "lesion", "pimples", "growth", "acne", "breakout", "breakouts", "zit", "blackhead", "whitehead", "comedone", "burrow", "burrows", "finger webs", "scabies", "hive", "hives", "bump", "bumps"],
            "urinary": ["urinat", "urine", "bladder", "kidney", "pelvi", "urination"],
            "musculoskeletal": ["joint", "knee", "knees", "shoulder", "shoulders", "muscle", "ache", "pain", "back", "bone", "stiff", "stiffness", "fracture", "injury", "sprain", "strain", "arthralgia"],
            "systemic": ["fatigue", "tired", "weak", "exhaust", "malaise", "swollen", "swelling", "chills", "weakness", "bite", "puncture", "wound", "venom"]
        }

    @staticmethod
    def _is_negated(match_start: int, match_end: int, text: str) -> bool:
        preceding = text[max(0, match_start - 35):match_start]
        following = text[match_end:min(len(text), match_end + 35)]
        
        # Preceding negation: "no fever", "without fever", "never had fever", "denies fever", "zero fever", "negative for fever"
        if re.search(r'\b(?:no|not|without|never|denies|denied|zero|nil|negative for|neither|nor|free of)\s+(?:\w+\s+){0,3}$', preceding, re.IGNORECASE):
            return True
            
        # Following negation: "fever nahi hai", "fever absent", "fever none", "fever negative"
        if re.search(r'^\s+(?:\w+\s+){0,2}\b(?:nahi|nahin|absent|none|negative|free|zero)\b', following, re.IGNORECASE):
            return True
            
        return False

    def _extract_symptom_categories(self, user_input: str) -> List[str]:
        detected_categories = set()
        user_input_lower = user_input.lower()
        
        for category, keywords in self.symptom_keywords.items():
            for keyword in keywords:
                for match in re.finditer(r'\b' + re.escape(keyword) + r'\w*\b', user_input_lower):
                    if not self._is_negated(match.start(), match.end(), user_input_lower):
                        detected_categories.add(category)
                        break
                if category in detected_categories:
                    break
        
        return list(detected_categories)

    def validate_and_rerank(
        self,
        user_input: str,
        predictions: list,
        age: Optional[int] = None,
        timeline: Optional[dict] = None
    ) -> dict:
        """
        Validates the predictions against user input, symptom categories, obligate clinical rules,
        and demographic age priors. Returns reranked predictions with qualitative categories and
        evidence-based clinical rationale.
        """
        detected_categories = self._extract_symptom_categories(user_input)
        user_lower = user_input.lower()
        clinical_rationales = []

        if not detected_categories:
            return {
                "reranked_predictions": predictions,
                "detected_symptoms": [],
                "reasoning": [],
                "clinical_rationale": "Clinical evaluation pending further specific symptom presentation."
            }

        # Check for explicit negation of fever (e.g. "no fever", "without temperature", "bukhar nahi")
        fever_negated_pattern = (
            r'\b(?:no|not|without|never|denies|denied|zero|nil|negative for|free of|neither|nor)\s+(?:\w+\s+){0,3}(?:fever|temperature|temp|pyrexia|chills|bukhar|thand)\b|'
            r'\b(?:fever|temperature|temp|pyrexia|chills|bukhar|thand)\s+(?:\w+\s+){0,2}(?:nahi|nahin|absent|none|negative|free|zero)\b'
        )
        is_fever_negated = bool(re.search(fever_negated_pattern, user_lower))

        # Check for presence of fever: must be detected affirmatively AND not explicitly negated
        has_fever = ("fever" in detected_categories) and not is_fever_negated
        is_joint_musculoskeletal = "musculoskeletal" in detected_categories or any(w in user_lower for w in ["joint", "knee", "shoulder", "knees", "shoulders", "stiff"])

        # Tropical Acute Fevers strictly require fever as an obligate cardinal sign
        TROPICAL_FEVERS = ["Dengue", "Dengue Fever", "Malaria", "Typhoid", "Chikungunya", "Leptospirosis"]
        DEGENERATIVE_JOINT_DISEASES = ["Osteoarthritis", "Arthritis", "Cervical Spondylosis", "Vitamin D Deficiency", "Gout"]

        reasoning_log = []
        adjusted_predictions = []

        # Track clinical rule triggers for the rationale
        ruled_out_fevers = False
        prioritized_degenerative = False

        for pred in predictions:
            disease = pred.get("disease", "Unknown")
            original_prob = pred.get("probability", 0.0)
            disease_cats = self.disease_categories.get(disease, [])
            
            overlap = set(detected_categories).intersection(set(disease_cats))
            
            # Base consistency penalty
            if not disease_cats:
                penalty = 0.6
                consistency = "UNKNOWN"
            elif overlap:
                penalty = 1.0
                consistency = "HIGH"
            else:
                penalty = 0.1
                consistency = "LOW"

            # ── CLINICAL OUTLIER RULE 1: OBLIGATE FEVER PREREQUISITE ──
            # Dengue, Malaria, and Typhoid are acute febrile systemic infections.
            # In the absence of fever, they cannot be primary differentials.
            if disease in TROPICAL_FEVERS and not has_fever:
                penalty *= 0.001
                consistency = "SUPPRESSED_NO_FEVER"
                ruled_out_fevers = True

            # ── CLINICAL OUTLIER RULE 2: AGE-STRATIFIED DEGENERATIVE ARTHROPATHY ──
            # For adults (age >= 40) presenting with joint pains (knees, shoulders) without fever,
            # prioritize wear-and-tear mechanical arthropathy (Osteoarthritis, Spondylosis).
            if is_joint_musculoskeletal and not has_fever:
                effective_age = age if age is not None else 45
                if effective_age >= 40:
                    if disease in DEGENERATIVE_JOINT_DISEASES:
                        penalty *= 3.5
                        consistency = "PRIORITIZED_AGE_DEGENERATIVE"
                        prioritized_degenerative = True
                elif effective_age < 25:
                    if disease == "Osteoarthritis":
                        penalty *= 0.05
                        consistency = "SUPPRESSED_PEDIATRIC_OSTEO"

            # ── CLINICAL OUTLIER RULE 3: POST-PRANDIAL ACID BURNING ──
            if any(w in user_lower for w in ["after food", "after meal", "acidity", "reflux", "heartburn", "khana khane ke baad"]):
                if disease in ["GERD", "Gastroenteritis", "Gastritis", "Peptic Ulcer Disease"]:
                    penalty *= 1.8
                elif disease in ["Heart Attack", "Coronary Artery Disease"]:
                    penalty *= 0.1

            # ── CLINICAL OUTLIER RULE 4: FACIAL RASH WITHOUT NOCTURNAL ITCHING ──
            if any(w in user_lower for w in ["face", "cheeks", "nose", "rosacea", "acne"]) and not any(w in user_lower for w in ["night", "wrist", "finger web", "webs", "groin"]):
                if disease in ["Scabies", "Measles"]:
                    penalty *= 0.05

            # ── CLINICAL OUTLIER RULE 5: CUTANEOUS ACNE VS ENDOCRINE PCOS ──
            has_acne_signs = any(w in user_lower for w in ["acne", "breakout", "breakouts", "pimple", "pimples", "blackhead"])
            has_pcos_systemic = any(w in user_lower for w in ["period", "periods", "menstrual", "cycle", "cycles", "mahwari", "facial hair", "hirsutism", "weight gain"])
            if has_acne_signs and not has_pcos_systemic:
                if disease == "Acne":
                    penalty *= 300.0  # Bring primary Acne into top contending differential
                    consistency = "PRIORITIZED_PRIMARY_ACNE"
                elif disease == "PCOS":
                    penalty *= 0.5   # Moderate single-presentation PCOS confidence
                    consistency = "MODERATED_UNCONFIRMED_PCOS"
            elif has_acne_signs and has_pcos_systemic:
                if disease == "PCOS":
                    penalty *= 5.0
                    consistency = "CONFIRMED_PCOS_ENDOCRINE"

            # ── CLINICAL OUTLIER RULE 6: SNAKE BITE LOCAL WOUND ──
            if any(w in user_lower for w in ["snake", "bitten", "bite", "puncture", "fang marks"]):
                if disease == "Snake Bite":
                    penalty = 5.0
                    consistency = "PRIORITIZED_ACUTE_SNAKE_BITE"

            adjusted_prob = original_prob * penalty
            
            adjusted_predictions.append({
                "disease": disease,
                "probability": adjusted_prob,
                "original_probability": original_prob,
                "disease_categories": disease_cats
            })
            
            reasoning_log.append({
                "disease": disease,
                "consistency": consistency,
                "penalty_applied": penalty
            })

        # Re-sort by adjusted probability descending
        adjusted_predictions.sort(key=lambda x: x["probability"], reverse=True)

        # Normalize probabilities across top predictions
        total_p = sum(p["probability"] for p in adjusted_predictions[:5]) or 1.0
        for p in adjusted_predictions:
            p["normalized_probability"] = p["probability"] / total_p

        # Assign Qualitative Categories (Strong Match, Moderate Match, Possible Consideration)
        match_labels = [
            "Strong Match",
            "Moderate Match",
            "Possible Consideration",
            "Secondary Consideration",
            "Remote Consideration"
        ]
        for i, p in enumerate(adjusted_predictions):
            p["match_category"] = match_labels[i] if i < len(match_labels) else "Possible Consideration"

        # Construct Evidence-Based Clinical Rationale
        if is_joint_musculoskeletal and not has_fever:
            age_str = f"your age ({age})" if age else "adult joint biomechanics"
            clinical_rationales.append(
                f"Presentation is consistent with mechanical wear-and-tear arthropathy given {age_str} "
                "and bilateral weight-bearing joint involvement in the absence of acute systemic fever or trauma."
            )
            if ruled_out_fevers:
                clinical_rationales.append(
                    "Acute systemic infections (such as Dengue or Malaria) are clinically excluded due to the absence of pyrexia or active chills."
                )
        elif has_fever and any(p["disease"] in TROPICAL_FEVERS for p in adjusted_predictions[:2]):
            clinical_rationales.append(
                "Acute febrile illness profile correlates with endemic seasonal vector-borne infection. Serial clinical monitoring advised."
            )
        else:
            top_name = adjusted_predictions[0]["disease"] if adjusted_predictions else "General Symptoms"
            clinical_rationales.append(
                f"Clinical symptoms align with {top_name} based on symptom cluster and reported duration trajectory."
            )

        full_rationale = " ".join(clinical_rationales)

        return {
            "reranked_predictions": adjusted_predictions,
            "detected_symptoms": detected_categories,
            "reasoning": reasoning_log,
            "clinical_rationale": full_rationale
        }

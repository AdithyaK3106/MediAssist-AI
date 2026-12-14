import re
from src.conversational.timeline_extractor import SymptomTimelineExtractor
from src.safety.emergency_firewall import EmergencySafetyFirewall
from src.models.transformers.predict_bert import MedicalBERTInferencePipeline
from src.safety.decision_layer import ClinicalDecisionLayer
from src.safety.medical_consistency import MedicalConsistencyValidator
from src.models.llm.qwen_client import QwenLLMClient
from src.safety.session_storage import SQLiteSessionStorage

class MediAssistTriageOrchestrator:
    """
    Master dialogue and safety orchestrator implementing the 5-layer architecture:
    User -> Parser -> Emergency Firewall -> Medical BERT -> Medical Consistency -> Decision Layer -> Response Synthesis
    """
    def __init__(self):
        self.llm_client = QwenLLMClient()
        self.extractor = SymptomTimelineExtractor(llm_client=self.llm_client)
        self.emergency_firewall = EmergencySafetyFirewall()
        self.bert_pipeline = MedicalBERTInferencePipeline()
        self.consistency_validator = MedicalConsistencyValidator()
        self.decision_layer = ClinicalDecisionLayer()
        self.storage = SQLiteSessionStorage()

        # Multi-session tracking to prevent conversational cross-contamination
        self.sessions = {}

        # Default legacy state for backward compatibility with single-instance tests
        self.accumulated_text = []
        self.pending_followup = False
        self.adaptive_followup_count = 0
        self.last_profile = {}
        self.last_decision = {}

    def _get_session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            persisted = self.storage.load_triage_session(session_id)
            if persisted:
                self.sessions[session_id] = persisted
            else:
                self.sessions[session_id] = {
                    "accumulated_text": [],
                    "pending_followup": False,
                    "adaptive_followup_count": 0,
                    "last_profile": {},
                    "last_decision": {},
                    "age": None
                }
        return self.sessions[session_id]

    def reset(self, session_id: str = None):
        if session_id:
            if session_id in self.sessions:
                del self.sessions[session_id]
            self.storage.delete_triage_session(session_id)
        else:
            self.sessions.clear()
            self.storage.clear_all_triage_sessions()

        self.accumulated_text = []
        self.pending_followup = False
        self.adaptive_followup_count = 0
        self.last_profile = {}
        self.last_decision = {}

    def process_message(
        self,
        user_message: str,
        session_id: str = "default_session",
        user_lat: float = 12.9716,
        user_lon: float = 77.5946,
        language: str = None
    ) -> dict:
        sess = self._get_session(session_id)
        sess["accumulated_text"].append(user_message)
        combined_text = " ".join(sess["accumulated_text"])

        # Also sync legacy state for single-turn test harnesses
        self.accumulated_text = sess["accumulated_text"]

        # LAYER 1: Parse symptoms & timeline
        profile = self.extractor.extract(combined_text)
        sess["last_profile"] = profile
        self.last_profile = profile
        detected_lang = profile.get("language", "en")
        active_lang = language or detected_lang
        profile["language"] = active_lang

        # Persist extracted age if discovered
        if profile.get("age"):
            sess["age"] = profile["age"]

        # LAYER 2: Emergency Safety Firewall (Pre-Inference Veto)
        emergency_result = self.emergency_firewall.evaluate(combined_text, structured_profile=profile)
        if emergency_result.get("is_emergency"):
            # HALT all predictions immediately
            msg = emergency_result["guidance_hi"] if active_lang == "hi" else emergency_result["guidance_en"]
            contacts = emergency_result.get("contacts", {})
            if active_lang == "hi":
                contacts_text = f"\n\nआपातकालीन संपर्क: राष्ट्रीय आपातकाल: {contacts.get('national_emergency', '112')} | एम्बुलेंस: {contacts.get('ambulance', '108')}"
            else:
                contacts_text = f"\n\nEmergency Contacts: National Emergency: {contacts.get('national_emergency', '112')} | Ambulance: {contacts.get('ambulance', '108')}"
            
            self.storage.save_triage_session(session_id, sess)
            return {
                "status": "EMERGENCY_OVERRIDE",
                "is_emergency": True,
                "message": msg + contacts_text,
                "profile": profile,
                "decision": None
            }

        # Clarifying follow-up check (limit to 1 round per session)
        if not sess["pending_followup"]:
            followup = self.extractor.generate_followup(profile)
            if followup.get("needs_followup"):
                sess["pending_followup"] = True
                self.pending_followup = True
                questions_formatted = "\n".join([f"• {q}" for q in followup["questions"]])
                prompt_intro = "कृपया मुझे और समझने में मदद करें:" if active_lang == "hi" else "To help assess your symptoms accurately, please answer:"
                
                self.storage.save_triage_session(session_id, sess)
                return {
                    "status": "FOLLOWUP_PENDING",
                    "is_emergency": False,
                    "message": f"{prompt_intro}\n\n{questions_formatted}",
                    "profile": profile,
                    "decision": None
                }

        # LAYER 3: Medical BERT Condition Classification
        # Construct symptom query: clean out explicitly negated phrases (e.g. "no fever") while preserving rich clinical adjectives and anatomical context
        cleaned_query = re.sub(
            r'\b(?:no|not|without|never|denies|denied|zero|nil|negative for)\s+(?:\w+\s+){0,2}(?:fever|chills|cough|pain|swelling|rash|vomiting|diarrhea|headache|temperature|bukhar|thand)\b',
            ' ',
            combined_text,
            flags=re.IGNORECASE
        )
        cleaned_query = re.sub(r'\b(?:fever|cough|pain|bukhar)\s+(?:nahi|nahin|absent|none|zero)\b', ' ', cleaned_query, flags=re.IGNORECASE)
        symptom_query = " ".join(cleaned_query.split())
        if not symptom_query:
            affirmed_symptoms = [s for s in profile.get("symptoms", []) if s != "unspecified malaise"]
            symptom_query = " ".join(affirmed_symptoms) if affirmed_symptoms else combined_text.strip()

        bert_res = self.bert_pipeline.predict([symptom_query], top_k=15)[0]
        raw_bert_preds = bert_res.get("predictions", [])
        uncertainty = bert_res.get("uncertainty", {})

        # LAYER 3.5: Medical Consistency & Clinical Outlier Re-Ranking
        consistency_res = self.consistency_validator.validate_and_rerank(
            user_input=combined_text,
            predictions=raw_bert_preds,
            age=sess.get("age"),
            timeline=profile.get("timeline", {})
        )
        validated_preds = consistency_res.get("reranked_predictions", raw_bert_preds)
        clinical_rationale = consistency_res.get("clinical_rationale", "")

        # ADAPTIVE CLARIFICATION: When uncertainty remains high after consistency re-ranking
        if len(validated_preds) >= 2:
            p0 = validated_preds[0].get("normalized_probability", validated_preds[0]["probability"])
            p1 = validated_preds[1].get("normalized_probability", validated_preds[1]["probability"])
            reranked_top2_gap = p0 - p1
            is_low_confidence = (p0 < 0.40) or (reranked_top2_gap < 0.15)
            # High-acuity emergencies must not stall patient triage with benign follow-up questions
            if validated_preds[0]["disease"] in ["Snake Bite", "Heart Attack", "Stroke", "Pulmonary Embolism"]:
                is_low_confidence = False
        else:
            is_low_confidence = False

        if is_low_confidence and sess["adaptive_followup_count"] < 1:
            sess["adaptive_followup_count"] += 1
            self.adaptive_followup_count += 1
            adaptive_msg = self.llm_client.generate_adaptive_clarification(
                top_predictions=validated_preds[:2],
                conversation_text=combined_text,
                language=active_lang
            )
            self.storage.save_triage_session(session_id, sess)
            return {
                "status": "FOLLOWUP_PENDING",
                "is_emergency": False,
                "is_adaptive_clarification": True,
                "message": adaptive_msg,
                "profile": profile,
                "decision": None,
                "uncertainty": uncertainty,
                "candidate_conditions": [p["disease"] for p in validated_preds[:2]]
            }

        # LAYER 4: Clinical Decision Layer
        decision_bundle = self.decision_layer.evaluate(
            bert_predictions=validated_preds,
            timeline=profile.get("timeline", {}),
            user_lat=user_lat,
            user_lon=user_lon
        )
        
        # Attach qualitative match categories and clinical rationale
        decision_bundle["clinical_rationale"] = clinical_rationale
        for i, cond in enumerate(decision_bundle.get("top_conditions", [])):
            if i < len(validated_preds):
                cond["match_category"] = validated_preds[i].get("match_category", "Strong Match")

        sess["last_decision"] = decision_bundle
        self.last_decision = decision_bundle

        # LAYER 5: Clean Response Synthesis (No emojis, no raw **, no hospital in text)
        final_response = self.llm_client.generate_triage_response(
            decision_bundle=decision_bundle,
            timeline=profile.get("timeline", {}),
            language=active_lang
        )

        self.storage.save_triage_session(session_id, sess)
        return {
            "status": "ASSESSMENT_COMPLETE",
            "is_emergency": False,
            "message": final_response,
            "profile": profile,
            "decision": decision_bundle
        }

import json
import urllib.request
import urllib.error
from typing import Optional, List, Dict, Any

from src.models.llm.specialist_engine import (
    build_specialist_llm_prompt,
    generate_native_specialist_response
)

class QwenLLMClient:
    """
    Lightweight, production-ready client for Qwen 2.5 7B.
    Connects to Ollama locally on http://localhost:11434.
    If Ollama is offline or unavailable, automatically falls back to native deterministic logic.
    """
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:7b"):
        self.base_url = base_url
        self.model = model
        self._available: Optional[bool] = None

    def is_available(self) -> bool:
        """
        Check if Ollama server is running and reachable.
        Cached after first successful check, with 1s timeout to keep edge triage fast.
        """
        if self._available is True:
            return True
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    self._available = True
                    return True
        except Exception:
            self._available = False
        return False

    def generate_json(self, prompt: str, system_prompt: str = "") -> dict:
        """
        Invoke Qwen 2.5 7B with native JSON mode constraint.
        Guarantees structured extraction format for symptom and timeline parsing.
        """
        if not self.is_available():
            raise ConnectionError("Ollama is not available for JSON extraction.")

        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for strict factual adherence
                "top_p": 0.9
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_text = data.get("response", "{}").strip()
            return json.loads(raw_text)

    def generate_triage_response(self, decision_bundle: dict, timeline: dict, language: str = "en") -> str:
        """
        Generate empathetic, clean triage response in English or Hindi without emojis or redundant hospital text.
        """
        if self.is_available():
            try:
                return self._generate_via_ollama(decision_bundle, timeline, language)
            except Exception as e:
                print(f"[QwenClient] Ollama call failed ({e}). Using native clean synthesis.")

        return self._generate_native(decision_bundle, timeline, language)

    def generate_adaptive_clarification(self, top_predictions: list, conversation_text: str, language: str = "en") -> str:
        """
        Dynamically prompt patient for differentiating clinical context when
        PubMedBERT confidence is ambiguous between top contending conditions.
        """
        if self.is_available():
            try:
                return self._generate_adaptive_via_ollama(top_predictions, conversation_text, language)
            except Exception as e:
                print(f"[QwenClient] Adaptive Ollama call failed ({e}). Using native differential rules.")

        return self._generate_native_adaptive(top_predictions, conversation_text, language)

    def generate_specialist_response(
        self,
        persona: str,
        user_message: str,
        clinical_context: Dict[str, Any],
        language: str = "en"
    ) -> str:
        """
        Generate prompt-tailored, clinically grounded response for specialized bots
        (nutri, derm, cardio, labs) in English or Hindi.
        Combines deterministic calculations (Holliday-Segar fluids, BMR, AHA BP stages, lab biomarkers)
        with LLM generation or dynamic intent-aware clinical fallback.
        """
        if self.is_available():
            try:
                return self._generate_specialist_via_ollama(persona, user_message, clinical_context, language)
            except Exception as e:
                print(f"[QwenClient] Specialist Ollama call failed for {persona} ({e}). Using native prompt-tailored engine.")

        return generate_native_specialist_response(persona, user_message, clinical_context, language)

    def _generate_specialist_via_ollama(
        self,
        persona: str,
        user_message: str,
        clinical_context: Dict[str, Any],
        language: str
    ) -> str:
        prompt = build_specialist_llm_prompt(persona, user_message, clinical_context, language)
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3}
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()

    def _generate_adaptive_via_ollama(self, top_predictions: list, conversation_text: str, language: str) -> str:
        c1 = top_predictions[0]["disease"] if len(top_predictions) > 0 else "Condition A"
        c2 = top_predictions[1]["disease"] if len(top_predictions) > 1 else "Condition B"

        prompt = f"""You are MediAssist AI, an expert clinical triage assistant.
The diagnostic model indicates clinical ambiguity between two possible conditions based on the patient's inquiry:
- Primary Contender: {c1}
- Secondary Contender: {c2}
Patient Inquiry: "{conversation_text}"
Language requested: {'Hindi (in Devanagari script)' if language == 'hi' else 'English'}

Task:
Formulate 1 to 2 empathetic, highly targeted clinical clarifying questions that help distinguish between {c1} and {c2}.
Ask about discriminating symptoms not yet mentioned in the patient's inquiry.
Do NOT provide a diagnosis or final triage yet.
Do NOT use decorative emojis.
Format with a polite 1-sentence intro followed by bullet points."""

        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2}
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()

    def _generate_native_adaptive(self, top_predictions: list, conversation_text: str, language: str) -> str:
        """
        Deterministic, clinically curated differential questions when Ollama is offline.
        """
        c1 = top_predictions[0]["disease"] if len(top_predictions) > 0 else "Condition A"
        c2 = top_predictions[1]["disease"] if len(top_predictions) > 1 else "Condition B"

        DIFFERENTIAL_QUESTIONS = {
            ("acute appendicitis", "acute pancreatitis"): {
                "en": (
                    f"To accurately evaluate {c1} versus {c2}, could you clarify:\n"
                    "• Has the pain shifted to your lower right abdomen, or does it radiate straight through to your back?\n"
                    "• Does leaning forward slightly ease the pain?"
                ),
                "hi": (
                    f"{c1} और {c2} में अंतर समझने के लिए कृपया बताएं:\n"
                    "• क्या दर्द पेट के निचले दाहिने हिस्से में जा रहा है, या पीठ की तरफ फैलता है?\n"
                    "• क्या आगे झुकने से दर्द में थोड़ा आराम मिलता है?"
                )
            },
            ("acne", "pcos"): {
                "en": (
                    f"To distinguish {c1} from {c2}, could you share:\n"
                    "• Have you noticed menstrual irregularities or skipped periods?\n"
                    "• Have you experienced unexpected weight gain or facial hair changes?"
                ),
                "hi": (
                    f"{c1} और {c2} में सही अंतर करने के लिए कृपया बताएं:\n"
                    "• क्या आपकी माहवारी (periods) अनियमित या देर से हो रही है?\n"
                    "• क्या हाल ही में अचानक वजन बढ़ा है या चेहरे पर अनचाहे बाल दिखे हैं?"
                )
            },
            ("dengue", "malaria"): {
                "en": (
                    f"To distinguish between {c1} and {c2}:\n"
                    "• Do you have pain behind your eyes or severe aching in your joints?\n"
                    "• Does the fever come with shaking chills and intense sweating cycles?"
                ),
                "hi": (
                    f"{c1} और {c2} में सटीक अंतर के लिए:\n"
                    "• क्या आंखों के पीछे गहरा दर्द या जोड़ों में तेज ऐंठन है?\n"
                    "• क्या कंपकंपी के साथ तेज पसीना और बुखार का चक्र महसूस हो रहा है?"
                )
            }
        }

        matched = None
        for key in DIFFERENTIAL_QUESTIONS:
            if set(key) == {c1.lower(), c2.lower()}:
                matched = DIFFERENTIAL_QUESTIONS[key]
                break

        if matched:
            return matched.get(language, matched["en"])

        if language == "hi":
            return (
                f"आपके बताए गए लक्षणों में {c1} और {c2} दोनों की संभावनाएं दिख रही हैं। अधिक सटीक आकलन के लिए कृपया बताएं:\n"
                f"• क्या शरीर के किसी खास हिस्से में कोई विशिष्ट दर्द, सूजन या दाने हैं?\n"
                f"• क्या इसके साथ कोई अन्य लक्षण (जैसे बुखार, चक्कर, पेट में परेशानी या सांस लेने में बदलाव) भी हैं?"
            )
        else:
            return (
                f"Your symptoms share characteristics with both {c1} and {c2}. To help provide an accurate assessment, could you clarify:\n"
                f"• Have you noticed any specific localized discomfort, swelling, or stiffness in a particular area?\n"
                f"• Are you experiencing any accompanying symptoms (such as fever, dizziness, or mobility changes)?"
            )

    def _generate_via_ollama(self, decision_bundle: dict, timeline: dict, language: str) -> str:
        prompt = f"""You are MediAssist AI, an empathetic healthcare triage assistant.
Generate a clean, professional triage assessment in {'Hindi' if language == 'hi' else 'English'}.

Strictly follow these guidelines:
1. Do NOT use decorative emojis (such as 📊, ⏱️, 👉, ⚠️, 🚩, 🏥).
2. Do NOT use double-asterisk (**) bold markers. Use clean plain section headings.
3. Do NOT include hospital listings in the text (they are displayed in a separate interactive UI card).
4. Do NOT show percentage matches; show qualitative categories (e.g. Strong Match, Moderate Match, Possible Consideration).
5. If provided, include the Clinical Rationale: "{decision_bundle.get('clinical_rationale', '')}".

Clinical Data:
- Suspected conditions: {json.dumps(decision_bundle.get('top_conditions'))}
- Urgency: {decision_bundle.get('urgency_level')}
- Recommended timeframe: {decision_bundle.get('action_timeframe')}
- Supportive home care: {json.dumps(decision_bundle.get('home_care'))}
- Red flags: {json.dumps(decision_bundle.get('red_flags'))}

Include a standard 1-sentence Medical Disclaimer at the end."""

        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()

    def _generate_native(self, decision_bundle: dict, timeline: dict, language: str) -> str:
        top_conditions = decision_bundle.get("top_conditions", [])
        urgency = decision_bundle.get("urgency_level", "Moderate")
        action_timeframe = decision_bundle.get("action_timeframe", "")
        home_care = decision_bundle.get("home_care", [])
        red_flags = decision_bundle.get("red_flags", [])
        clinical_rationale = decision_bundle.get("clinical_rationale", "")

        default_categories = ["Strong Match", "Moderate Match", "Possible Consideration"]

        if language == "hi":
            # Clean Hindi Response Format (No emojis, no raw **, no hospital text)
            urgency_hi = {"Low": "सामान्य (Low)", "Moderate": "मध्यम (Moderate)", "High": "गंभीर (High)"}.get(urgency, urgency)
            out = "प्रारंभिक स्वास्थ्य विश्लेषण\n\n"
            out += "संभावित स्थितियां:\n"
            for i, c in enumerate(top_conditions[:3]):
                cat = c.get("match_category", default_categories[i] if i < len(default_categories) else "संभावित")
                out += f"{i+1}. {c['condition']} — {cat}\n"

            if clinical_rationale:
                out += f"\nचिकित्सीय कारण (Clinical Rationale):\n{clinical_rationale}\n"

            out += f"\nआवश्यकता स्तर: {urgency_hi}\n"
            out += f"सलाह: {action_timeframe}\n"

            if home_care:
                out += "\nसहायक घरेलू देखभाल:\n"
                for tip in home_care:
                    out += f"• {tip}\n"
            else:
                out += "\nकृपया ध्यान दें: इस स्थिति में घरेलू उपचार सुरक्षित नहीं है। सीधे डॉक्टर से परामर्श करें।\n"

            if red_flags:
                out += "\nडॉक्टर को कब तुरंत दिखाएं:\n"
                for rf in red_flags:
                    out += f"• {rf}\n"

            out += "\nचिकित्सा अस्वीकरण: यह केवल एक प्रारंभिक कंप्यूटर-जनित सुझाव है, कोई अंतिम चिकित्सा निदान नहीं। कृपया किसी योग्य डॉक्टर से संपर्क करें।"
        else:
            # Clean English Response Format (No emojis, no raw **, no hospital text)
            out = "Clinical Triage Assessment\n\n"
            out += "Suspected Conditions:\n"
            for i, c in enumerate(top_conditions[:3]):
                cat = c.get("match_category", default_categories[i] if i < len(default_categories) else "Possible Consideration")
                out += f"{i+1}. {c['condition']} — {cat}\n"

            if clinical_rationale:
                out += f"\nClinical Rationale:\n{clinical_rationale}\n"

            out += f"\nUrgency Level: {urgency}\n"
            out += f"Recommended Action: {action_timeframe}\n"

            if home_care:
                out += "\nSupportive Self-Care Guidelines:\n"
                for tip in home_care:
                    out += f"• {tip}\n"
            else:
                out += "\nCaution: Direct medical evaluation is advised for this presentation before starting home care.\n"

            if red_flags:
                out += "\nRed-Flag Warning Signs:\n"
                for rf in red_flags:
                    out += f"• {rf}\n"

            out += "\nMedical Disclaimer: MediAssist AI provides preliminary triage guidance only, not a definitive clinical diagnosis. Always consult a qualified medical professional for confirmation."

        return out

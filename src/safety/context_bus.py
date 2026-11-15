"""
context_bus.py
==============
Shared Patient Context Bus maintaining real-time session state across all 5 specialist personas.
Enables seamless cross-tab clinical awareness (Triage findings feed into Labs, Cardio, Derm, and Nutri).
"""

from typing import Dict, Any, Optional, List
import time
import threading
from src.safety.session_storage import SQLiteSessionStorage

class PatientContext:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = time.time()
        self.updated_at = time.time()
        
        # Clinical Demographics
        self.demographics: Dict[str, Any] = {
            "age": 30,
            "gender": "male",
            "weight_kg": 65.0,
            "height_cm": 170.0,
            "zone": "Central Bangalore",
            "latitude": 12.9716,
            "longitude": 77.5946
        }
        
        # Extracted Symptom Timeline (from Dr. Aegis)
        self.timeline: Dict[str, Any] = {
            "symptoms": [],
            "duration_days": 1,
            "severity": "mild",
            "progression": "stable",
            "onset": "recently"
        }
        
        # Fine-Tuned PubMedBERT Disease Classifications
        self.bert_predictions: List[Dict[str, Any]] = []
        self.urgency_level: str = "Low"
        
        # Hemodynamic Vitals (from CardioVitals)
        self.vitals: Dict[str, Any] = {}
        
        # Laboratory Biomarkers (from PathoLab AI)
        self.lab_biomarkers: List[Dict[str, Any]] = []
        
        # Cutaneous Symptoms (from DermVision)
        self.cutaneous_features: Dict[str, Any] = {}
        
        # Bangalore Specialty Hospital Recommendations
        self.recommended_hospitals: List[Dict[str, Any]] = []

    def update_demographics(self, data: Dict[str, Any]):
        self.demographics.update({k: v for k, v in data.items() if v is not None})
        self.updated_at = time.time()
        self._persist()

    def update_timeline(self, data: Dict[str, Any]):
        self.timeline.update({k: v for k, v in data.items() if v is not None})
        self.updated_at = time.time()
        self._persist()

    def update_bert_predictions(self, preds: List[Dict[str, Any]], urgency: str = "Moderate"):
        self.bert_predictions = preds
        self.urgency_level = urgency
        self.updated_at = time.time()
        self._persist()

    def update_vitals(self, vitals_data: Dict[str, Any]):
        self.vitals.update(vitals_data)
        self.updated_at = time.time()
        self._persist()

    def update_labs(self, lab_items: List[Dict[str, Any]]):
        self.lab_biomarkers = lab_items
        self.updated_at = time.time()
        self._persist()

    def _persist(self):
        try:
            storage = SQLiteSessionStorage()
            storage.save_context(self.session_id, self.to_dict())
        except Exception:
            pass

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatientContext":
        ctx = cls(session_id=data.get("session_id", "default_patient"))
        ctx.demographics = data.get("demographics", ctx.demographics)
        ctx.timeline = data.get("timeline", ctx.timeline)
        ctx.bert_predictions = data.get("bert_predictions", [])
        ctx.urgency_level = data.get("urgency_level", "Low")
        ctx.vitals = data.get("vitals", {})
        ctx.lab_biomarkers = data.get("lab_biomarkers", [])
        ctx.cutaneous_features = data.get("cutaneous_features", {})
        ctx.recommended_hospitals = data.get("recommended_hospitals", [])
        ctx.updated_at = data.get("updated_at", time.time())
        return ctx

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "demographics": self.demographics,
            "timeline": self.timeline,
            "bert_predictions": self.bert_predictions,
            "urgency_level": self.urgency_level,
            "vitals": self.vitals,
            "lab_biomarkers": self.lab_biomarkers,
            "cutaneous_features": self.cutaneous_features,
            "recommended_hospitals": self.recommended_hospitals,
            "updated_at": self.updated_at
        }


class SharedPatientContextBus:
    """Thread-safe singleton registry of patient clinical contexts with SQLite backing."""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SharedPatientContextBus, cls).__new__(cls)
                cls._instance.contexts: Dict[str, PatientContext] = {}
                cls._instance.storage = SQLiteSessionStorage()
            return cls._instance

    def get_context(self, session_id: str = "default_patient") -> PatientContext:
        with self._lock:
            if session_id not in self.contexts:
                # Attempt to recover from SQLite persistent storage
                persisted = self.storage.load_context(session_id)
                if persisted:
                    self.contexts[session_id] = PatientContext.from_dict(persisted)
                else:
                    self.contexts[session_id] = PatientContext(session_id)
                    self.storage.save_context(session_id, self.contexts[session_id].to_dict())
            return self.contexts[session_id]

    def reset_context(self, session_id: str = "default_patient") -> None:
        with self._lock:
            if session_id in self.contexts:
                del self.contexts[session_id]
            self.storage.delete_context(session_id)

    def reset_all(self) -> None:
        with self._lock:
            self.contexts.clear()
            self.storage.clear_all_contexts()

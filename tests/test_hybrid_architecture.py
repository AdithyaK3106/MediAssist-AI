import pytest
from src.conversational.triage_orchestrator import MediAssistTriageOrchestrator
from src.safety.emergency_firewall import EmergencySafetyFirewall
from src.conversational.timeline_extractor import SymptomTimelineExtractor
from src.safety.decision_layer import ClinicalDecisionLayer

@pytest.fixture
def orchestrator():
    orch = MediAssistTriageOrchestrator()
    orch.reset()
    return orch

@pytest.fixture
def firewall():
    return EmergencySafetyFirewall()

@pytest.fixture
def extractor():
    return SymptomTimelineExtractor()

@pytest.fixture
def decision_layer():
    return ClinicalDecisionLayer()

# 1. Emergency Safety Firewall Tests (Veto Authority)
def test_stroke_emergency_veto(firewall):
    res = firewall.evaluate("Sudden slurred speech and facial drooping on one side")
    assert res["is_emergency"] is True
    assert "Neurological Emergency" in res["categories"][0]
    assert "🚨 CRITICAL MEDICAL EMERGENCY" in res["guidance_en"]

def test_cardiac_emergency_veto(firewall):
    res = firewall.evaluate("Severe crushing chest pain radiating to left arm")
    assert res["is_emergency"] is True
    assert "Cardiac Emergency" in res["categories"][0]

def test_respiratory_emergency_veto(firewall):
    res = firewall.evaluate("I am coughing up blood and cannot breathe")
    assert res["is_emergency"] is True
    assert "Respiratory Emergency" in res["categories"][0]

def test_hemorrhagic_warning_veto(firewall):
    res = firewall.evaluate("High fever with bleeding gums and blood in vomit")
    assert res["is_emergency"] is True
    assert "Hemorrhagic Warning" in res["categories"][0]

def test_routine_symptoms_pass_firewall(firewall):
    res = firewall.evaluate("I have a mild runny nose and sneezing for 2 days")
    assert res["is_emergency"] is False

# 2. Timeline Extraction Tests
def test_timeline_extraction_duration_and_severity(extractor):
    text = "I have had severe fever and body aches for 3 days and it is getting worse"
    profile = extractor.extract(text)
    assert "fever" in profile["symptoms"]
    assert profile["timeline"]["duration_days"] == 3
    assert profile["timeline"]["severity"] == "severe"
    assert profile["timeline"]["progression"] == "worsening"

def test_hindi_language_detection(extractor):
    text = "मुझे 4 दिन से बुखार और सिर दर्द है"
    profile = extractor.extract(text)
    assert profile["language"] == "hi"

# 3. Decision Layer & Home Care Gating Tests
def test_home_care_strictly_blocked_for_high_severity(decision_layer):
    bert_preds = [{"disease": "Dengue", "probability": 0.85}]
    timeline = {"duration_days": 3, "severity": "moderate", "progression": "worsening"}
    res = decision_layer.evaluate(bert_preds, timeline)
    
    # Dengue is a high-severity condition -> home care must be blocked
    assert res["urgency_level"] == "High"
    assert res["allow_home_care"] is False
    assert len(res["home_care"]) == 0
    assert len(res["hospitals"]) > 0

def test_home_care_allowed_for_low_severity(decision_layer):
    bert_preds = [{"disease": "Common Cold", "probability": 0.80}]
    timeline = {"duration_days": 1, "severity": "mild", "progression": "stable"}
    res = decision_layer.evaluate(bert_preds, timeline)
    
    assert res["urgency_level"] == "Low"
    assert res["allow_home_care"] is True
    assert len(res["home_care"]) > 0

# 4. End-to-End Orchestrator Multi-Turn Tests
def test_orchestrator_turn_progression(orchestrator):
    orchestrator.reset()
    # Turn 1: Vague -> Expect timeline follow-up question
    t1 = orchestrator.process_message("I have a cough and mild fever")
    assert t1["status"] == "FOLLOWUP_PENDING"
    assert "Is your condition worsening" in t1["message"] or "answer:" in t1["message"]

    # Turn 2: Timeline provided -> If low confidence, model asks adaptive clinical questions
    t2 = orchestrator.process_message("It has been 2 days and it is staying about the same")
    if t2["status"] == "FOLLOWUP_PENDING":
        assert t2.get("is_adaptive_clarification") is True
        assert len(t2.get("candidate_conditions", [])) >= 2
        # Turn 3: User answers differentiating questions -> Expect complete assessment
        t3 = orchestrator.process_message("No wheezing, but I have diarrhea and stomach cramps")
        assert t3["status"] == "ASSESSMENT_COMPLETE"
        assert ("Suspected Conditions:" in t3["message"] or "Top Possible Conditions:" in t3["message"])
        assert "Urgency Level:" in t3["message"]
        assert "Medical Disclaimer:" in t3["message"]
    else:
        assert t2["status"] == "ASSESSMENT_COMPLETE"
        assert ("Suspected Conditions:" in t2["message"] or "Top Possible Conditions:" in t2["message"])
        assert "Urgency Level:" in t2["message"]
        assert "Medical Disclaimer:" in t2["message"]

def test_adaptive_clinical_clarification_trigger(orchestrator):
    orchestrator.reset()
    # Input with ambiguous overlap (Acne vs PCOS)
    t1 = orchestrator.process_message("I have facial acne and some breakouts for 2 months")
    if t1["status"] == "FOLLOWUP_PENDING" and not t1.get("is_adaptive_clarification"):
        t2 = orchestrator.process_message("It is staying about the same")
    else:
        t2 = t1

    # Should ask adaptive question targeting menstrual regularity or weight gain
    if t2["status"] == "FOLLOWUP_PENDING" and t2.get("is_adaptive_clarification"):
        assert "menstrual" in t2["message"].lower() or "periods" in t2["message"].lower() or "weight" in t2["message"].lower() or "distinguish" in t2["message"].lower()
        # Answer clarifying irregular cycles
        t3 = orchestrator.process_message("Yes my periods are very irregular and delayed by 3 weeks")
        assert t3["status"] == "ASSESSMENT_COMPLETE"
        top_conds = [c["condition"] for c in orchestrator.last_decision.get("top_conditions", [])]
        assert any("PCOS" in c or "Acne" in c for c in top_conds)

def test_orchestrator_emergency_immediate_halt(orchestrator):
    # Emergency should trigger immediately on Turn 1
    t = orchestrator.process_message("I have slurred speech and facial weakness")
    assert t["status"] == "EMERGENCY_OVERRIDE"
    assert t["is_emergency"] is True
    assert "Top Possible Conditions" not in t["message"] # Verify BERT was bypassed

def test_regional_snake_bite_triage(orchestrator):
    orchestrator.reset()
    # Turn 1
    t1 = orchestrator.process_message("I was bitten on my foot in the field, I have puncture marks and swelling")
    assert t1["status"] in ["FOLLOWUP_PENDING", "ASSESSMENT_COMPLETE"]
    
    # Turn 2 if needed
    if t1["status"] == "FOLLOWUP_PENDING":
        t2 = orchestrator.process_message("It happened 1 hour ago and pain is getting worse quickly")
    else:
        t2 = t1
        
    assert t2["status"] == "ASSESSMENT_COMPLETE"
    decision = orchestrator.last_decision
    assert decision["urgency_level"] == "High"
    assert decision["allow_home_care"] is False
    # Verify Snake Bite is the top predicted condition
    top_cond = decision["top_conditions"][0]["condition"]
    assert "Snake Bite" in top_cond

def test_regional_scabies_triage(orchestrator):
    orchestrator.reset()
    t1 = orchestrator.process_message("Severe itching between my fingers and wrists that is worse at night with red bumps")
    if t1["status"] == "FOLLOWUP_PENDING":
        t2 = orchestrator.process_message("It has been 7 days and stable")
    else:
        t2 = t1
    assert t2["status"] == "ASSESSMENT_COMPLETE"
    decision = orchestrator.last_decision
    top_cond = decision["top_conditions"][0]["condition"]
    assert "Scabies" in top_cond

def test_age47_joint_pain_diagnoses_osteoarthritis_not_dengue(orchestrator):
    orchestrator.reset()
    # Turn 1: Joint pain in knees and shoulder at age 47
    t1 = orchestrator.process_message("I have joint pains in knees and shoulder. My age is 47")
    if t1["status"] == "FOLLOWUP_PENDING":
        # Turn 2: Followup answered confirming 3 weeks and explicitly NO FEVER
        t2 = orchestrator.process_message("For about 3 weeks now, it is worsening gradually. No fever.")
    else:
        t2 = t1
    
    if t2["status"] == "FOLLOWUP_PENDING":
        t3 = orchestrator.process_message("No swelling or fever, just joint stiffness in knees and shoulders")
        res = t3
    else:
        res = t2
        
    assert res["status"] == "ASSESSMENT_COMPLETE"
    top_conds = [c["condition"] for c in orchestrator.last_decision.get("top_conditions", [])]
    assert "Dengue" not in top_conds[0]
    assert "Malaria" not in top_conds[0]
    assert any(c in ["Osteoarthritis", "Arthritis", "Cervical Spondylosis", "Vitamin D Deficiency"] for c in top_conds)
    assert "Clinical Rationale:" in res["message"]

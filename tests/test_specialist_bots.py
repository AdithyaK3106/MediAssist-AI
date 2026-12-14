"""
test_specialist_bots.py
=======================
Tests ensuring all 4 specialized bots (NutriCare, DermVision, CardioVitals, PathoLab AI)
provide prompt-tailored, clinically grounded outputs for distinct user queries,
rather than returning identical canned responses.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

@pytest.fixture(scope="module")
def client():
    return TestClient(app)

def test_nutribot_tailors_to_distinct_prompts(client):
    # Prompt 1: Diabetes
    r1 = client.post("/api/chat", json={
        "message": "Can I eat rice and sugar with type 2 diabetes?",
        "channel_id": "nutri"
    })
    assert r1.status_code == 200
    msg1 = r1.json()["message"]

    # Prompt 2: Uric Acid & Gout
    r2 = client.post("/api/chat", json={
        "message": "What should I eat to reduce uric acid and joint pain from gout?",
        "channel_id": "nutri"
    })
    assert r2.status_code == 200
    msg2 = r2.json()["message"]

    # Prompt 3: Severe Vomiting & Dehydration
    r3 = client.post("/api/chat", json={
        "message": "I have non-stop vomiting and loose motions, very dehydrated",
        "channel_id": "nutri"
    })
    assert r3.status_code == 200
    msg3 = r3.json()["message"]

    # Assert distinct prompt tailoring
    assert msg1 != msg2
    assert msg2 != msg3
    assert msg1 != msg3

    assert any(w in msg1.lower() for w in ["glycemic", "glucose", "sugar", "carbohydrates", "methi", "fiber"])
    assert any(w in msg2.lower() for w in ["purine", "urate", "gout", "uric", "cherries", "renal"])
    assert any(w in msg3.lower() for w in ["ors", "brat", "dehydration", "fluid", "enteric", "electrolytes"])


def test_dermbot_tailors_to_distinct_prompts(client):
    # Prompt 1: Acne Breakouts
    r1 = client.post("/api/chat", json={
        "message": "I have sudden painful acne pimples and oily breakouts on my cheeks",
        "channel_id": "derm"
    })
    assert r1.status_code == 200
    msg1 = r1.json()["message"]

    # Prompt 2: Eczema & Dry Peeling Skin
    r2 = client.post("/api/chat", json={
        "message": "My skin has dry flaking patches with intense itching on inner elbows",
        "channel_id": "derm"
    })
    assert r2.status_code == 200
    msg2 = r2.json()["message"]

    # Assert distinct prompt tailoring
    assert msg1 != msg2
    assert any(w in msg1.lower() for w in ["acne", "cleanser", "non-comedogenic", "picking", "hyperpigmentation", "pillowcase"])
    assert any(w in msg2.lower() for w in ["eczema", "soak", "emollient", "ceramide", "lukewarm", "barrier"])


def test_cardiobot_tailors_to_distinct_prompts(client):
    # Prompt 1: Tachycardia / Racing Pulse
    r1 = client.post("/api/chat", json={
        "message": "My resting pulse is 112 bpm and heart is racing while sitting",
        "channel_id": "cardio"
    })
    assert r1.status_code == 200
    msg1 = r1.json()["message"]

    # Prompt 2: Non-pharmacological BP reduction
    r2 = client.post("/api/chat", json={
        "message": "How can I lower my blood pressure naturally without medications?",
        "channel_id": "cardio"
    })
    assert r2.status_code == 200
    msg2 = r2.json()["message"]

    # Assert distinct prompt tailoring
    assert msg1 != msg2
    assert any(w in msg1.lower() for w in ["pulse", "heart rate", "tachycardia", "vagal", "60–100", "palpitations"])
    assert any(w in msg2.lower() for w in ["dash", "sodium", "aerobic", "salt", "lifestyle", "potassium"])


def test_patholab_tailors_to_distinct_prompts(client):
    # Prompt 1: Low Platelets in Dengue
    r1 = client.post("/api/chat", json={
        "message": "My platelet count dropped to 95,000 /µL in dengue fever",
        "channel_id": "labs"
    })
    assert r1.status_code == 200
    msg1 = r1.json()["message"]

    # Prompt 2: Anemia & Low Hemoglobin
    r2 = client.post("/api/chat", json={
        "message": "My hemoglobin is only 9.2 g/dL and I feel very fatigued",
        "channel_id": "labs"
    })
    assert r2.status_code == 200
    msg2 = r2.json()["message"]

    # Assert distinct prompt tailoring
    assert msg1 != msg2
    assert any(w in msg1.lower() for w in ["platelet", "thrombocytopenia", "dengue", "hemostatic", "nsaid"])
    assert any(w in msg2.lower() for w in ["hemoglobin", "anemia", "oxygen", "ferritin", "iron"])


def test_specialists_hindi_support(client):
    # Test Nutribot in Hindi
    r = client.post("/api/chat", json={
        "message": "यूरिक एसिड कम करने के लिए क्या खाना चाहिए?",
        "channel_id": "nutri",
        "language": "hi"
    })
    assert r.status_code == 200
    msg = r.json()["message"]
    assert any(w in msg for w in ["यूरिक", "प्यूरीन", "गाउट", "दूध", "चेरी"])

if __name__ == "__main__":
    cl = TestClient(app)
    print("Testing NutriCare...")
    test_nutribot_tailors_to_distinct_prompts(cl)
    print("Testing DermVision...")
    test_dermbot_tailors_to_distinct_prompts(cl)
    print("Testing CardioVitals...")
    test_cardiobot_tailors_to_distinct_prompts(cl)
    print("Testing PathoLab AI...")
    test_patholab_tailors_to_distinct_prompts(cl)
    print("Testing Hindi support...")
    test_specialists_hindi_support(cl)
    print("\nALL SPECIALIST BOT TAILORING TESTS PASSED PERFECTLY!")

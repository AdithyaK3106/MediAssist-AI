import sys
import re
from pathlib import Path
from typing import List, Optional, Dict, Any
import asyncio
import json
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── PATH SETUP ─────────────────────────────────────────────────────────────
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.conversational.triage_orchestrator import MediAssistTriageOrchestrator
from src.safety.emergency_firewall import EmergencySafetyFirewall
from src.safety.clinical_math import (
    calculate_hemodynamics,
    calculate_hydration_and_energy,
    evaluate_lab_biomarkers
)
from src.safety.context_bus import SharedPatientContextBus
from src.models.vision.lab_parser import MultiModalLabParser
from src.recommendation.recommender import HospitalRecommender
from src.models.llm.qwen_client import QwenLLMClient

app = FastAPI(
    title="MediAssist AI — 5-Specialist Clinical Healthcare API",
    description="Safety-Aware Medical AI API powering 5 WhatsApp Specialist Personas with Shared Patient Context Bus and Bangalore Hospital Routing",
    version="3.0.0"
)

# ── CORS MIDDLEWARE ─────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── CORE ENGINES & SINGLETONS ───────────────────────────────────────────────
context_bus = SharedPatientContextBus()
firewall = EmergencySafetyFirewall()
hospital_recommender = HospitalRecommender()
llm_client = QwenLLMClient()
triage_orchestrator = MediAssistTriageOrchestrator()

# ── SCHEMAS ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    channel_id: Optional[str] = "triage"
    session_id: Optional[str] = "default_patient"
    latitude: Optional[float] = 12.9716
    longitude: Optional[float] = 77.5946
    demographics: Optional[Dict[str, Any]] = None
    language: Optional[str] = "en"

class TriageRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_patient"
    latitude: Optional[float] = 12.9716
    longitude: Optional[float] = 77.5946
    language: Optional[str] = "en"

class CardioRequest(BaseModel):
    sbp: Optional[int] = 120
    dbp: Optional[int] = 80
    pulse: Optional[int] = 75
    age: Optional[int] = None
    session_id: Optional[str] = "default_patient"
    latitude: Optional[float] = 12.9716
    longitude: Optional[float] = 77.5946
    message: Optional[str] = None
    language: Optional[str] = "en"

class NutriRequest(BaseModel):
    message: Optional[str] = None
    weight_kg: Optional[float] = 65.0
    temperature_c: Optional[float] = 37.0
    age_years: Optional[int] = 30
    gender: Optional[str] = "male"
    fever_days: Optional[int] = 1
    session_id: Optional[str] = "default_patient"
    language: Optional[str] = "en"

class DermRequest(BaseModel):
    message: str
    lesion_site: Optional[str] = "general"
    blanching: Optional[bool] = True
    session_id: Optional[str] = "default_patient"
    language: Optional[str] = "en"

class LabTextRequest(BaseModel):
    report_text: str
    session_id: Optional[str] = "default_patient"
    age: Optional[int] = 30
    gender: Optional[str] = "male"
    language: Optional[str] = "en"

# ── ROOT & SYSTEM HEALTH ────────────────────────────────────────────────────
@app.get("/")
@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "system": "MediAssist AI 5-Specialist Healthcare Framework",
        "version": "3.0.0",
        "supported_channels": ["triage", "labs", "cardio", "derm", "nutri"],
        "medication_recommendations": "STRICTLY_DISABLED (Clinical Safety Guardrail)",
        "llm_available": llm_client.is_available(),
        "total_bangalore_hospitals": len(hospital_recommender.df) if hospital_recommender.df is not None else 0
    }

# ── SPECIALIST DIRECTORY (5 PERSONAS ONLY) ──────────────────────────────────
@app.get("/api/specialists")
async def get_specialists():
    return [
        {
            "id": "triage",
            "name": "Dr. Aegis — General Triage",
            "roleBadge": "[Triage]",
            "category": "triage",
            "avatarColor": "#00a884",
            "isPinned": True,
            "description": "General clinical triage, timeline extraction, PubMedBERT condition classification, and safety firewall."
        },
        {
            "id": "labs",
            "name": "PathoLab AI — Lab Report Analyzer",
            "roleBadge": "[Labs]",
            "category": "labs",
            "avatarColor": "#3b82f6",
            "isPinned": False,
            "description": "Multi-modal PDF/image CBC analyzer, reference range grading, and thrombocytopenia/anemia alerting."
        },
        {
            "id": "cardio",
            "name": "CardioVitals — BP & Heart Tracker",
            "roleBadge": "[Vitals]",
            "category": "specialists",
            "avatarColor": "#ef4444",
            "isPinned": False,
            "description": "AHA/ACC 2017 Blood Pressure staging, Mean Arterial Pressure (MAP), pulse pressure, and hypertensive crisis veto."
        },
        {
            "id": "derm",
            "name": "DermVision — Skin & Rash Triage",
            "roleBadge": "[Derm]",
            "category": "specialists",
            "avatarColor": "#ec4899",
            "isPinned": False,
            "description": "Cutaneous symptom evaluation, lesion border and blanching test analysis, and anaphylaxis/mucosal screening."
        },
        {
            "id": "nutri",
            "name": "NutriCare — Diet & Recovery",
            "roleBadge": "[Diet]",
            "category": "specialists",
            "avatarColor": "#10b981",
            "isPinned": False,
            "description": "Clinical hydration deficit calculation, WHO Reduced Osmolarity ORS formula, and Indian post-illness meal planning."
        }
    ]

# ── SHARED CONTEXT BUS INSPECTION & MANAGEMENT ──────────────────────────────
@app.get("/api/session/{session_id}/context")
async def get_session_context(session_id: str):
    ctx = context_bus.get_context(session_id)
    return ctx.to_dict()

@app.post("/api/session/{session_id}/reset")
@app.post("/reset")
@app.post("/api/reset")
async def reset_session(session_id: str = "default_patient"):
    context_bus.reset_context(session_id)
    triage_orchestrator.reset(session_id=session_id)
    return {
        "status": "session_reset_successful",
        "message": f"Session context '{session_id}' and triage memory cleared."
    }

# ── STANDALONE ENDPOINT: TRIAGE ─────────────────────────────────────────────
@app.post("/api/triage")
@app.post("/triage")
async def process_triage(req: TriageRequest):
    session_id = req.session_id or "default_patient"
    ctx = context_bus.get_context(session_id)
    
    # Language selection (explicit preference or auto-detection)
    lang = req.language or "en"
    if lang != "hi":
        has_devanagari = bool(re.search(r'[\u0900-\u097F]', req.message))
        hindi_tokens = ["bukhar", "dard", "khansi", "ulti", "thand", "pet", "sar", "din", "se", "hai", "seene", "chhati", "saans", "behosh"]
        if has_devanagari or any(token in req.message.lower().split() for token in hindi_tokens):
            lang = "hi"

    # 1. Global Pre-Inference Emergency Safety Firewall
    emergency_res = firewall.evaluate(req.message)
    if emergency_res.get("is_emergency"):
        contacts = emergency_res.get("contacts", {})
        guidance = emergency_res.get("guidance_hi" if lang == "hi" else "guidance_en", "Critical Medical Emergency detected.")
        if lang == "hi":
            contacts_text = f"\n\nआपातकालीन संपर्क: राष्ट्रीय आपातकाल: {contacts.get('national_emergency', '112')} | एम्बुलेंस: {contacts.get('ambulance', '108')}"
            quick_replies = ["112 पर आपातकालीन कॉल करें", "निकटतम इमरजेंसी वार्ड", "आपातकालीन प्राथमिक चिकित्सा"]
        else:
            contacts_text = f"\n\nEmergency Contacts: National Emergency: {contacts.get('national_emergency', '112')} | Ambulance: {contacts.get('ambulance', '108')}"
            quick_replies = ["Call 112 Emergency", "Nearest ER Route", "Emergency First Aid"]
        
        # Route nearest emergency facilities
        emergency_hospitals = hospital_recommender.get_recommendations(
            user_lat=req.latitude, user_lon=req.longitude, persona="triage", top_k=3
        )
        ctx.recommended_hospitals = emergency_hospitals

        return {
            "status": "EMERGENCY_OVERRIDE",
            "is_emergency": True,
            "message": guidance + contacts_text,
            "recommended_hospitals": emergency_hospitals,
            "referral_card": None,
            "quick_replies": quick_replies
        }

    # 2. Execute 5-Layer Master Orchestrator
    triage_res = triage_orchestrator.process_message(
        user_message=req.message,
        session_id=session_id,
        user_lat=req.latitude,
        user_lon=req.longitude,
        language=lang
    )

    # 3. Synchronize with Shared Context Bus
    profile = triage_res.get("profile", {})
    decision = triage_res.get("decision", {})
    if profile.get("timeline"):
        ctx.update_timeline(profile["timeline"])
    if profile.get("age"):
        ctx.update_demographics({"age": profile["age"]})
    if decision and decision.get("top_conditions"):
        ctx.update_bert_predictions(decision["top_conditions"], decision.get("urgency_level", "Moderate"))

    # 4. Bangalore Hospital Routing (Persona Weighted)
    routed_hospitals = hospital_recommender.get_recommendations(
        user_lat=req.latitude, user_lon=req.longitude, persona="triage", top_k=3
    )
    ctx.recommended_hospitals = routed_hospitals

    # 5. Dynamic Specialist Referral Cards
    referral_card = None
    q = req.message.lower()
    if any(w in q for w in ["blood", "cbc", "platelet", "lab", "test", "report", "hemoglobin", "wbc", "khoon"]):
        referral_card = {
            "targetChannelId": "labs",
            "specialistName": "PathoLab AI — Lab Report Analyzer",
            "specialtyBadge": "[Labs]",
            "avatarColor": "#3b82f6",
            "description": "अपनी सीबीसी रिपोर्ट अपलोड करें या प्लेटलेट्स और संक्रमण मार्करों की जांच करें।" if lang == "hi" else "Upload a CBC report or paste values to interpret platelets and infection markers.",
            "buttonText": "पैथोलैब से परामर्श करें" if lang == "hi" else "Message PathoLab AI",
            "promptPreset": "कृपया मेरी रक्त परीक्षण (CBC) रिपोर्ट का विश्लेषण करें।" if lang == "hi" else "Please analyze my blood test report and CBC values."
        }
    elif any(w in q for w in ["bp", "blood pressure", "heart", "pulse", "palpitation", "chest"]):
        referral_card = {
            "targetChannelId": "cardio",
            "specialistName": "CardioVitals — BP & Heart Tracker",
            "specialtyBadge": "[Vitals]",
            "avatarColor": "#ef4444",
            "description": "रक्तचाप (BP) दर्ज करें ताकि औसत धमनी दबाव (MAP) और हृदय स्थिति की गणना की जा सके।" if lang == "hi" else "Log blood pressure to calculate Mean Arterial Pressure (MAP) and AHA stage.",
            "buttonText": "कार्डियोवाइटल्स से परामर्श करें" if lang == "hi" else "Message CardioVitals",
            "promptPreset": "मैं अपना रक्तचाप (BP) रिकॉर्ड करना चाहता हूँ।" if lang == "hi" else "I want to log my blood pressure readings."
        }
    elif any(w in q for w in ["skin", "rash", "itch", "spots", "acne", "hive", "mole", "sunburn", "khujli"]):
        referral_card = {
            "targetChannelId": "derm",
            "specialistName": "DermVision — Skin & Rash Triage",
            "specialtyBadge": "[Derm]",
            "avatarColor": "#ec4899",
            "description": "त्वचा पर चकत्ते, पित्ती या मुहांसों के लक्षणों की जांच के लिए संपर्क करें।" if lang == "hi" else "Morphological evaluation of rashes, urticaria, lesions, or acne.",
            "buttonText": "डर्मविजन से परामर्श करें" if lang == "hi" else "Message DermVision",
            "promptPreset": "मेरी त्वचा पर लाल चकत्ते और खुजली हो रही है।" if lang == "hi" else "I have a skin rash and itchiness."
        }
    elif triage_res.get("status") == "ASSESSMENT_COMPLETE":
        referral_card = {
            "targetChannelId": "nutri",
            "specialistName": "NutriCare — Diet & Recovery",
            "specialtyBadge": "[Diet]",
            "avatarColor": "#10b981",
            "description": "Personalized recovery diet plans, clinical hydration deficit calculations, and gut care.",
            "buttonText": "Message NutriCare",
            "promptPreset": "What recovery meal plan and fluids do you suggest for my symptoms?"
        }

    return {
        "status": triage_res.get("status", "SUCCESS"),
        "channel_id": "triage",
        "is_emergency": triage_res.get("is_emergency", False),
        "message": triage_res.get("message", ""),
        "profile": profile,
        "decision": decision,
        "referral_card": referral_card,
        "recommended_hospitals": routed_hospitals,
        "quick_replies": ["Fever & body ache", "When to see a doctor", "Consult PathoLab AI"]
    }

# ── STANDALONE ENDPOINT: CARDIOVITALS ───────────────────────────────────────
@app.post("/api/cardio/vitals")
async def process_cardio_vitals(req: CardioRequest):
    session_id = req.session_id or "default_patient"
    ctx = context_bus.get_context(session_id)

    # 1. Hemodynamic Math Engine (Age-Calibrated: AAP 2017 Pediatric / AHA 2017 Adult / Framingham Geriatric)
    effective_age = req.age if req.age is not None else ctx.demographics.get("age", 30)
    hemo = calculate_hemodynamics(sbp=req.sbp, dbp=req.dbp, pulse=req.pulse, age=effective_age)
    ctx.update_vitals(hemo)

    # 2. Cardiac Specialty Hospital Routing (Sri Jayadeva / Narayana / Fortis)
    cardio_hospitals = hospital_recommender.get_recommendations(
        user_lat=req.latitude, user_lon=req.longitude, persona="cardio", top_k=3
    )
    ctx.recommended_hospitals = cardio_hospitals

    # 3. Format Vitals Table
    vitals_summary = [
        {"label": "Systolic BP", "value": f"{hemo['sbp']} mmHg", "status": "normal" if hemo['sbp'] < 130 else "warning"},
        {"label": "Diastolic BP", "value": f"{hemo['dbp']} mmHg", "status": "normal" if hemo['dbp'] < 85 else "warning"},
        {"label": "Mean Arterial (MAP)", "value": f"{hemo['map']} mmHg", "status": "normal" if 70 <= hemo['map'] <= 100 else "warning"},
        {"label": "Pulse Pressure (PP)", "value": f"{hemo['pulse_pressure']} mmHg", "status": "normal" if 30 <= hemo['pulse_pressure'] <= 60 else "warning"},
        {"label": "AHA/ACC 2017 Stage", "value": hemo['aha_stage'], "status": hemo['status']}
    ]

    reply_text = llm_client.generate_specialist_response(
        persona="cardio",
        user_message=req.message or f"Blood pressure reading {hemo['sbp']}/{hemo['dbp']} mmHg",
        clinical_context=hemo,
        language=req.language or "en"
    )

    return {
        "status": "SUCCESS",
        "channel_id": "cardio",
        "is_emergency": hemo["is_crisis"],
        "message": reply_text,
        "hemodynamics": hemo,
        "vitals_summary": vitals_summary,
        "recommended_hospitals": cardio_hospitals,
        "citation": hemo["formula_citation"],
        "quick_replies": ["AHA BP Categories", "Pulse pressure meaning", "DASH Diet Tips"]
    }

# ── STANDALONE ENDPOINT: PATHOLAB AI ────────────────────────────────────────
@app.post("/api/labs/analyze")
async def analyze_lab_report(
    file: Optional[UploadFile] = File(None),
    report_text: Optional[str] = Form(None),
    session_id: str = Form("default_patient"),
    latitude: float = Form(12.9716),
    longitude: float = Form(77.5946),
    language: Optional[str] = Form("en")
):
    ctx = context_bus.get_context(session_id)
    demographics = ctx.demographics

    input_data = ""
    file_type = "text"

    if file:
        content = await file.read()
        filename = file.filename.lower()
        if filename.endswith(".pdf"):
            file_type = "pdf"
            input_data = content
        elif any(filename.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".webp"]):
            file_type = "image"
            input_data = content
    elif report_text:
        input_data = report_text

    analysis = MultiModalLabParser.analyze_report(
        input_data=input_data,
        file_type=file_type,
        age=demographics.get("age", 30),
        gender=demographics.get("gender", "male")
    )

    ctx.update_labs(analysis["vitals_items"])

    # Pathology Laboratory Hub Routing in Bangalore (Neuberg Anand, Anand Diagnostic)
    lab_hospitals = hospital_recommender.get_recommendations(
        user_lat=latitude, user_lon=longitude, persona="labs", top_k=3
    )
    ctx.recommended_hospitals = lab_hospitals

    reply_text = llm_client.generate_specialist_response(
        persona="labs",
        user_message=report_text or "Laboratory blood report biomarker review",
        clinical_context=analysis,
        language=language or "en"
    )

    return {
        "status": "SUCCESS",
        "channel_id": "labs",
        "is_emergency": analysis["has_critical_alert"],
        "message": reply_text,
        "extracted_markers": analysis["extracted_markers"],
        "vitals_summary": analysis["vitals_items"],
        "recommended_hospitals": lab_hospitals,
        "referral_card": {
            "targetChannelId": "triage",
            "specialistName": "Dr. Aegis — General Triage",
            "specialtyBadge": "[Triage]",
            "avatarColor": "#00a884",
            "description": "Correlate laboratory findings with clinical symptom timeline.",
            "buttonText": "Consult Dr. Aegis",
            "promptPreset": "Here are my lab findings. What are the clinical next steps?"
        },
        "quick_replies": ["Retest in 48 hours?", "Diet to raise platelets", "Consult General Triage"]
    }

# ── STANDALONE ENDPOINT: DERMVISION ─────────────────────────────────────────
@app.post("/api/derm/evaluate")
async def evaluate_derm_symptoms(req: DermRequest):
    session_id = req.session_id or "default_patient"
    ctx = context_bus.get_context(session_id)

    q = req.message.lower()
    has_emergency_derm = any(w in q for w in ["lip swelling", "tongue swelling", "throat closing", "difficulty breathing", "mouth sores", "peeling skin all over"])

    # Cutaneous Hospital Routing (Victoria Hospital BMCRI Burns & Dermatology Centre)
    derm_hospitals = hospital_recommender.get_recommendations(
        user_lat=12.9716, user_lon=77.5946, persona="derm", top_k=3
    )

    if has_emergency_derm:
        return {
            "status": "EMERGENCY_OVERRIDE",
            "channel_id": "derm",
            "is_emergency": True,
            "message": "DERMATOLOGICAL EMERGENCY: Severe signs of anaphylaxis, angioedema, or acute drug-induced epidermal necrolysis (SJS/TEN) detected. Proceed to the nearest hospital casualty immediately.",
            "recommended_hospitals": derm_hospitals,
            "quick_replies": ["Call 112 Emergency", "Nearest Casualty Route"]
        }

    reply_text = llm_client.generate_specialist_response(
        persona="derm",
        user_message=req.message,
        clinical_context={
            "lesion_site": req.lesion_site,
            "blanching": req.blanching
        },
        language=req.language or "en"
    )

    return {
        "status": "SUCCESS",
        "channel_id": "derm",
        "is_emergency": False,
        "message": reply_text,
        "recommended_hospitals": derm_hospitals,
        "quick_replies": ["Blanching test tips", "Soothing compress guide", "When to see a doctor"]
    }

# ── STANDALONE ENDPOINT: NUTRICARE ──────────────────────────────────────────
@app.post("/api/nutri/plan")
async def generate_nutri_plan(req: NutriRequest):
    session_id = req.session_id or "default_patient"
    ctx = context_bus.get_context(session_id)

    # 1. Clinical Hydration & Energy Math (Holliday-Segar + Fever Loss + BMR)
    plan = calculate_hydration_and_energy(
        weight_kg=req.weight_kg or 65.0,
        temp_celsius=req.temperature_c or 37.0,
        age_years=req.age_years or 30,
        gender=req.gender or "male"
    )

    # Clinical Dietetics Hospital Routing in Bangalore (Aster CMI / Manipal Dietetics)
    nutri_hospitals = hospital_recommender.get_recommendations(
        user_lat=12.9716, user_lon=77.5946, persona="nutri", top_k=3
    )

    reply_text = llm_client.generate_specialist_response(
        persona="nutri",
        user_message=req.message or "General clinical hydration and recovery diet plan",
        clinical_context=plan,
        language=req.language or "en"
    )

    return {
        "status": "SUCCESS",
        "channel_id": "nutri",
        "is_emergency": False,
        "message": reply_text,
        "hydration_energy_metrics": plan,
        "recommended_hospitals": nutri_hospitals,
        "citations": plan["formula_citations"],
        "quick_replies": ["Electrolyte recipe", "3-day recovery menu", "Iron-rich food list"]
    }

# ── UNIVERSAL CHAT ROUTER FOR WHATSAPP UI (5 PERSONAS ONLY) ────────────────
@app.post("/api/chat")
async def process_chat(req: ChatRequest):
    channel_id = req.channel_id or "triage"
    user_msg = req.message.strip()
    session_id = req.session_id or "default_patient"
    ctx = context_bus.get_context(session_id)

    if req.demographics:
        ctx.update_demographics(req.demographics)

    # 1. CHANNEL: TRIAGE (Dr. Aegis)
    if channel_id == "triage":
        triage_req = TriageRequest(
            message=user_msg,
            session_id=session_id,
            latitude=req.latitude,
            longitude=req.longitude,
            language=req.language
        )
        return await process_triage(triage_req)

    # 2. CHANNEL: LABS (PathoLab AI)
    elif channel_id == "labs":
        return await analyze_lab_report(
            file=None,
            report_text=user_msg,
            session_id=session_id,
            latitude=req.latitude or 12.9716,
            longitude=req.longitude or 77.5946,
            language=req.language or "en"
        )

    # 3. CHANNEL: CARDIO (CardioVitals)
    elif channel_id == "cardio":
        bp_match = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", user_msg)
        sbp = int(bp_match.group(1)) if bp_match else 120
        dbp = int(bp_match.group(2)) if bp_match else 80
        
        cardio_req = CardioRequest(
            sbp=sbp,
            dbp=dbp,
            session_id=session_id,
            latitude=req.latitude,
            longitude=req.longitude,
            message=user_msg,
            language=req.language or "en"
        )
        return await process_cardio_vitals(cardio_req)

    # 4. CHANNEL: DERM (DermVision)
    elif channel_id == "derm":
        derm_req = DermRequest(
            message=user_msg,
            session_id=session_id,
            language=req.language or "en"
        )
        return await evaluate_derm_symptoms(derm_req)

    # 5. CHANNEL: NUTRI (NutriCare)
    elif channel_id == "nutri":
        nutri_req = NutriRequest(
            message=user_msg,
            weight_kg=ctx.demographics.get("weight_kg", 65.0),
            temperature_c=37.8 if ("fever" in user_msg.lower() or "bukhar" in user_msg.lower()) else 37.0,
            age_years=ctx.demographics.get("age", 30),
            gender=ctx.demographics.get("gender", "male"),
            session_id=session_id,
            language=req.language or "en"
        )
        return await generate_nutri_plan(nutri_req)

    # Disallowed Persona (e.g. Pharma)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Persona '{channel_id}' is not supported. MediAssist strictly supports: triage, labs, cardio, derm, nutri."
        )

# ── SERVER-SENT EVENTS (SSE) STREAMING CHAT ROUTER ─────────────────────────
@app.post("/api/chat/stream")
async def process_chat_stream(req: ChatRequest):
    """
    Streams conversational text word-by-word via Server-Sent Events (SSE).
    Once dialogue streaming completes, emits structured diagnostic metadata (cards, vitals, hospitals).
    """
    result = await process_chat(req)

    async def event_generator():
        message = result.get("message", "")
        # Stream text words with natural typing cadence (~15ms)
        tokens = re.findall(r'\S+|\s+', message)
        for token in tokens:
            payload = json.dumps({"type": "token", "content": token})
            yield f"data: {payload}\n\n"
            await asyncio.sleep(0.015)

        # Emit deferred clinical metadata (cards, vitals, Bangalore hospital recommendations)
        metadata = {
            "type": "meta",
            "status": result.get("status", "SUCCESS"),
            "channel_id": result.get("channel_id", req.channel_id),
            "is_emergency": result.get("is_emergency", False),
            "referral_card": result.get("referral_card"),
            "vitals_summary": result.get("vitals_summary"),
            "recommended_hospitals": result.get("recommended_hospitals"),
            "citation": result.get("citation"),
            "quick_replies": result.get("quick_replies"),
            "profile": result.get("profile"),
            "decision": result.get("decision")
        }
        yield f"data: {json.dumps(metadata)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

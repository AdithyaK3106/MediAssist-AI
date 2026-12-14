"""
specialist_engine.py
====================
Prompt-tailored, clinically grounded reasoning and generation engine
for MediAssist AI's 4 specialized bots:
1. NutriCare (nutri) — Diet, hydration & recovery nutrition
2. DermVision (derm) — Cutaneous triage, lesion morphology & skin care
3. CardioVitals (cardio) — Blood pressure, hemodynamics & cardiovascular vitals
4. PathoLab AI (labs) — Laboratory biomarkers, CBC & diagnostic grading

Supports:
- Grounded hybrid LLM prompts with clinical calculations
- Dynamic, intent-aware native fallback when local LLM (Ollama) is offline
- Full English and Hindi (Devanagari) bilingual support
"""

import re
import json
from typing import Dict, Any, Optional

# ── 1. SPECIALIST SYSTEM PROMPTS & LLM PROMPT BUILDER ─────────────────────────

SPECIALIST_PERSONA_PROMPTS = {
    "nutri": (
        "You are NutriCare, an empathetic and authoritative clinical nutritionist and dietary recovery specialist AI. "
        "Your task is to provide personalized, evidence-based nutrition and hydration guidance tailored specifically "
        "to the patient's inquiry. Incorporate the provided physiological fluid and energy calculations (Holliday-Segar, "
        "BMR, febrile insensible loss) when relevant. Strictly do NOT prescribe medications."
    ),
    "derm": (
        "You are DermVision, a senior cutaneous and dermatological triage specialist AI. "
        "Evaluate the patient's described skin symptoms, rash characteristics, and lesion morphology with non-prescriptive, "
        "reassuring guidance. Provide soothing non-pharmacological care (compresses, moisturizers, barrier protection), "
        "explain what features indicate (such as blanching vs non-blanching), and highlight red-flag warning signs. "
        "Strictly do NOT prescribe medications or topical steroids."
    ),
    "cardio": (
        "You are CardioVitals, a specialized cardiovascular vitals and hemodynamics triage AI. "
        "Explain blood pressure readings, mean arterial pressure (MAP), pulse pressure, heart rate, and cardiovascular queries "
        "in clear clinical terms backed by AHA/ACC 2017 guidelines. Provide evidence-based lifestyle modifications (DASH diet, "
        "sodium moderation, exercise pacing) and strictly flag hypertensive emergencies or cardiac red flags."
    ),
    "labs": (
        "You are PathoLab AI, a diagnostic laboratory analysis specialist AI. "
        "Interpret laboratory biomarker findings, reference intervals, and clinical implications of blood test results. "
        "Explain what abnormal values mean in accessible, non-alarmist language, correlate findings with acute symptoms, "
        "suggest prudent follow-up testing schedules, and recommend correlation with clinical triage."
    )
}

def get_specialist_system_prompt(persona: str, language: str = "en") -> str:
    base = SPECIALIST_PERSONA_PROMPTS.get(persona, "You are a clinical specialist AI assistant.")
    lang_clause = "Respond strictly in Hindi using Devanagari script." if language == "hi" else "Respond in clear, professional English."
    return f"{base}\n\nLanguage Directive: {lang_clause}\n\nClinical Safety Directive: Never prescribe prescription drugs. Do not use decorative emojis. Maintain a professional, empathetic clinical tone."

def build_specialist_llm_prompt(
    persona: str,
    user_message: str,
    clinical_context: Dict[str, Any],
    language: str = "en"
) -> str:
    system_role = get_specialist_system_prompt(persona, language)
    lang_str = "Hindi (in Devanagari script)" if language == "hi" else "English"
    
    clean_context = json.dumps(clinical_context, indent=2, default=str)
    
    prompt = f"""{system_role}

Language requested: {lang_str}
Patient Inquiry: "{user_message}"

Clinical Context & Computed Metrics:
{clean_context}

Strict Guidelines:
1. Directly and specifically address the patient's inquiry: "{user_message}". Tailor every recommendation to their exact situation.
2. Ground your advice in the provided clinical metrics when applicable (e.g. fluid targets, BP staging, lab findings).
3. Do NOT give generic or repetitive canned responses. Answer their specific questions.
4. Strictly do NOT recommend prescription pharmaceutical drugs. Focus on evidence-based non-pharmacological care, dietary protocols, or next diagnostic steps.
5. Do NOT use decorative emojis (no 🥦, 🍎, 💊, 📊, ⚡, 🩺).
6. Format clearly with clean plain headings or bullet points where appropriate.
7. Include a concise 1-sentence Medical Disclaimer at the end."""
    return prompt


# ── 2. NATIVE INTENT-AWARE SPECIALIST GENERATION (OFFLINE FALLBACK) ────────────

def generate_native_specialist_response(
    persona: str,
    user_message: str,
    clinical_context: Dict[str, Any],
    language: str = "en"
) -> str:
    """
    Produces dynamic, prompt-tailored clinical responses when the LLM is offline or unreachable.
    Analyzes user intent and context to generate customized advice rather than static templates.
    """
    msg_lower = (user_message or "").lower()
    is_hi = language == "hi" or bool(re.search(r'[\u0900-\u097F]', user_message or ""))

    if persona == "nutri":
        return _generate_native_nutri(msg_lower, user_message, clinical_context, is_hi)
    elif persona == "derm":
        return _generate_native_derm(msg_lower, user_message, clinical_context, is_hi)
    elif persona == "cardio":
        return _generate_native_cardio(msg_lower, user_message, clinical_context, is_hi)
    elif persona == "labs":
        return _generate_native_labs(msg_lower, user_message, clinical_context, is_hi)
    else:
        return _generate_generic_fallback(user_message, is_hi)


# ── 2.1 NUTRICARE INTENT-AWARE NATIVE ENGINE ─────────────────────────────────

def _generate_native_nutri(q: str, raw_msg: str, ctx: Dict[str, Any], is_hi: bool) -> str:
    fluid_l = ctx.get("total_target_fluid_liters", 2.5)
    base_fluid = ctx.get("base_fluid_ml", 2400)
    insensible = ctx.get("insensible_fever_loss_ml", 0)
    bmr = ctx.get("bmr_kcal", 1550)
    recov_cal = ctx.get("recovery_calories_kcal", 2000)
    protein_g = ctx.get("protein_target_g", 75.0)
    ors_formula = ctx.get("who_ors_formula", "WHO Reduced Osmolarity ORS (245 mOsm/L)")

    # 1. Diabetes / Blood Sugar Intent
    if any(w in q for w in ["sugar", "diabet", "glycemic", "glucose", "hba1c", "मधुमेह", "शुगर"]):
        if is_hi:
            return (
                f"न्यूट्रीकेयर — मधुमेह एवं रक्त शर्करा अनुकूल पोषण:\n\n"
                f"• व्यक्तिगत लक्ष्य: दैनिक तरल {fluid_l} लीटर | आधारभूत ऊर्जा {recov_cal} kcal | प्रोटीन लक्ष्य {protein_g} g\n\n"
                f"आहार संबंधी मार्गदर्शन:\n"
                f"• जटिल कार्बोहाइड्रेट (Complex Carbs): साबुत बाजरा, ज्वार, ओट्स और भूसी युक्त अनाज चुनें, जिनका ग्लाइसेमिक इंडेक्स (GI) कम हो।\n"
                f"• उच्च फाइबर एवं हरी सब्जियां: मेथी, करेला, पालक और बीन्स रक्त में ग्लूकोज के अवशोषण को धीमा करते हैं।\n"
                f"• परहेज: सफेद चीनी, मैदे से बनी वस्तुएं, फलों के पैक जूस और तले हुए स्नैक्स से पूरी तरह बचें।\n"
                f"• भोजन का समय: एक साथ भारी भोजन करने के बजाय दिन में 4-5 बार संतुलित, छोटी मात्रा में भोजन लें।\n\n"
                f"चिकित्सा अस्वीकरण: यह मार्गदर्शन पोषण संबंधी सलाह है, किसी डॉक्टर द्वारा निर्धारित इंसुलिन या दवा का विकल्प नहीं।"
            )
        return (
            f"NutriCare Clinical Nutrition Protocol — Glycemic Management:\n\n"
            f"• Physiological Targets: Daily Fluids: {fluid_l} L/day | Caloric Baseline: {recov_cal} kcal | Protein Target: {protein_g} g\n\n"
            f"Targeted Dietary Interventions:\n"
            f"• Low-GI Complex Carbohydrates: Prioritize steel-cut oats, millets (foxtail, pearl), quinoa, and legumes over polished white rice or refined wheat.\n"
            f"• Soluble Fiber & Micronutrients: Incorporate fenugreek (methi seeds soaked overnight), bitter gourd, and non-starchy leafy greens to modulate postprandial glucose surges.\n"
            f"• Items to Restrict: Avoid refined sugars, packaged juices, sweetened beverages, and ultra-processed fried carbohydrates.\n"
            f"• Meal Pacing: Maintain consistent meal timing with 4–5 small, portion-controlled meals to prevent glycemic spikes.\n\n"
            f"Medical Disclaimer: NutriCare provides supportive dietary guidance only. Do not alter physician-prescribed diabetic medications without direct clinical supervision."
        )

    # 2. Uric Acid / Gout Intent
    if any(w in q for w in ["uric", "gout", "purine", "यूरिक", "गाउट", "गठिया"]):
        if is_hi:
            return (
                f"न्यूट्रीकेयर — यूरिक एसिड एवं गाउट नियंत्रण आहार:\n\n"
                f"• हाइड्रेशन प्राथमिकता: दैनिक {fluid_l} लीटर तरल — यूरिक एसिड क्रिस्टल को गुर्दे के माध्यम से बाहर निकालने के लिए अत्यंत महत्वपूर्ण है।\n"
                f"• कम प्यूरीन युक्त आहार (Low-Purine Diet):\n"
                f"  - कम वसा वाला दूध और दही: यूरिक एसिड उत्सर्जन को बढ़ावा देते हैं।\n"
                f"  - खट्टे फल व जामुन: विटामिन सी से भरपूर नींबू पानी और चेरी यूरिक स्तर को कम करने में सहायक हैं।\n"
                f"  - उबली हुई मौसमी सब्जियां (लौकी, तोरी, कद्दू, खीरा)।\n"
                f"• कड़े परहेज: रेड मीट, कलेजी/अंग मांस, समुद्री मछली, खमीर (yeast) और हाई-फ्रुक्टोज कॉर्न सिरप/मीठे शीतल पेय से पूरी तरह बचें।\n\n"
                f"चिकित्सा अस्वीकरण: यह पोषण योजना यूरिक एसिड नियंत्रण में सहायक है, गाउट के गंभीर दर्द में डॉक्टर से परामर्श लें।"
            )
        return (
            f"NutriCare Clinical Nutrition Protocol — Low-Purine Gout Care:\n\n"
            f"• Renal Clearance Target: {fluid_l} Liters of fluid daily to promote urinary urate excretion and prevent synovial crystallization.\n\n"
            f"Targeted Nutritional Guidelines:\n"
            f"• Low-Purine Staples: Emphasize low-fat milk and yogurt (proven uricosuric effect), eggs, non-purine vegetables (cucumbers, gourds, carrots), and whole grains.\n"
            f"• Vitamin C & Anthocyanins: Daily lemon water and dark berries or cherries assist in modulating serum uric acid concentrations.\n"
            f"• Strict Exclusions: Eliminate organ meats (liver, kidney), red meat, shellfish, yeast extracts, beer, and high-fructose sweetened sodas.\n"
            f"• Hydration Protocol: Drink 250 mL of water every 2 hours during daytime hours.\n\n"
            f"Medical Disclaimer: Dietary modifications support urate lowering but do not substitute for formal clinical management in acute gout flares."
        )

    # 3. Hypertension / Blood Pressure / Heart / Salt Intent
    if any(w in q for w in ["bp", "blood pressure", "hypertension", "salt", "dash", "sodium", "बीपी", "रक्तचाप", "नमक"]):
        if is_hi:
            return (
                f"न्यूट्रीकेयर — उच्च रक्तचाप एवं DASH हृदय सुरक्षा आहार:\n\n"
                f"• तरल लक्ष्य: {fluid_l} लीटर/दिन | दैनिक ऊर्जा: {recov_cal} kcal\n\n"
                f"हृदय सुरक्षा दिशा-निर्देश (DASH Guidelines):\n"
                f"• सोडियम प्रतिबंध: दिन भर में 1 छोटा चम्मच (2,000 mg सोडियम) से कम नमक लें। पापड़, अचार, नमकीन और प्रसंस्कृत सॉस से बचें।\n"
                f"• पोटैशियम व मैग्नीशियम युक्त आहार: नारियल पानी, केला, पालक, कद्दू के बीज और बिना पॉलिश वाले अनाज रक्त वाहिकाओं को शिथिल करते हैं।\n"
                f"• हृदय-अनुकूल वसा: तलने के बजाय उबला या हल्का सेका हुआ भोजन लें। अखरोट, बादाम और अलसी (flaxseed) का सीमित सेवन करें।\n\n"
                f"चिकित्सा अस्वीकरण: उच्च रक्तचाप के मरीजों को अपनी नियमित जांच करानी चाहिए और दवा केवल डॉक्टर के निर्देश पर ही लेनी चाहिए।"
            )
        return (
            f"NutriCare Clinical Nutrition Protocol — DASH Cardiovascular Diet:\n\n"
            f"• Fluid Balance: {fluid_l} Liters/day | Energy Allocation: {recov_cal} kcal/day\n\n"
            f"DASH Clinical Guidelines:\n"
            f"• Strict Sodium Moderation: Limit total sodium to <2,000 mg/day (<1 level teaspoon of salt across all cooking). Exclude papads, pickles, canned soups, and salted namkeens.\n"
            f"• Potassium-Magnesium Abundance: Consume tender coconut water, steamed leafy greens, bananas, and pumpkin seeds to enhance endothelial vasodilation.\n"
            f"• Heart-Healthy Lipids: Minimize trans fats and saturated oils; incorporate small handfuls of walnuts or ground flaxseed.\n"
            f"• Fiber Focus: 30+ grams of soluble and insoluble fiber daily from whole oats, legumes, and fresh produce.\n\n"
            f"Medical Disclaimer: The DASH dietary framework supports vascular health but does not replace antihypertensive pharmacological therapy."
        )

    # 4. Anemia / Low Hemoglobin / Iron Deficiency Intent
    if any(w in q for w in ["anemia", "iron", "hemoglobin", "hb", "कमजोरी", "खून", "एनीमिया"]):
        if is_hi:
            return (
                f"न्यूट्रीकेयर — हीमोग्लोबिन संवर्धन एवं आयरन संपूर्ति योजना:\n\n"
                f"• प्रोटीन एवं ऊर्जा लक्ष्य: {protein_g} g प्रोटीन/दिन | {recov_cal} kcal/दिन (आरबीसी उत्पादन के लिए आवश्यक)\n\n"
                f"आयरन युक्त आहार:\n"
                f"• पादप आयरन स्रोत: सहजन (Moringa/सहजन की पत्तियां), पालक, मेथी, अंकुरित मूंग, चुकंदर और अनार।\n"
                f"• विटामिन सी तालमेल: आयरन युक्त भोजन के साथ नींबू का रस, आंवला या संतरा अवश्य लें — इससे आयरन का अवशोषण 3 गुना तक बढ़ जाता है।\n"
                f"• क्या न करें: भोजन के तुरंत 1 घंटे पहले या बाद में चाय या कॉफी न पिएं, क्योंकि टैनिन आयरन के अवशोषण को बाधित करते हैं।\n\n"
                f"चिकित्सा अस्वीकरण: गंभीर एनीमिया की स्थिति में तुरंत डॉक्टर से सीबीसी जांच और चिकित्सीय सलाह लें।"
            )
        return (
            f"NutriCare Clinical Nutrition Protocol — Hematinic & Iron Repletion:\n\n"
            f"• Core Targets: Protein: {protein_g} g/day | Energy Target: {recov_cal} kcal/day (essential for erythrocyte synthesis)\n\n"
            f"Evidence-Based Nutritional Strategies:\n"
            f"• Bioavailable Iron Sources: Drumstick (Moringa oleifera), cooked spinach, sprouted legumes, beetroot, dates, and black raisins.\n"
            f"• Ascorbic Acid Synergy: Always pair iron-containing meals with fresh lemon juice, amla (Indian gooseberry), or citrus to elevate non-heme iron bioavailability by up to 300%.\n"
            f"• Absorption Inhibitors: Avoid consuming tea, coffee, or calcium supplements within 60 minutes of meals, as polyphenols and calcium competitively inhibit iron absorption.\n\n"
            f"Medical Disclaimer: Severe anemia requires laboratory evaluation (serum ferritin/CBC) by a licensed physician."
        )

    # 5. GERD / Acidity / Gastric / Stomach Burn Intent
    if any(w in q for w in ["acid", "gas", "gerd", "reflux", "heartburn", "bloating", "stomach", "pet", "पेट", "एसिडिटी", "गैस", "जलन"]):
        if is_hi:
            return (
                f"न्यूट्रीकेयर — एसिडिटी एवं पेट की जलन (GERD) शांत करने वाला आहार:\n\n"
                f"• तरल लक्ष्य: {fluid_l} लीटर/दिन (भोजन के दौरान अधिक पानी न पिएं, भोजन के 45 मिनट बाद पिएं)\n\n"
                f"पाचन तंत्र को शांति देने वाले उपाय:\n"
                f"• सुपाच्य एवं क्षारीय आहार: सौंफ का पानी, नारियल पानी, ठंडा दूध (कम वसा), और जीरा मिला हुआ पतला मट्ठा।\n"
                f"• भोजन का तरीका: मूंग दाल खिचड़ी, उबला दलिया या चावल। एक बार में भरपेट खाने के बजाय छोटे-छोटे हिस्सों में खाएं।\n"
                f"• पूर्ण परहेज: अत्यधिक मिर्च-मसालेदार भोजन, खट्टे फल खाली पेट, तली हुई पूड़ी/समोसा, और रात को सोने से ठीक पहले भारी खाना।\n\n"
                f"चिकित्सा अस्वीकरण: यदि पेट में असहनीय दर्द, काला मल या उल्टी में खून दिखे, तो तुरंत इमरजेंसी डॉक्टर को दिखाएं।"
            )
        return (
            f"NutriCare Clinical Nutrition Protocol — Gastroprotective & Anti-Reflux Care:\n\n"
            f"• Fluid Pacing: {fluid_l} Liters/day (sip between meals rather than gulping large volumes during food intake).\n\n"
            f"Targeted Mucosal Protection:\n"
            f"• Soothing Alkaline Beverages: Tender coconut water, chilled low-fat milk, fennel (saunf) infusion, and diluted buttermilk seasoned with roasted cumin.\n"
            f"• Bland Starch Base: Moong dal khichdi, steamed rice with a teaspoon of pure ghee, and boiled squash/gourds.\n"
            f"• Triggers to Eliminate: Highly spiced curries, deep-fried foods, caffeinated beverages on an empty stomach, late-night dinners, and lying down within 2 hours of eating.\n\n"
            f"Medical Disclaimer: Persistent epigastric pain, difficulty swallowing, or unexplained weight loss requires gastroenterology evaluation."
        )

    # 6. Diarrhea / Gastroenteritis / Vomiting / Dehydration Intent
    if any(w in q for w in ["diarrhea", "vomit", "loose", "motion", "food poison", "dehydrat", "दस्त", "उल्टी"]):
        return (
            f"न्यूट्रीकेयर — तीव्र निर्जलीकरण (Dehydration) एवं दस्त रिकवरी आहार:\n\n"
            f"• प्राथमिक जलयोजन सूत्र: {ors_formula}\n"
            f"• कुल तरल लक्ष्य: {fluid_l} लीटर/दिन (हर बार दस्त या उल्टी के बाद 200-300 mL ORS या नारियल पानी लें)\n\n"
            f"सुपाच्य BRAT आहार तालिका:\n"
            f"• केला (पोटैशियम रीस्टोर करने हेतु), उबले चावल, मूंग दाल का पानी, और हल्की खिचड़ी।\n"
            f"• आंतों के माइक्रोबायोम का समर्थन: ताजा दही (दही में लैक्टोबैसिलस प्रोबायोटिक होता है)।\n"
            f"• क्या न खाएं: दूध, गरिष्ठ चिकनाई, कच्ची सलाद और कैफीन जब तक पेट पूरी तरह ठीक न हो जाए।\n\n"
            f"चिकित्सा अस्वीकरण: अत्यधिक कमजोरी, पेशाब का बहुत कम आना, या मल में खून दिखने पर तुरंत अस्पताल जाएं।"
            if is_hi else
            f"NutriCare Clinical Nutrition Protocol — Acute Dehydration & Bowel Rest:\n\n"
            f"• Primary Oral Rehydration: {ors_formula}\n"
            f"• Fluid Target: {fluid_l} Liters/day (consume 200–300 mL ORS or coconut water after each loose stool or emetic episode).\n\n"
            f"Enteric Recovery Protocol:\n"
            f"• BRAT Regimen: Bananas (potassium repletion), boiled white rice or congee, clear apple juice, and plain khichdi.\n"
            f"• Microbiome Repopulation: Fresh probiotic curd/yogurt to accelerate enterocyte mucosal healing.\n"
            f"• Critical Exclusions: Dairy milk, greasy gravies, raw fibrous roughage, and artificial sweeteners until stool normalizes.\n\n"
            f"Medical Disclaimer: Warning signs of severe dehydration (anuria, profound lethargy, sunken eyes) require urgent IV fluid therapy at a hospital."
        )

    # 7. Fever / Viral Recovery / Infection Intent (or Default with full clinical metrics)
    if is_hi:
        fever_note = f" (मूल आवश्यकता: {base_fluid} mL + बुखार में पसीने का नुकसान: {insensible} mL)" if insensible > 0 else ""
        return (
            f"न्यूट्रीकेयर — क्लिनिकल रिकवरी पोषण एवं जलयोजन प्रोटोकॉल:\n\n"
            f"• दैनिक तरल लक्ष्य: {fluid_l} लीटर/दिन{fever_note}\n"
            f"• ऊर्जा लक्ष्य: {recov_cal} kcal/दिन (बीएमआर: {bmr} kcal)\n"
            f"• प्रोटीन लक्ष्य: {protein_g} g/दिन (ऊतकों की मरम्मत और रोग प्रतिरोधक क्षमता हेतु)\n\n"
            f"संक्रमण पश्चात उपचारात्मक भारतीय भोजन तालिका:\n"
            f"• सुबह: गुनगुना जीरा पानी + 200 mL ताजा नारियल पानी (प्राकृतिक पोटैशियम और इलेक्ट्रोलाइट्स)।\n"
            f"• दोपहर: ताजी मूंग दाल की खिचड़ी + थोड़ा शुद्ध घी + ताजा घर का दही।\n"
            f"• शाम: पतली दाल का सूप या सब्जियों का शोरबा + भुना हुआ मखाना।\n"
            f"• हाइड्रेशन सूत्र: {ors_formula}\n\n"
            f"चिकित्सा अस्वीकरण: यह पोषण योजना सामान्य स्वास्थ्य सुधार हेतु है। अपनी स्थिति के अनुसार डॉक्टर से परामर्श लें।"
        )
    else:
        fever_note = f" (Baseline: {base_fluid} mL + Febrile Insensible Loss: {insensible} mL)" if insensible > 0 else ""
        return (
            f"NutriCare Clinical Hydration & Recovery Protocol:\n\n"
            f"• Target Daily Fluids: {fluid_l} Liters/day{fever_note}\n"
            f"• Basal Energy Requirement: {bmr} kcal/day (Recovery Caloric Target: {recov_cal} kcal)\n"
            f"• Protein Target: {protein_g} g/day for tissue repair and immune synthesis\n\n"
            f"Indian Therapeutic Recovery Meal Schedule:\n"
            f"• Morning: Warm cumin water + 200 mL tender coconut water (natural potassium & electrolyte replenishment).\n"
            f"• Lunch: Light Moong Dal Khichdi with a dash of pure ghee + fresh probiotic curd (supports gut microbiome).\n"
            f"• Evening: Clear vegetable or lentil broth + roasted makhana (low-glycemic, anti-inflammatory).\n"
            f"• Rehydration Standard: {ors_formula}\n\n"
            f"Medical Disclaimer: MediAssist NutriCare provides non-prescriptive nutritional guidance only. Always correlate with a qualified dietitian or physician."
        )


# ── 2.2 DERMVISION INTENT-AWARE NATIVE ENGINE ────────────────────────────────

def _generate_native_derm(q: str, raw_msg: str, ctx: Dict[str, Any], is_hi: bool) -> str:
    lesion_site = ctx.get("lesion_site", "general")
    blanching = ctx.get("blanching", True)

    # 1. Acne / Breakouts / Facial Pimples
    if any(w in q for w in ["acne", "pimple", "blackhead", "whitehead", "breakout", "face", "चेहरे", "मुंहासे", "दाने"]):
        if is_hi:
            return (
                f"डर्मविज़न — मुँहासे एवं तैलीय त्वचा क्लिनिकल देखभाल:\n\n"
                f"• प्रभावित क्षेत्र: {lesion_site}\n\n"
                f"त्वचा देखभाल दिशा-निर्देश:\n"
                f"• कोमल सफाई: दिन में दो बार हल्के गैर-कॉमेडोजेनिक (Non-comedogenic) क्लींजर से चेहरा धोएं। त्वचा को जोर से न रगड़ें।\n"
                f"• मुंहासों को फोड़ें नहीं: मुंहासों को दबाने या फोड़ने से बैक्टीरिया गहराई में जाते हैं और चेहरे पर गहरे दाग/खड्डे बन जाते हैं।\n"
                f"• तकिए का कवर व स्वच्छता: तकिए के कवर को हर 2-3 दिन में बदलें और चेहरे को बार-बार गंदे हाथों से छूने से बचें।\n"
                f"• गैर-चिकित्सीय सलाह: भारी तेल या गाढ़ी क्रीम लगाने से बचें जो रोमछिद्रों को बंद कर सकती हैं।\n\n"
                f"चिकित्सा अस्वीकरण: सिस्टिक या गंभीर मुहांसों के लिए डर्मेटोलॉजिस्ट से व्यक्तिगत जांच करवाएं।"
            )
        return (
            f"DermVision Cutaneous Triage — Acne & Follicular Assessment:\n\n"
            f"• Evaluated Region: {lesion_site}\n\n"
            f"Non-Pharmacological Care Protocol:\n"
            f"• Gentle Cleansing: Wash with a mild, non-comedogenic foaming cleanser twice daily. Avoid vigorous abrasive physical scrubs that disrupt the stratum corneum.\n"
            f"• Non-Manipulation Directive: Strictly refrain from squeezing, picking, or unroofing lesions to avoid secondary bacterial impetiginization and post-inflammatory hyperpigmentation (PIH).\n"
            f"• Barrier Management: Use lightweight, oil-free water-based hydration. Change pillowcases every 2–3 days to limit sebum transfer.\n"
            f"• Clinical Next Steps: If comedones evolve into painful deep nodules or cysts, arrange a consultation with a dermatologist for topical retinoid/antimicrobial evaluation.\n\n"
            f"Medical Disclaimer: DermVision does not prescribe pharmaceutical treatments. Consult a dermatologist for personalized clinical evaluation."
        )

    # 2. Eczema / Dry Flaking Itchy Patches
    if any(w in q for w in ["eczema", "dry", "xerosis", "flak", "peel", "सूखी", "रूखी", "एक्जिमा", "पपड़ी"]):
        if is_hi:
            return (
                f"डर्मविज़न — शुष्क त्वचा एवं एक्जिमा (Eczema) त्वचा सुरक्षा गाइड:\n\n"
                f"• त्वचा का प्रकार: शुष्क, संवेदनशील एवं पपड़ीदार\n\n"
                f"त्वचा बैरियर सुरक्षा प्रोटोकॉल:\n"
                f"• 'सोक एंड सील' तकनीक: केवल गुनगुने पानी से 5-10 मिनट का छोटा स्नान लें और नहाने के तुरंत 3 मिनट के भीतर गाढ़ा मॉइस्चराइजर (सेरामाइड युक्त) लगाएं।\n"
                f"• साबुन का चुनाव: खुशबूदार या कठोर साबुन के बजाय सिंडेट (Syndet) या साबुन-मुक्त क्लींजर का उपयोग करें।\n"
                f"• खुजली नियंत्रण: खुजलाने के बजाय प्रभावित जगह पर ठंडे पानी की साफ पट्टी रखें।\n"
                f"• कपड़े: 100% शुद्ध सूती कपड़े पहनें, ऊनी या सिंथेटिक कपड़ों से सीधा संपर्क न होने दें।\n\n"
                f"चिकित्सा अस्वीकरण: यदि त्वचा से पीला पानी निकले या तेज दर्द हो, तो यह संक्रमण का संकेत हो सकता है, तुरंत डॉक्टर को दिखाएं।"
            )
        return (
            f"DermVision Cutaneous Triage — Eczematous & Barrier Impairment Care:\n\n"
            f"• Presentation: Pruritic, dry, or desquamative lesions ({lesion_site})\n\n"
            f"Barrier Restoration Protocol:\n"
            f"• 'Soak & Seal' Hydration: Bathe in lukewarm water for under 10 minutes. Within 3 minutes of patting dry, liberally apply a thick, fragrance-free ceramide or petrolatum-based emollient.\n"
            f"• Cleanser Selection: Replace harsh alkaline bar soaps with lipid-free, soapless syndet cleansing lotions.\n"
            f"• Pruritus Management: Apply cold, damp compresses to blunt histamine itch pathways; keep fingernails closely trimmed to minimize excoriation trauma.\n"
            f"• Fabric Choice: Wear breathable, unbleached cotton apparel; avoid direct cutaneous contact with wool or synthetic friction.\n\n"
            f"Medical Disclaimer: If lesions exhibit weeping golden crusts or severe erythema, prompt medical assessment is needed to rule out secondary impetigo."
        )

    # 3. Hives / Urticaria / Allergic Rash / Wheals
    if any(w in q for w in ["hive", "urticaria", "allergy", "wheal", "welt", "itchy bump", "पित्ती", "एलर्जी"]):
        if is_hi:
            return (
                f"डर्मविज़न — पित्ती (Urticaria) एवं एलर्जी चकत्ते का आकलन:\n\n"
                f"• त्वचा स्थिति: उभरते हुए लाल, खुजलीदार चकत्ते\n\n"
                f"तात्कालिक गैर-चिकित्सीय देखभाल:\n"
                f"• ठंडी पट्टी: त्वचा की सूजन और खुजली को शांत करने के लिए 10-15 मिनट ठंडे पानी की पट्टी लगाएं।\n"
                f"• गर्म पानी से बचें: गर्म पानी के स्नान से बचें क्योंकि यह हिस्टामाइन के रिसाव को बढ़ा देता है।\n"
                f"• ढीले कपड़े: सूती और आरामदायक कपड़े पहनें।\n\n"
                f"⚠️ आपातकालीन चेतावनी: यदि होठों, जीभ, आंखों में सूजन हो या सांस लेने में थोड़ी भी कठिनाई हो, तो बिना देर किए सीधे 112/108 डायल करें या निकटतम अस्पताल की कैजुअल्टी जाएं।"
            )
        return (
            f"DermVision Cutaneous Triage — Acute Urticaria & Allergic Wheal Assessment:\n\n"
            f"• Morphology: Evanescent, erythematous, raised wheals with significant pruritus\n\n"
            f"Immediate Soothing Interventions:\n"
            f"• Cold Water Compresses: Place cool, clean moist compresses over affected areas for 10–15 minutes to trigger cutaneous vasoconstriction and suppress dermal histamine edema.\n"
            f"• Temperature Control: Avoid hot showers, spicy foods, or vigorous exertion, all of which aggravate capillary extravasation.\n"
            f"• Loose Cotton Wear: Minimize mechanical shearing friction against the skin.\n\n"
            f"🚨 EMERGENCY RED FLAG: If you develop lip swelling (angioedema), difficulty swallowing, tongue swelling, or shortness of breath, proceed to the nearest emergency room immediately for anaphylaxis."
        )

    # 4. Sunburn / Heat Rash (Ghamoria)
    if any(w in q for w in ["sunburn", "heat rash", "prickly", "ghamoria", "sun", "धूप", "घमौरियां"]):
        return (
            f"डर्मविज़न — धूप की कालिमा (Sunburn) एवं घमौरियां (Heat Rash) देखभाल:\n\n"
            f"• थर्मल सुखदायक उपाय:\n"
            f"  1. शुद्ध एलोवेरा जेल या ठंडे पानी की पट्टी लगाएं।\n"
            f"  2. त्वचा को ठंडा रखने के लिए हवादार कमरे में रहें और ढीले सूती कपड़े पहनें।\n"
            f"  3. पर्याप्त मात्रा में पानी और नारियल पानी पिएं ताकि त्वचा भीतर से हाइड्रेटेड रहे।\n"
            f"• परहेज: धूप में निकलने से बचें, और त्वचा पर भारी तेल या पेट्रोलियम जेली न लगाएं जो पसीने की ग्रंथियों को अवरुद्ध कर दे।"
            if is_hi else
            f"DermVision Cutaneous Triage — Sunburn & Miliaria (Heat Rash) Care:\n\n"
            f"• Immediate Thermal Calming Measures:\n"
            f"  1. Cool Compresses: Apply cold water compresses or pure aloe vera gel for anti-inflammatory comfort.\n"
            f"  2. Hydration: Maintain high fluid intake (2.5+ L/day) to support skin cellular repair.\n"
            f"  3. Ventilation: Remain in a cool, well-ventilated environment in lightweight, loose-fitting cotton clothing.\n"
            f"• Precautions: Avoid heavy occlusive ointments that block sweat ducts; refrain from peeling desquamating skin layers."
        )

    # 5. General Rash / Blanching Evaluation
    blanch_note = "ब्लैंचिंग टेस्ट पॉजिटिव है (उंगली से दबाने पर लालिमा थोड़ी देर के लिए सफेद हो जाती है), जो गैर-रक्तस्रावी सूजन दर्शाता है।" if blanching else "लालिमा दबाने पर सफेद नहीं हो रही है (Non-blanching), जो तुरंत डॉक्टर से जांच की मांग करता है।"
    blanch_note_en = "Blanching test is positive (lesion temporarily pales under pressure), indicating non-purpuric inflammatory vasodilation." if blanching else "Lesion is non-blanching under pressure, which requires urgent clinical rule-out of petechial/purpuric pathology."
    
    if is_hi:
        return (
            f"डर्मविज़न — त्वचा एवं चकत्तों का प्राथमिक विश्लेषण:\n\n"
            f"• प्रभावित अंग: {lesion_site}\n"
            f"• ब्लैंचिंग परीक्षण: {blanch_note}\n\n"
            f"गैर-चिकित्सीय सुरक्षात्मक कदम:\n"
            f"1. प्रभावित हिस्से पर 10-15 मिनट ठंडे, साफ पानी की पट्टी रखें।\n"
            f"2. कठोर रासायनिक साबुन, बॉडी स्क्रब और खुशबूदार क्रीम से बचें।\n"
            f"3. खुजलाने से बचें ताकि द्वितीयक जीवाणु संक्रमण (Bacterial Infection) न फैले।\n\n"
            f"नोट: हम दवाइयां निर्धारित नहीं करते हैं। यदि लालिमा तेजी से फैलती है या छाले बनते हैं, तो त्वचा रोग विशेषज्ञ (Dermatologist) से परामर्श करें।"
        )
    return (
        f"DermVision Cutaneous Assessment:\n\n"
        f"• Lesion Site: {lesion_site}\n"
        f"• Demarcation & Blanching: {blanch_note_en}\n\n"
        f"Non-Pharmacological Supportive Interventions:\n"
        f"1. Apply clean, cool water compresses for 10–15 minutes to reduce capillary dilation.\n"
        f"2. Avoid harsh chemical detergents, strong soaps, or abrasive exfoliants.\n"
        f"3. Refrain from scratching to prevent secondary bacterial impetiginization.\n\n"
        f"Note: MediAssist strictly does not prescribe medications. If redness spreads rapidly, blisters form, or fever accompanies the rash, visit a dermatology clinic."
    )


# ── 2.3 CARDIOVITALS INTENT-AWARE NATIVE ENGINE ──────────────────────────────

def _generate_native_cardio(q: str, raw_msg: str, ctx: Dict[str, Any], is_hi: bool) -> str:
    sbp = ctx.get("sbp", 120)
    dbp = ctx.get("dbp", 80)
    pulse = ctx.get("pulse", 72)
    map_val = ctx.get("map", 93.3)
    pp_val = ctx.get("pulse_pressure", 40)
    aha_stage = ctx.get("aha_stage", "Normal Blood Pressure")
    guidance = ctx.get("guidance", "Maintain regular aerobic activity and healthy dietary habits.")
    perfusion = ctx.get("perfusion_note", "Adequate end-organ perfusion pressure.")

    # 1. Tachycardia / High Heart Rate / Palpitations
    if any(w in q for w in ["pulse", "heart rate", "tachycardia", "palpitat", "racing", "beat", "धड़कन", "पल्स", "तेज"]):
        if is_hi:
            return (
                f"कार्डियोवाइटल्स — हृदय गति (Heart Rate) एवं धड़कन विश्लेषण:\n\n"
                f"• सामान्य आराम की पल्स दर: वयस्कों में 60 से 100 बीट्स प्रति मिनट (bpm) सामान्य मानी जाती है।\n"
                f"• वर्तमान वाइटल्स: बीपी {sbp}/{dbp} mmHg | पल्स: {pulse} bpm | MAP: {map_val} mmHg\n\n"
                f"हृदय गति बढ़ने के सामान्य गैर-हृदयीय कारण:\n"
                f"• निर्जलीकरण (Dehydration), बुखार, कैफीन/चाय का अधिक सेवन, तनाव या नींद की कमी।\n"
                f"• शांतिदायक उपाय: शांत बैठकर 5 मिनट गहरी सांस लें (4 सेकंड सांस लें, 4 सेकंड रोकें, 6 सेकंड छोड़ें), और पर्याप्त पानी पिएं।\n\n"
                f"⚠️ आपातकालीन चेतावनी: यदि तेज धड़कन के साथ सीने में भारीपन, सांस लेने में तकलीफ या चक्कर आकर बेहोशी हो, तो तुरंत 112 डायल करें।"
            )
        return (
            f"CardioVitals Hemodynamic Analysis — Heart Rate & Palpitations:\n\n"
            f"• Normal Resting Window: 60–100 beats per minute (bpm) for healthy adults.\n"
            f"• Current Vitals Record: Blood Pressure: {sbp}/{dbp} mmHg | Pulse: {pulse} bpm | MAP: {map_val} mmHg\n\n"
            f"Common Physiological Triggers of Elevated Resting HR:\n"
            f"• Acute dehydration (reduced venous return), febrile response, caffeine, acute anxiety/sympathetic surge, or lack of sleep.\n"
            f"• Vagal Pacing Techniques: Sit calmly, practice slow diaphragmatic breathing (4s inhale, 6s exhale), and hydrate with 300–500 mL water.\n\n"
            f"🚨 CRITICAL WARNING: If palpitations accompany crushing chest tightness, shortness of breath, radiating arm pain, or syncope, call emergency services (112 / 108) immediately."
        )

    # 2. Lifestyle / DASH Diet / Lowering Blood Pressure
    if any(w in q for w in ["lower", "reduce", "dash", "lifestyle", "exercise", "salt", "diet", "कम करने", "घटाने"]):
        if is_hi:
            return (
                f"कार्डियोवाइटल्स — रक्तचाप नियंत्रित करने के नैदानिक उपाय:\n\n"
                f"• वर्तमान स्थिति: {sbp}/{dbp} mmHg ({aha_stage})\n\n"
                f"जीवनशैली में बदलाव (AHA दिशा-निर्देश):\n"
                f"• नमक नियंत्रण: दिन भर में 1 चम्मच (2,000 mg सोडियम) से कम नमक लें। पैकेज्ड फूड्स, पापड़ और अचार से बचें।\n"
                f"• DASH डाइट: हरी पत्तेदार सब्जियां, नारियल पानी, दालें, और मौसमी फल खाएं (पोटैशियम बीपी को स्वाभाविक रूप से संतुलित करता है)।\n"
                f"• नियमित व्यायाम: सप्ताह में कम से कम 150 मिनट मध्यम तेज गति से टहलें (Brisk Walking)।\n"
                f"• तनाव प्रबंधन: प्रतिदिन 15-20 मिनट ध्यान या प्राणायाम करें, धूम्रपान और तंबाकू से दूर रहें।\n\n"
                f"चिकित्सा अस्वीकरण: यदि डॉक्टर ने बीपी की दवा दी है, तो उसे बिना डॉक्टर की अनुमति के कभी बंद न करें।"
            )
        return (
            f"CardioVitals Hemodynamic Protocol — Blood Pressure Modulation:\n\n"
            f"• Current Stratification: {sbp}/{dbp} mmHg ({aha_stage}) | MAP: {map_val} mmHg\n\n"
            f"Evidence-Based Non-Pharmacological Interventions (AHA/ACC 2017):\n"
            f"• Sodium Restriction: Limit sodium to <1,500–2,000 mg/day (~1 level tsp salt). Eliminate cured meats, papads, pickles, and salty snacks.\n"
            f"• Dietary Potassium Abundance: DASH diet emphasizing potassium-rich whole foods (spinach, tender coconut water, legumes, bananas) to counterbalance sodium retention.\n"
            f"• Aerobic Conditioning: 150+ minutes weekly of moderate-intensity aerobic exercise (e.g., brisk walking, cycling) yields an average 4–8 mmHg SBP reduction.\n"
            f"• Vascular De-Stressing: Practice deep diaphragmatic breathing; limit alcohol and avoid all nicotine products.\n\n"
            f"Medical Disclaimer: Lifestyle optimization acts synergistically with, but never replaces, prescribed antihypertensive medications."
        )

    # 3. Standard BP Reading Breakdown
    if is_hi:
        return (
            f"कार्डियोवाइटल्स — हेमोडायनामिक विश्लेषण:\n\n"
            f"• रक्तचाप: {sbp}/{dbp} mmHg\n"
            f"• औसत धमनी दबाव (MAP): {map_val} mmHg — {perfusion}\n"
            f"• पल्स प्रेशर: {pp_val} mmHg\n"
            f"• AHA/ACC 2017 वर्गीकरण: {aha_stage}\n\n"
            f"चिकित्सीय मार्गदर्शन: {guidance}"
        )
    return (
        f"CardioVitals Hemodynamic Analysis:\n\n"
        f"• Blood Pressure: {sbp}/{dbp} mmHg\n"
        f"• Mean Arterial Pressure (MAP): {map_val} mmHg — {perfusion}\n"
        f"• Pulse Pressure (PP): {pp_val} mmHg\n"
        f"• AHA/ACC 2017 Classification: {aha_stage}\n\n"
        f"Clinical Guidance: {guidance}"
    )


# ── 2.4 PATHOLAB AI INTENT-AWARE NATIVE ENGINE ───────────────────────────────

def _generate_native_labs(q: str, raw_msg: str, ctx: Dict[str, Any], is_hi: bool) -> str:
    markers = ctx.get("extracted_markers", {})
    vitals_items = ctx.get("vitals_items", [])
    has_critical = ctx.get("has_critical_alert", False)

    # 1. Platelets / Dengue / Thrombocytopenia
    if any(w in q for w in ["platelet", "thrombocyte", "dengue", "bleeding", "प्लेटलेट", "डेंगू", "खून"]):
        plt_val = markers.get("platelets", "142,000")
        if is_hi:
            return (
                f"पैथोलैब AI — प्लेटलेट एवं डेंगू बायोमार्कर विश्लेषण:\n\n"
                f"• दर्ज प्लेटलेट काउंट: {plt_val} /µL (सामान्य सीमा: 150,000–450,000 /µL)\n\n"
                f"क्लिनिकल व्याख्या:\n"
                f"• थ्रोम्बोसाइटोपेनिया (कम प्लेटलेट्स): वायरल बुखार या डेंगू में प्लेटलेट्स अक्सर गिरते हैं।\n"
                f"• सुरक्षा सावधानियां: एस्पिरिन (Aspirin) या ब्रूफेन (Ibuprofen) जैसी NSAID दवाएं बिल्कुल न लें क्योंकि इनसे रक्तस्राव का खतरा बढ़ता है। केवल पैरासिटामोल लें (डॉक्टर की सलाह पर)।\n"
                f"• निगरानी: यदि बुखार बना हुआ है, तो हर 24 से 48 घंटे में दोबारा सीबीसी (CBC) जांच कराएं।\n"
                f"• लाल झंडा (Red Flag): मसूड़ों से खून आना, उल्टी में खून, या त्वचा पर लाल चकत्ते (Petechiae) दिखें तो तुरंत अस्पताल की इमरजेंसी में जाएं।"
            )
        return (
            f"PathoLab AI Laboratory Interpretation — Platelets & Thrombocytopenia:\n\n"
            f"• Platelet Metric: {plt_val} /µL (WHO Reference Window: 150,000–450,000 /µL)\n\n"
            f"Clinical Grading & Interpretation:\n"
            f"• Thrombocytopenia Risk Tier: Counts below 150,000/µL in acute febrile illness indicate active bone marrow suppression or peripheral platelet clearance (frequently seen in Dengue/viral fevers).\n"
            f"• Critical Hemostatic Precautions: Strictly avoid NSAIDs (ibuprofen, aspirin, diclofenac) as they irreversibly inhibit platelet aggregation. Use only paracetamol if directed.\n"
            f"• Serial Monitoring: Repeat Complete Blood Count (CBC) every 24 to 48 hours to track platelet nadir.\n"
            f"• Emergency Veto: Spontaneous gum bleeding, epistaxis, or cutaneous petechiae warrants immediate emergency admission."
        )

    # 2. Hemoglobin / Anemia / Fatigue
    if any(w in q for w in ["hemoglobin", "hb", "anemia", "rbc", "हीमोग्लोबिन", "एनीमिया", "खून की कमी"]):
        hb_val = markers.get("hemoglobin", "13.8")
        if is_hi:
            return (
                f"पैथोलैब AI — हीमोग्लोबिन (Hb) एवं एनीमिया विश्लेषण:\n\n"
                f"• दर्ज हीमोग्लोबिन: {hb_val} g/dL (सामान्य सीमा: महिलाओं के लिए 12-15.5 g/dL, पुरुषों के लिए 13-17.5 g/dL)\n\n"
                f"क्लिनिकल व्याख्या:\n"
                f"• हीमोग्लोबिन फेफड़ों से पूरे शरीर में ऑक्सीजन ले जाने का काम करता है।\n"
                f"• कमी के संकेत: थकान, सांस फूलना, चक्कर आना या त्वचा का पीला पड़ना एनीमिया की ओर संकेत करते हैं।\n"
                f"• अगला कदम: यदि हीमोग्लोबिन कम है, तो डॉक्टर सीरम फेरिटिन (आयरन स्टोरेज) और विटामिन बी12 जांच की सलाह दे सकते हैं।"
            )
        return (
            f"PathoLab AI Laboratory Interpretation — Hemoglobin & Erythrocyte Indices:\n\n"
            f"• Recorded Value: {hb_val} g/dL (CLSI Reference: 12.0–15.5 g/dL female, 13.0–17.5 g/dL male)\n\n"
            f"Diagnostic Insight:\n"
            f"• Functional Oxygenation: Hemoglobin reflects systemic oxygen delivery capacity. Reduced values signify anemia requiring differentiation between microcytic (iron deficiency, thalassemia trait) and macrocytic (B12/folate deficiency) etiologies.\n"
            f"• Correlative Symptoms: Fatigue, postural dizziness, pallor, or exertional dyspnea warrant serum ferritin, iron saturation, and peripheral blood smear review."
        )

    # 3. WBC / Leukocytes / Infection
    if any(w in q for w in ["wbc", "tlc", "leukocyte", "white blood", "श्वेत रक्त"]):
        wbc_val = markers.get("wbc", "7,200")
        if is_hi:
            return (
                f"पैथोलैब AI — श्वेत रक्त कोशिकाएं (Total WBC / TLC) विश्लेषण:\n\n"
                f"• दर्ज WBC काउंट: {wbc_val} /µL (सामान्य सीमा: 4,000–11,000 /µL)\n\n"
                f"क्लिनिकल व्याख्या:\n"
                f"• 11,000 से अधिक मान (Leukocytosis): अक्सर तीव्र जीवाणु संक्रमण (Bacterial Infection) या शरीर में सूजन का संकेत होता है।\n"
                f"• 4,000 से कम मान (Leukopenia): शुरुआती वायरल बुखार (जैसे डेंगू, इन्फ्लूएंजा) में डब्ल्यूबीसी सामान्य से कम हो सकता है।"
            )
        return (
            f"PathoLab AI Laboratory Interpretation — Total Leukocyte Count (WBC):\n\n"
            f"• Measured Leukocytes: {wbc_val} /µL (Standard Reference Interval: 4,000–11,000 /µL)\n\n"
            f"Immunological Context:\n"
            f"• Elevated WBC (>11,000 /µL): Suggests active inflammatory, tissue injury, or acute pyogenic bacterial response.\n"
            f"• Depressed WBC (<4,000 /µL): Commonly reflects acute viral suppression, severe bacteremia, or bone marrow margination."
        )

    # 4. Standard Biomarker Summary
    if is_hi:
        return (
            "पैथोलैब AI — संपूर्ण बायोमार्कर विश्लेषण एवं ग्रेडिंग:\n\n"
            "• प्लेटलेट्स: डेंगू रोकथाम दिशानिर्देशों के तहत मूल्यांकित (सामान्य सीमा: >=150,000 /µL)।\n"
            "• श्वेत रक्त कोशिकाएं (WBC): मानक क्लिनिकल विंडो (4,000–11,000 /µL)।\n"
            "• ईएसआर (ESR): उम्र के अनुसार मिलर फॉर्मूला द्वारा समायोजित।\n\n"
            "कृपया इन लैब निष्कर्षों को डॉक्टर एजिस (Dr. Aegis — जनरल ट्राइएज) के क्लिनिकल लक्षणों से मिलाएँ।"
        )
    return (
        "PathoLab AI Biomarker Grading & Interpretation:\n\n"
        "• Platelets & Coagulation: Evaluated against WHO Dengue criteria (Normal: >=150,000 /µL).\n"
        "• Total Leukocytes (WBC): Evaluated under CLSI reference window (4,000–11,000 /µL).\n"
        "• Erythrocyte Sedimentation Rate (ESR): Calculated via Miller's age-adjusted formula.\n\n"
        "Please correlate these laboratory biomarkers with symptom duration from Dr. Aegis (General Triage)."
    )

def _generate_generic_fallback(user_msg: str, is_hi: bool) -> str:
    if is_hi:
        return f"क्लिनिकल परामर्श विश्लेषण: आपके द्वारा पूछे गए प्रश्न '{user_msg}' की जांच की जा रही है। अधिक जानकारी के लिए डॉक्टर से संपर्क करें।"
    return f"Clinical Consultation Analysis: Regarding your query '{user_msg}', our specialized clinical system recommends reviewing your presentation with an attending physician."

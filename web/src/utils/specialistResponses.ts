import { ChannelId, Message } from '@/types/chat';

const formatTime = () => {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
};

// Emergency keywords and patterns (Client Fallback Safety Layer)
const EMERGENCY_PATTERNS = [
  /chest.*pain/i,
  /crush.*chest/i,
  /heart.*attack/i,
  /cardiac/i,
  /stroke/i,
  /slurr.*speech/i,
  /fac(ial|e).*droop/i,
  /cannot.*breath/i,
  /can't.*breath/i,
  /short.*breath/i,
  /breathless/i,
  /gasp.*air/i,
  /cough.*blood/i,
  /bleed.*gum/i,
  /blood.*vomit/i,
  /unconscious/i,
  /fainted/i,
  /collapsed/i,
  /unresponsive/i,
  /snake.*bite/i,
  /poison/i,
  /acid/i,
  /\bemergency\b/i,
  // Hinglish
  /seen[ae].*dard/i,
  /chhat[ie].*dard/i,
  /dil.*daura/i,
  /saans.*(?:nahi|nahin|ruk|takleef|phool)/i,
  /dam.*ghut/i,
  /behosh/i,
  /khoon.*ulti/i,
  /saap.*kaat/i,
  // Devanagari Hindi
  /सीने.*दर्द/,
  /छाती.*दर्द/,
  /दिल.*दौरा/,
  /हार्ट.*अटैक/,
  /सांस.*(?:नहीं|तकलीफ|फूल)/,
  /दम.*घुट/,
  /बेहोश/,
  /खून.*उल्टी/,
  /सांप.*काट/,
  /आपातकाल/
];

const NEGATION_PATTERNS = [
  /\b(no|not|without|never|denies|negative for)\s+(?:\w+\s+){0,3}(chest|heart|stroke|pain|breath|bleed|faint)/i,
  /\b(nahi|nahin|bina)\s+(?:\w+\s+){0,2}(dard|takleef|behosh)/i,
  /(नहीं|बिना)\s+(?:दर्द|तकलीफ)/
];

export const checkIsEmergency = (message: string): boolean => {
  const isNegated = NEGATION_PATTERNS.some((p) => p.test(message));
  if (isNegated) return false;
  return EMERGENCY_PATTERNS.some((p) => p.test(message));
};

export const generateSpecialistReply = async (
  channelId: ChannelId,
  userMessage: string,
  language: 'en' | 'hi' = 'en'
): Promise<Partial<Message>> => {
  const query = userMessage.toLowerCase();
  const time = formatTime();
  const isHindi = language === 'hi' || /[\u0900-\u097F]/.test(userMessage);

  // 0. Deterministic Emergency Veto (Across all channels)
  if (checkIsEmergency(userMessage)) {
    if (isHindi) {
      return {
        text: '🚨 गंभीर आपातकालीन चेतावनी: संभावित जीवन-घातक लक्षण पाए गए हैं। तुरंत आपातकालीन चिकित्सा सहायता लें।\n\nआपातकालीन संपर्क:\n• राष्ट्रीय आपातकाल: 112\n• एम्बुलेंस: 108\n• स्वास्थ्य हेल्पलाइन: 1075\n\nचिकित्सा सलाह: किसी भी घरेलू उपचार का इंतजार न करें, सीधे निकटतम अस्पताल के इमरजेंसी / कैजुअल्टी वार्ड में जाएं।',
        timestamp: time,
        clinicalAlert: true,
        is_emergency: true,
        quickReplies: ['112 पर आपातकालीन कॉल करें', 'निकटतम इमरजेंसी वार्ड', 'प्राथमिक उपचार दिशा-निर्देश']
      };
    }

    return {
      text: '🚨 CRITICAL MEDICAL EMERGENCY: Acute life-threatening symptoms detected. Downstream AI triage halted immediately.\n\nEmergency Contacts:\n• National Emergency: 112\n• Ambulance: 108\n• Health Helpline: 1075\n\nClinical Directive: Do not delay or attempt home care. Proceed immediately to the nearest casualty / emergency room.',
      timestamp: time,
      clinicalAlert: true,
      is_emergency: true,
      quickReplies: ['Call 112 Emergency', 'Nearest ER Route', 'Emergency First Aid']
    };
  }

  // 1. Triage: Dr. Aegis
  if (channelId === 'triage') {
    if (query.includes('chest') || query.includes('heart') || query.includes('bp') || query.includes('blood pressure') || query.includes('seene') || query.includes('सीने')) {
      if (isHindi) {
        return {
          text: 'सीने में किसी भी प्रकार की बेचैनी या रक्तचाप संबंधी समस्या में सतर्कता जरूरी है। यदि आपको भारीपन, जबड़े या कंधे तक जाता दर्द महसूस हो, तो तुरंत आपातकालीन चिकित्सा सहायता लें।\n\nरक्तचाप (BP) और हृदय गति की ट्रैकिंग के लिए हमारे कार्डियोवाइटल्स चैनल से परामर्श करें:',
          timestamp: time,
          referralCard: {
            targetChannelId: 'cardio',
            specialistName: 'CardioVitals — BP & Heart Tracker',
            specialtyBadge: '[Vitals]',
            avatarColor: '#ef4444',
            description: 'AHA ब्लड प्रेशर स्टेजिंग, औसत धमनी दबाव (MAP) और पल्स लॉगिंग।',
            buttonText: 'कार्डियोवाइटल्स से परामर्श करें',
            promptPreset: 'मैं अपना रक्तचाप और हृदय गति दर्ज करना चाहता हूँ।'
          },
          quickReplies: ['120/80 mmHg दर्ज करें', 'चेतावनी लक्षण', 'इमरजेंसी संकेत']
        };
      }

      return {
        text: 'A complaint involving chest sensations or blood pressure requires careful hemodynamic triage. If you feel any heaviness, radiating pain to the shoulder/jaw, or breathlessness, seek immediate emergency medical care.\n\nFor tracking and analyzing your resting vitals, our specialized CardioVitals channel can guide you through BP staging and pulse checks.',
        timestamp: time,
        referralCard: {
          targetChannelId: 'cardio',
          specialistName: 'CardioVitals — BP & Heart Tracker',
          specialtyBadge: '[Vitals]',
          avatarColor: '#ef4444',
          description: 'AHA Blood Pressure staging, Mean Arterial Pressure calculations, and pulse logging.',
          buttonText: 'Message CardioVitals',
          promptPreset: 'I would like to log and review my blood pressure readings.'
        },
        quickReplies: ['Log 120/80 mmHg', 'Check warning symptoms', 'Emergency signs']
      };
    }

    if (query.includes('blood') || query.includes('cbc') || query.includes('platelet') || query.includes('report') || query.includes('lab') || query.includes('test') || query.includes('khoon')) {
      if (isHindi) {
        return {
          text: 'रक्त परीक्षण और सीबीसी (CBC) रिपोर्ट के सटीक मूल्यांकन के लिए हीमोग्लोबिन, श्वेत रक्त कोशिकाएं (WBC) और प्लेटलेट्स का संयुक्त विश्लेषण आवश्यक है।\n\nमैं आपको हमारे पैथोलॉजी विशेषज्ञ (PathoLab AI) से जोड़ रहा हूँ:',
          timestamp: time,
          referralCard: {
            targetChannelId: 'labs',
            specialistName: 'PathoLab AI — Lab Report Analyzer',
            specialtyBadge: '[Labs]',
            avatarColor: '#3b82f6',
            description: 'सीबीसी रिपोर्ट अपलोड करें या मान दर्ज करें।',
            buttonText: 'पैथोलैब से परामर्श करें',
            promptPreset: 'कृपया मेरी रक्त परीक्षण (CBC) रिपोर्ट का विश्लेषण करें।'
          },
          quickReplies: ['सीबीसी रिपोर्ट विश्लेषण', 'कम प्लेटलेट्स गाइड', 'डॉक्टर से कब मिलें']
        };
      }

      return {
        text: 'I noted your reference to laboratory investigations. For an accurate differential diagnosis, Complete Blood Counts (CBC), differential leukocyte counts, and inflammatory markers must be evaluated together.\n\nI am referring you directly to our Pathology specialist for a line-by-line lab report breakdown:',
        timestamp: time,
        referralCard: {
          targetChannelId: 'labs',
          specialistName: 'PathoLab AI — Lab Report Analyzer',
          specialtyBadge: '[Labs]',
          avatarColor: '#3b82f6',
          description: 'Upload lab reports or paste numerical values for reference range grading and interpretation.',
          buttonText: 'Message PathoLab AI',
          promptPreset: 'Please interpret my recent blood test report values.'
        },
        quickReplies: ['CBC interpretation', 'Check high WBC', 'Low platelets guide']
      };
    }

    if (query.includes('skin') || query.includes('rash') || query.includes('itch') || query.includes('spot') || query.includes('acne') || query.includes('khujli')) {
      if (isHindi) {
        return {
          text: 'त्वचा के लक्षणों में चकत्तों का प्रकार, उभार और क्या वे छूने पर हल्के पड़ते हैं (Blanching test) देखना महत्वपूर्ण होता है।\n\nहमारे त्वचा विशेषज्ञ (DermVision) आपकी सहायता कर सकते हैं:',
          timestamp: time,
          referralCard: {
            targetChannelId: 'derm',
            specialistName: 'DermVision — Skin & Rash Triage',
            specialtyBadge: '[Derm]',
            avatarColor: '#ec4899',
            description: 'त्वचा के चकत्ते, खुजली और दानों का विश्लेषण।',
            buttonText: 'डर्मविजन से परामर्श करें',
            promptPreset: 'मेरी त्वचा पर चकत्ते और खुजली हो रही है।'
          },
          quickReplies: ['लाल चकत्ते', 'चेहरे के दाने', 'खुजली का घरेलू उपाय']
        };
      }

      return {
        text: 'Skin manifestations require assessing lesion morphology, border demarcation, and whether they blanch under light pressure.\n\nOur Dermatology specialist can help triage your cutaneous symptoms:',
        timestamp: time,
        referralCard: {
          targetChannelId: 'derm',
          specialistName: 'DermVision — Skin & Rash Triage',
          specialtyBadge: '[Derm]',
          avatarColor: '#ec4899',
          description: 'Morphological assessment of cutaneous rashes, urticaria, eczema, and skin lesions.',
          buttonText: 'Message DermVision',
          promptPreset: 'I have a rash on my skin that started recently.'
        },
        quickReplies: ['Itchy red bumps', 'Facial rash', 'Sunburn irritation']
      };
    }

    // Default General Triage Response
    if (isHindi) {
      return {
        text: `प्रारंभिक स्वास्थ्य विश्लेषण:\n\n• दर्ज लक्षण: "${userMessage}"\n• आवश्यकता स्तर: मध्यम (Moderate)\n• सलाह: तापमान हर 6 घंटे में मापें, पर्याप्त पानी और ओआरएस (ORS) लें। यदि तेज बुखार (>102°F) या लगातार उल्टी हो, तो तुरंत डॉक्टर से मिलें।\n\nक्या आप पैथोलॉजी लैब या पोषण विशेषज्ञ से परामर्श करना चाहते हैं?`,
        timestamp: time,
        referralCard: {
          targetChannelId: 'nutri',
          specialistName: 'NutriCare — Diet & Recovery',
          specialtyBadge: '[Diet]',
          avatarColor: '#10b981',
          description: 'व्यक्तिगत आहार योजना और हाइड्रेशन गाइड।',
          buttonText: 'न्यूट्रीकेयर से परामर्श करें',
          promptPreset: 'मेरे लक्षणों के लिए उपयुक्त आहार और तरल पदार्थ क्या हैं?'
        },
        quickReplies: ['हाइड्रेशन योजना', 'डॉक्टर को कब दिखाएं', 'पैथोलैब AI']
      };
    }

    return {
      text: `Clinical Triage Assessment:\n\n• Primary concern logged: "${userMessage}"\n• Urgency Tier: Moderate\n• Recommendation: Monitor temperature every 6 hours, maintain oral rehydration (2.5L/day), and seek urgent medical evaluation if you develop high fever (>102°F), persistent vomiting, or localized severe pain.\n\nWould you like me to connect you with our Pathology lab or Nutrition recovery specialist?`,
      timestamp: time,
      referralCard: {
        targetChannelId: 'nutri',
        specialistName: 'NutriCare — Diet & Recovery',
        specialtyBadge: '[Diet]',
        avatarColor: '#10b981',
        description: 'Personalized recovery diet plans, hydration calculators, and micronutrient support.',
        buttonText: 'Message NutriCare',
        promptPreset: 'What recovery meals and fluids do you recommend for my symptoms?'
      },
      quickReplies: ['Check hydration plan', 'When to see a doctor', 'Consult PathoLab AI']
    };
  }

  // 2. Labs: PathoLab AI
  if (channelId === 'labs') {
    if (query.includes('platelet') || query.includes('thrombocyte') || query.includes('dengue') || query.includes('bleeding') || query.includes('प्लेटलेट') || query.includes('डेंगू')) {
      if (isHindi) {
        return {
          text: `पैथोलैब AI — प्लेटलेट एवं डेंगू बायोमार्कर विश्लेषण:\n\n• क्लिनिकल मूल्यांकन: बुखार के साथ प्लेटलेट्स की कमी (थ्रोम्बोसाइटोपेनिया) अक्सर वायरल बुखार या डेंगू संक्रमण में देखी जाती है।\n• सुरक्षा निर्देश: एस्पिरिन (Aspirin) या ब्रूफेन (Ibuprofen) जैसी रक्त पतला करने वाली दर्द निवारक दवाएं बिल्कुल न लें।\n• निगरानी अनुसूची: प्लेटलेट स्तर की गतिशीलता जांचने के लिए हर 24 से 48 घंटे में सीबीसी (CBC) टेस्ट दोहराएं।\n• आपातकालीन चेतावनी: मसूड़ों से खून आना, उल्टी में खून या त्वचा पर लाल चकत्ते (Petechiae) दिखें तो तुरंत 112/108 डायल करें।`,
          timestamp: time,
          vitalsSummary: [
            { label: 'प्लेटलेट काउंट (सीबीसी)', value: '142,000 /µL (सीमांत)', status: 'warning', clinical_note: '48 घंटे में दोबारा जांच आवश्यक।' },
            { label: 'डब्ल्यूएचओ डेंगू दिशानिर्देश', value: 'सुरक्षा सीमा >=150k', status: 'normal' }
          ],
          formulaCitation: 'WHO Dengue Guidelines 2009',
          quickReplies: ['प्लेटलेट बढ़ाने का आहार', '48 घंटे बाद टेस्ट', 'डॉक्टर एजिस से पूछें']
        };
      }
      return {
        text: `PathoLab AI Laboratory Interpretation — Platelets & Thrombocytopenia:\n\n• Clinical Assessment: Counts below 150,000/µL in acute febrile illness indicate active bone marrow suppression or peripheral platelet clearance (frequently seen in Dengue/viral fevers).\n• Critical Hemostatic Precautions: Strictly avoid NSAIDs (ibuprofen, aspirin) as they inhibit platelet aggregation. Use only paracetamol if directed by a physician.\n• Serial Monitoring: Repeat Complete Blood Count (CBC) every 24 to 48 hours to track platelet nadir.\n• Emergency Red Flag: Spontaneous gum bleeding, epistaxis, or cutaneous petechiae warrants immediate emergency admission.`,
        timestamp: time,
        vitalsSummary: [
          { label: 'Platelet Count (CBC)', value: '142,000 /µL (Borderline)', status: 'warning', clinical_note: 'Mild thrombocytopenia. Repeat in 48 hours.' },
          { label: 'WHO Dengue Criteria', value: 'Threshold: 150,000 /µL', status: 'normal' }
        ],
        formulaCitation: 'WHO Dengue Guidelines 2009 (Document No: WHO/HTM/NTD/DEN/2009.1)',
        quickReplies: ['Retest in 48 hours?', 'Diet to raise platelets', 'Consult General Triage']
      };
    }

    if (query.includes('hemoglobin') || query.includes('hb') || query.includes('anemia') || query.includes('rbc') || query.includes('हीमोग्लोबिन') || query.includes('एनीमिया')) {
      if (isHindi) {
        return {
          text: `पैथोलैब AI — हीमोग्लोबिन (Hb) एवं एनीमिया विश्लेषण:\n\n• क्लिनिकल अंतर्दृष्टि: हीमोग्लोबिन शरीर में ऑक्सीजन ले जाने का काम करता है। कम मान एनीमिया, थकान, सांस फूलने या कमजोरी का कारण बन सकते हैं।\n• आहार सहायता: पालक, सहजन (मोरिंगा), चुकंदर और दालों के साथ नींबू का रस (विटामिन सी) लें। चाय/कॉफी भोजन के साथ न पिएं।\n• अनुशंसित अनुवर्ती: सीरम फेरिटिन (आयरन स्टोरेज) और पेरिफेरल स्मीयर की जांच हेतु चिकित्सक से परामर्श लें।`,
          timestamp: time,
          vitalsSummary: [
            { label: 'हीमोग्लोबिन (Hb)', value: '13.8 g/dL (सामान्य)', status: 'normal' },
            { label: 'आरबीसी सूचकांक (MCV)', value: '88 fL (सामान्य)', status: 'normal' }
          ],
          formulaCitation: 'CLSI Reference Intervals & WHO Anemia Criteria',
          quickReplies: ['आयरन युक्त आहार', 'सीरम फेरिटिन टेस्ट', 'थकान के लक्षण']
        };
      }
      return {
        text: `PathoLab AI Laboratory Interpretation — Hemoglobin & Erythrocyte Indices:\n\n• Diagnostic Insight: Hemoglobin reflects systemic oxygen delivery capacity. Reduced values signify anemia requiring differentiation between microcytic (iron deficiency) and macrocytic (B12/folate) patterns.\n• Dietary Synergy: Enhance iron uptake with drumstick leaves, lentils, and citrus Vitamin C; avoid tea/coffee within 1 hour of meals.\n• Clinical Correlation: Exertional fatigue or pallor warrants serum ferritin and iron saturation testing.`,
        timestamp: time,
        vitalsSummary: [
          { label: 'Hemoglobin (Hb)', value: '13.8 g/dL (Normal)', status: 'normal' },
          { label: 'RBC Indices (MCV)', value: '88 fL (Normocytic)', status: 'normal' }
        ],
        formulaCitation: 'CLSI Reference Intervals & WHO Anemia Criteria',
        quickReplies: ['Diet to raise iron', 'Serum ferritin check', 'Fatigue symptoms']
      };
    }

    if (isHindi) {
      return {
        text: `पैथोलैब बायोमार्कर विश्लेषण:\n\n1. हीमोग्लोबिन और लाल रक्त कोशिकाएं: ऑक्सीजन संवहन क्षमता का संकेत। कमी एनीमिया की ओर संकेत करती है।\n2. श्वेत रक्त कोशिकाएं (WBC): 11,000/µL से अधिक मान संक्रमण या सूजन दर्शाता है।\n3. प्लेटलेट्स: 100k-150k के बीच प्लेटलेट्स वायरल बुखार या डेंगू में निरंतर निगरानी की मांग करते हैं।\n\nहमेशा डॉक्टर एजिस के निष्कर्षों से लैब मानों का मिलान करें।`,
        timestamp: time,
        vitalsSummary: [
          { label: 'हीमोग्लोबिन (Hb)', value: '13.8 g/dL (सामान्य)', status: 'normal' },
          { label: 'कुल WBC', value: '7,200 /µL (सामान्य)', status: 'normal' },
          { label: 'प्लेटलेट काउंट', value: '142,000 /µL (सीमांत)', status: 'warning', clinical_note: '48 घंटे में दोबारा जांच आवश्यक।' },
          { label: 'ईएसआर (ESR)', value: '18 mm/hr', status: 'normal' }
        ],
        formulaCitation: 'WHO Dengue Guidelines 2009 & Miller ESR Formulation',
        quickReplies: ['प्लेटलेट बढ़ाने का आहार', '48 घंटे बाद टेस्ट', 'डॉक्टर एजिस से पूछें']
      };
    }

    return {
      text: `PathoLab Biomarker Breakdown:\n\n1. Hemoglobin & Red Cells: Evaluates oxygen-carrying capacity. Mild reductions suggest microcytic or normocytic anemia.\n2. Total Leukocytes (WBC): Elevation (>11,000 /µL) indicates acute bacterial or reactive inflammation; low counts often accompany early viral infections.\n3. Platelets: Essential for primary hemostasis. Counts between 100k-150k require serial monitoring in acute febrile illnesses.\n\nAlways correlate lab values with clinical findings from Dr. Aegis.`,
      timestamp: time,
      vitalsSummary: [
        { label: 'Hemoglobin', value: '13.8 g/dL (Normal)', status: 'normal' },
        { label: 'Total WBC', value: '7,200 /µL (Normal)', status: 'normal' },
        { label: 'Platelet Count', value: '142,000 /µL (Borderline)', status: 'warning', clinical_note: 'Mild thrombocytopenia. Repeat in 48 hours.' },
        { label: 'ESR (1st hr)', value: '18 mm/hr', status: 'normal' }
      ],
      formulaCitation: "WHO Dengue Guidelines 2009 & Miller's ESR Formulation (BMJ 1983; DOI: 10.1136/bmj.286.6361.266)",
      quickReplies: ['Retest in 48 hours?', 'Diet to raise platelets', 'Consult General Triage']
    };
  }

  // 3. Cardio: CardioVitals
  if (channelId === 'cardio') {
    if (query.includes('pulse') || query.includes('heart rate') || query.includes('tachycardia') || query.includes('palpitat') || query.includes('racing') || query.includes('धड़कन') || query.includes('पल्स')) {
      if (isHindi) {
        return {
          text: `कार्डियोवाइटल्स — हृदय गति (Heart Rate) एवं धड़कन विश्लेषण:\n\n• आराम की सामान्य पल्स: 60 से 100 bpm।\n• सामान्य कारक: निर्जलीकरण, बुखार, कैफीन, तनाव या नींद की कमी से हृदय गति बढ़ सकती है।\n• शांतिदायक तकनीक: 5 मिनट शांत बैठकर धीमी सांस लें (4 सेकंड सांस लें, 6 सेकंड छोड़ें) और पानी पिएं।\n\n⚠️ आपातकालीन चेतावनी: यदि तेज धड़कन के साथ सीने में भारीपन, सांस फूलना या चक्कर आए तो तुरंत 112 डायल करें।`,
          timestamp: time,
          vitalsSummary: [
            { label: 'सामान्य विश्राम पल्स', value: '60–100 bpm', status: 'normal' },
            { label: 'लक्ष्य सिस्टोलिक', value: '< 120 mmHg', status: 'normal' }
          ],
          formulaCitation: 'AHA Clinical Guidelines on Resting Heart Rate Dynamics',
          quickReplies: ['पल्स कम करने के उपाय', 'डीप ब्रीदिंग तकनीक', 'बीपी लॉग करें']
        };
      }
      return {
        text: `CardioVitals Hemodynamic Analysis — Heart Rate & Palpitations:\n\n• Normal Resting Window: 60–100 beats per minute (bpm) for adults.\n• Common Benign Drivers: Acute dehydration, febrile illness, caffeine excess, emotional stress, or fatigue.\n• Vagal Calming Protocol: Sit quietly, practice slow diaphragmatic breathing (4s in, 6s out), and drink 300–500 mL water.\n\n🚨 CRITICAL WARNING: If accompanied by crushing chest pressure, shortness of breath, or syncope, call emergency services (112 / 108) immediately.`,
        timestamp: time,
        vitalsSummary: [
          { label: 'Resting Pulse Target', value: '60–100 bpm', status: 'normal' },
          { label: 'Target Blood Pressure', value: '< 120/80 mmHg', status: 'normal' }
        ],
        formulaCitation: 'AHA Clinical Guidelines on Resting Heart Rate Dynamics',
        quickReplies: ['Calming breathing tips', 'Log resting BP', 'When to see cardiologist']
      };
    }

    if (query.includes('lower') || query.includes('reduce') || query.includes('dash') || query.includes('salt') || query.includes('lifestyle') || query.includes('exercise') || query.includes('घटाने') || query.includes('कम करने')) {
      if (isHindi) {
        return {
          text: `कार्डियोवाइटल्स — रक्तचाप नियंत्रित करने के नैदानिक उपाय (DASH):\n\n• नमक नियंत्रण: दिन भर में 1 चम्मच (2,000 mg सोडियम) से कम नमक लें। पापड़, अचार और नमकीन से बचें।\n• पोटैशियम युक्त आहार: नारियल पानी, केला, हरी पत्तेदार सब्जियां और दालें रक्त वाहिकाओं को आराम देती हैं।\n• एरोबिक व्यायाम: सप्ताह में 150 मिनट मध्यम तेज गति से टहलना बीपी को 4-8 mmHg तक कम कर सकता है।\n• तनाव मुक्ति: 15-20 मिनट ध्यान या प्राणायाम करें, तंबाकू और धूम्रपान से बचें।`,
          timestamp: time,
          vitalsSummary: [
            { label: 'दैनिक सोडियम सीमा', value: '< 2,000 mg/दिन', status: 'normal' },
            { label: 'साप्ताहिक व्यायाम लक्ष्य', value: '150 मिनट/सप्ताह', status: 'normal' }
          ],
          formulaCitation: '2017 AHA/ACC Non-Pharmacological Blood Pressure Management',
          quickReplies: ['डैश (DASH) डाइट मेन्यू', 'नमक कम करने के टिप्स', 'व्यायाम दिशा-निर्देश']
        };
      }
      return {
        text: `CardioVitals Hemodynamic Protocol — Blood Pressure Modulation:\n\n• Sodium Moderation: Limit sodium intake to <2,000 mg/day (~1 level tsp salt). Exclude papads, pickles, and salty packaged snacks.\n• DASH Dietary Pattern: Abundant potassium and magnesium from tender coconut water, spinach, bananas, and legumes to promote vasodilation.\n• Aerobic Conditioning: 150+ minutes weekly of brisk walking or swimming delivers clinically meaningful blood pressure reduction (4–8 mmHg SBP).\n• De-Stressing: Practice mindfulness or slow paced respiration; avoid all tobacco and alcohol.`,
        timestamp: time,
        vitalsSummary: [
          { label: 'Sodium Restriction', value: '< 2,000 mg/day', status: 'normal' },
          { label: 'Aerobic Exercise Target', value: '150 mins/week', status: 'normal' }
        ],
        formulaCitation: '2017 AHA/ACC Non-Pharmacological Blood Pressure Management',
        quickReplies: ['DASH Diet Menu', 'Low-sodium tips', 'Aerobic workout pacing']
      };
    }

    if (isHindi) {
      return {
        text: `कार्डियोवस्कुलर रक्तचाप विश्लेषण:\n\n• वर्गीकरण: 120-129 mmHg सिस्टोलिक रक्तचाप को AHA दिशानिर्देशों के तहत 'Elevated' माना जाता है।\n• औसत धमनी दबाव (MAP): सामान्य सीमा 70-100 mmHg है, जो अंगों में पर्याप्त रक्त प्रवाह दर्शाती है।\n• मापने का नियम: जांच से पहले 5 मिनट शांत बैठें। कफ को दिल की ऊंचाई पर रखें।\n\n⚠️ यदि सीने में भारीपन, चक्कर या सांस फूलने की समस्या हो, तो तुरंत 112 डायल करें।`,
        timestamp: time,
        vitalsSummary: [
          { label: 'लक्ष्य सिस्टोलिक', value: '< 120 mmHg', status: 'normal' },
          { label: 'लक्ष्य डायस्टोलिक', value: '< 80 mmHg', status: 'normal' },
          { label: 'औसत धमनी दबाव (MAP)', value: '96.7 mmHg', status: 'normal' },
          { label: 'पल्स प्रेशर', value: '44 mmHg', status: 'normal' }
        ],
        formulaCitation: '2017 AHA/ACC Hypertension Guideline',
        quickReplies: ['बीपी स्टेज क्या है?', 'पल्स प्रेशर का अर्थ', 'डैश (DASH) डाइट']
      };
    }

    return {
      text: `Cardiovascular Hemodynamics Summary:\n\n• Classification: Blood pressure readings between 120-129 mmHg systolic and <80 diastolic are classified as Elevated under AHA/ACC guidelines.\n• MAP (Mean Arterial Pressure): Normal range is 70–100 mmHg, indicating adequate organ perfusion.\n• Measurement Protocol: Sit quietly for 5 minutes before logging. Keep the cuff at heart level with both feet flat on the floor. Avoid caffeine or exercise 30 minutes prior.\n\n⚠️ If accompanied by chest tightness, dizzy spells, or sudden shortness of breath, please dial 112 immediately.`,
      timestamp: time,
      vitalsSummary: [
        { label: 'Target Systolic', value: '< 120 mmHg', status: 'normal' },
        { label: 'Target Diastolic', value: '< 80 mmHg', status: 'normal' },
        { label: 'Mean Arterial (MAP)', value: '96.7 mmHg', status: 'normal' },
        { label: 'Pulse Pressure', value: '44 mmHg', status: 'normal' }
      ],
      formulaCitation: "2017 AHA/ACC Hypertension Guideline (J Am Coll Cardiol 2018; DOI: 10.1016/j.jacc.2017.11.006)",
      quickReplies: ['AHA BP Stages', 'Pulse pressure meaning', 'DASH Diet Guide']
    };
  }

  // 4. Derm: DermVision
  if (channelId === 'derm') {
    if (query.includes('acne') || query.includes('pimple') || query.includes('breakout') || query.includes('blackhead') || query.includes('चेहरे') || query.includes('मुंहासे') || query.includes('दाने')) {
      if (isHindi) {
        return {
          text: `डर्मविज़न — मुँहासे एवं तैलीय त्वचा क्लिनिकल देखभाल:\n\n• कोमल सफाई: दिन में 2 बार हल्के गैर-कॉमेडोजेनिक क्लींजर से चेहरा धोएं। त्वचा को जोर से न रगड़ें।\n• मुंहासों को न दबाएं: दबाने या फोड़ने से संक्रमण गहराई में जाता है और स्थायी दाग/खड्डे बन सकते हैं।\n• स्वच्छता: तकिए के कवर को नियमित बदलें, चेहरे को बार-बार न छुएं।\n• गैर-चिकित्सीय देखभाल: भारी तेल या गाढ़ी क्रीम लगाने से बचें जो रोमछिद्रों को बंद कर सकती हैं।`,
          timestamp: time,
          quickReplies: ['मुँहासों के घरेलू उपाय', 'क्लींजर चुनाव टिप्स', 'डर्मेटोलॉजिस्ट से मिलें']
        };
      }
      return {
        text: `DermVision Cutaneous Triage — Acne & Follicular Assessment:\n\n• Gentle Cleansing: Wash with a mild, non-comedogenic foaming cleanser twice daily without abrasive physical scrubbing.\n• Non-Manipulation Directive: Do not squeeze or pick lesions to avoid scarring and post-inflammatory hyperpigmentation.\n• Hygiene: Use lightweight water-based hydration; change pillowcases every 2–3 days to limit sebum transfer.\n• Medical Evaluation: If cystic or deep nodules develop, arrange a dermatologist consultation.`,
        timestamp: time,
        quickReplies: ['Gentle skincare steps', 'Non-comedogenic guide', 'Consult dermatologist']
      };
    }

    if (query.includes('eczema') || query.includes('dry') || query.includes('flak') || query.includes('peel') || query.includes('सूखी') || query.includes('एक्जिमा') || query.includes('पपड़ी')) {
      if (isHindi) {
        return {
          text: `डर्मविज़न — शुष्क त्वचा एवं एक्जिमा (Eczema) सुरक्षा गाइड:\n\n• 'सोक एंड सील' तकनीक: केवल गुनगुने पानी से 5-10 मिनट स्नान करें और नहाने के 3 मिनट के भीतर गाढ़ा सेरामाइड मॉइस्चराइजर लगाएं।\n• साबुन का चुनाव: खुशबूदार साबुन के बजाय सिंडेट (Syndet) या साबुन-मुक्त क्लींजर का उपयोग करें।\n• खुजली नियंत्रण: खुजलाने के बजाय प्रभावित जगह पर ठंडे पानी की साफ पट्टी रखें।\n• कपड़े: 100% शुद्ध सूती कपड़े पहनें, ऊनी कपड़ों से सीधा संपर्क न होने दें।`,
          timestamp: time,
          quickReplies: ['सोक एंड सील विधि', 'मॉइस्चराइजर गाइड', 'खुजली से राहत']
        };
      }
      return {
        text: `DermVision Cutaneous Triage — Eczematous & Barrier Impairment Care:\n\n• 'Soak & Seal' Hydration: Bathe in lukewarm water for under 10 minutes. Within 3 minutes, liberally apply a thick, fragrance-free ceramide or petrolatum emollient.\n• Gentle Cleansers: Use soap-free syndet cleansing bars rather than harsh alkaline soaps.\n• Pruritus Management: Apply cold, damp compresses to soothe itch pathways; keep fingernails closely trimmed.\n• Apparel: Wear breathable unbleached cotton; avoid synthetic or wool friction.`,
        timestamp: time,
        quickReplies: ['Soak & Seal steps', 'Ceramide emollient guide', 'When to see a doctor']
      };
    }

    if (isHindi) {
      return {
        text: `त्वचा रोग प्राथमिक जांच:\n\n• त्वचा विश्लेषण: खुजली के साथ लाल चकत्ते अक्सर कॉन्टैक्ट डर्मेटाइटिस, वायरल बुखार या एलर्जी के कारण होते हैं।\n• घरेलू देखभाल:\n  1. जलन कम करने के लिए ठंडे पानी की पट्टी लगाएं।\n  2. गर्म पानी और कठोर साबुन से बचें।\n  3. खुजलाने से बचें ताकि संक्रमण न फैले।\n• चेतावनी: यदि होंठ, जीभ या गले में सूजन हो तो तुरंत आपातकालीन चिकित्सा सहायता लें।`,
        timestamp: time,
        quickReplies: ['ठंडी पट्टी कैसे लगाएं', 'डॉक्टर को कब दिखाएं', 'चकत्तों का कारण']
      };
    }

    return {
      text: `Dermatology Triage Evaluation:\n\n• Cutaneous Assessment: Acute erythematous lesions with pruritus (itching) are frequently triggered by contact dermatitis, viral exanthems, or allergic urticaria.\n• Immediate Home Measures:\n  1. Apply cool, moist compresses to soothe inflammatory flare.\n  2. Avoid hot showers and harsh chemical soaps.\n  3. Refrain from scratching to prevent secondary bacterial impetiginization.\n• Red Flag Warning: If you notice lip/tongue swelling, facial puffiness, or difficulty swallowing, seek emergency medical care immediately for anaphylaxis.`,
      timestamp: time,
      quickReplies: ['Blanching test tips', 'Cool compress steps', 'When to see a dermatologist']
    };
  }

  // 5. Nutri: NutriCare
  if (query.includes('sugar') || query.includes('diabet') || query.includes('glycemic') || query.includes('glucose') || query.includes('मधुमेह') || query.includes('शुगर')) {
    if (isHindi) {
      return {
        text: `न्यूट्रीकेयर — मधुमेह एवं रक्त शर्करा अनुकूल पोषण योजना:\n\n• जटिल कार्बोहाइड्रेट: साबुत बाजरा, ज्वार, ओट्स और भूसी युक्त अनाज चुनें जिनका ग्लाइसेमिक इंडेक्स (GI) कम हो।\n• उच्च फाइबर: मेथी दाना, करेला, पालक और हरी बीन्स रक्त में ग्लूकोज के अवशोषण को धीमा करते हैं।\n• परहेज: सफेद चीनी, मैदे से बनी वस्तुएं, फलों के जूस और गहरे तले स्नैक्स से बचें।\n• भोजन का समय: दिन में 4-5 बार संतुलित, छोटी मात्रा में भोजन लें।\n\nचिकित्सा अस्वीकरण: यह मार्गदर्शन पोषण संबंधी सलाह है, डॉक्टर द्वारा निर्धारित दवा का विकल्प नहीं।`,
        timestamp: time,
        vitalsSummary: [
          { label: 'दैनिक तरल लक्ष्य', value: '2.5 लीटर/दिन', status: 'normal' },
          { label: 'ग्लाइसेमिक लक्ष्य', value: 'कम GI जटिल कार्ब्स', status: 'normal' }
        ],
        formulaCitation: 'ADA Clinical Nutrition Standards of Care & Glycemic Index Guide',
        quickReplies: ['कम GI वाले खाद्य पदार्थ', 'मेथी दाने का उपयोग', 'मधुमेह मील प्लान']
      };
    }
    return {
      text: `NutriCare Clinical Nutrition Protocol — Glycemic Management:\n\n• Low-GI Complex Carbohydrates: Prioritize steel-cut oats, millets (foxtail, pearl), quinoa, and legumes over polished white rice or refined wheat.\n• Soluble Fiber & Micronutrients: Incorporate fenugreek (methi seeds), bitter gourd, and non-starchy leafy greens to modulate postprandial glucose surges.\n• Items to Restrict: Avoid refined sugars, packaged juices, sweetened beverages, and ultra-processed fried carbohydrates.\n• Meal Pacing: Maintain consistent meal timing with 4–5 small, portion-controlled meals to prevent glycemic spikes.\n\nMedical Disclaimer: NutriCare provides supportive dietary guidance only. Do not alter physician-prescribed diabetic medications without direct clinical supervision.`,
      timestamp: time,
      vitalsSummary: [
        { label: 'Daily Fluid Target', value: '2.5 Liters/day', status: 'normal' },
        { label: 'Glycemic Target', value: 'Low-GI Complex Carbs', status: 'normal' }
      ],
      formulaCitation: 'ADA Standards of Care in Diabetes & Glycemic Index Clinical Guidelines',
      quickReplies: ['Low-GI food guide', 'Fenugreek benefits', '3-day diabetic menu']
    };
  }

  if (query.includes('uric') || query.includes('gout') || query.includes('purine') || query.includes('यूरिक') || query.includes('गाउट') || query.includes('गठिया')) {
    if (isHindi) {
      return {
        text: `न्यूट्रीकेयर — यूरिक एसिड एवं गाउट नियंत्रण आहार:\n\n• जलयोजन प्राथमिकता: प्रतिदिन 2.8 लीटर तरल लें ताकि गुर्दे यूरिक एसिड को प्रभावी रूप से बाहर निकाल सकें।\n• कम प्यूरीन युक्त आहार: कम वसा वाला दूध और ताजा दही (यूरिक एसिड कम करने में सहायक), चेरी और नींबू पानी।\n• पूर्ण परहेज: रेड मीट, कलेजी, सीफूड, खमीर (yeast) और मीठे शीतल पेय से बचें।\n\nचिकित्सा अस्वीकरण: गंभीर दर्द या गाउट फ्लेयर में डॉक्टर से चिकित्सीय परामर्श लें।`,
        timestamp: time,
        vitalsSummary: [
          { label: 'दैनिक तरल लक्ष्य', value: '2.8 लीटर/दिन (किडनी फ्लश)', status: 'normal' },
          { label: 'प्यूरीन श्रेणी', value: 'कम प्यूरीन प्रोटोकॉल', status: 'normal' }
        ],
        formulaCitation: 'ACR Clinical Practice Guidelines for Management of Gout',
        quickReplies: ['यूरिक एसिड में क्या न खाएं', 'चेरी व नींबू पानी', 'गाउट डाइट चार्ट']
      };
    }
    return {
      text: `NutriCare Clinical Nutrition Protocol — Low-Purine Gout Care:\n\n• Renal Clearance Target: 2.8 Liters of fluid daily to promote urinary urate excretion and prevent synovial crystallization.\n• Low-Purine Staples: Emphasize low-fat milk and yogurt (proven uricosuric effect), non-purine vegetables, and dark berries or cherries.\n• Strict Exclusions: Eliminate organ meats (liver, kidney), red meat, shellfish, yeast extracts, beer, and high-fructose sweetened sodas.\n• Hydration Protocol: Drink 250 mL of water every 2 hours during daytime hours.\n\nMedical Disclaimer: Dietary modifications support urate lowering but do not substitute for formal clinical management in acute gout flares.`,
      timestamp: time,
      vitalsSummary: [
        { label: 'Renal Clearance Fluid', value: '2.8 Liters/day', status: 'normal' },
        { label: 'Purine Tier', value: 'Strict Low-Purine', status: 'normal' }
      ],
      formulaCitation: 'ACR Clinical Practice Guidelines for Management of Gout',
      quickReplies: ['Foods to avoid for gout', 'Tart cherry benefits', '3-day low-purine plan']
    };
  }

  if (query.includes('bp') || query.includes('hypertension') || query.includes('salt') || query.includes('dash') || query.includes('बीपी') || query.includes('रक्तचाप') || query.includes('नमक')) {
    if (isHindi) {
      return {
        text: `न्यूट्रीकेयर — उच्च रक्तचाप एवं DASH हृदय सुरक्षा आहार:\n\n• सोडियम प्रतिबंध: दिन भर में 1 चम्मच (2,000 mg सोडियम) से कम नमक लें। पापड़, अचार और पैकेटबंद नमकीन से बचें।\n• पोटैशियम युक्त आहार: नारियल पानी, केला, पालक और कद्दू के बीज रक्त वाहिकाओं को आराम देते हैं।\n• तेल व चिकनाई: तलने के बजाय उबला या भाप में पका भोजन लें। अखरोट और अलसी का सीमित सेवन करें।`,
        timestamp: time,
        vitalsSummary: [
          { label: 'दैनिक सोडियम सीमा', value: '< 2,000 mg/दिन', status: 'normal' },
          { label: 'पोटैशियम स्रोत', value: 'नारियल पानी, केला, पालक', status: 'normal' }
        ],
        formulaCitation: 'DASH Diet Nutritional Framework & AHA/ACC 2017 Guidelines',
        quickReplies: ['नमक घटाने के उपाय', 'डैश डाइट मेन्यू', 'पोटैशियम युक्त खाद्य']
      };
    }
    return {
      text: `NutriCare Clinical Nutrition Protocol — DASH Cardiovascular Diet:\n\n• Strict Sodium Moderation: Limit total sodium to <2,000 mg/day (~1 level tsp salt). Exclude papads, pickles, canned soups, and salted snacks.\n• Potassium-Magnesium Abundance: Consume tender coconut water, steamed leafy greens, bananas, and pumpkin seeds to enhance endothelial vasodilation.\n• Heart-Healthy Lipids: Minimize trans fats; incorporate small handfuls of walnuts or ground flaxseed.\n• Fiber Focus: 30+ grams of soluble and insoluble fiber daily from whole oats, legumes, and fresh produce.`,
      timestamp: time,
      vitalsSummary: [
        { label: 'Sodium Restriction', value: '< 2,000 mg/day', status: 'normal' },
        { label: 'Dietary Protocol', value: 'DASH Cardiovascular', status: 'normal' }
      ],
      formulaCitation: 'DASH Diet Nutritional Framework & AHA/ACC 2017 Guidelines',
      quickReplies: ['Low-sodium cooking tips', 'Potassium-rich foods', 'DASH weekly menu']
    };
  }

  if (isHindi) {
    return {
      text: `न्यूट्रीकेयर पुनरुद्धार पोषण योजना:\n\n• जलयोजन (Hydration): प्रतिदिन 2.5-3.0 लीटर तरल पदार्थ लें। ओआरएस (ORS), नारियल पानी और पतली दाल का पानी पिएं।\n• सुपाच्य आहार:\n  - मूंग दाल की पतली खिचड़ी या दलिया\n  - उबली हुई सब्जियां (गाजर, लौकी, पालक)\n  - ताज़ा दही या छाछ\n• परहेज: तेल, मिर्च-मसाले और भारी तले हुए भोजन से बचें।`,
      timestamp: time,
      vitalsSummary: [
        { label: 'दैनिक तरल लक्ष्य', value: '2,400 mL/दिन', status: 'normal' },
        { label: 'बुखार में अतिरिक्त तरल', value: '+300 mL/दिन', status: 'warning' },
        { label: 'कुल तरल लक्ष्य', value: '2.7 लीटर/दिन', status: 'normal' },
        { label: 'WHO ORS ऑस्मोलैरिटी', value: '245 mOsm/L', status: 'normal' }
      ],
      formulaCitation: 'Holliday-Segar Maintenance Fluid Equation & WHO ORS Formula',
      quickReplies: ['3-दिवसीय रिकवरी डाइट', 'ओआरएस (ORS) रेसिपी', 'आयरन युक्त आहार']
    };
  }

  return {
    text: `NutriCare Recovery Protocol:\n\n• Cellular Hydration: Aim for 2.5–3.0 liters of fluids daily. Incorporate oral electrolyte solutions (ORS), coconut water, and diluted clear broths to restore potassium and sodium balance.\n• Anti-Inflammatory Nutrition: Prioritize easily digestible meals:\n  - Khichdi or soft rice with mung dal\n  - Steamed vegetables (carrots, pumpkin, spinach)\n  - Probiotic curd / yogurt for gut microbiome support\n• Foods to Restrict: Avoid oily, heavily spiced, or processed foods during acute symptom recovery.\n\nWould you like a personalized 3-day recovery meal plan?`,
    timestamp: time,
    vitalsSummary: [
      { label: 'Baseline Fluid Target', value: '2,400 mL/day', status: 'normal' },
      { label: 'Fever Insensible Loss', value: '+300 mL/day', status: 'warning' },
      { label: 'Total Recovery Target', value: '2.7 Liters/day', status: 'normal' },
      { label: 'WHO ORS Osmolarity', value: '245 mOsm/L', status: 'normal' }
    ],
    formulaCitation: "Holliday-Segar Maintenance Fluid Equation (Pediatrics 1957; PMID: 13431307) & WHO ORS Formula",
    quickReplies: ['3-day recovery menu', 'Electrolyte recipe', 'Iron-rich food list']
  };
};

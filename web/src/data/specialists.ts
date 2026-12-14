import { SpecialistStateStore } from '@/types/chat';

const now = Date.now();
const minutesAgo = (m: number) => now - m * 60 * 1000;
const formatTime = (timestamp: number) => {
  const d = new Date(timestamp);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
};

export const INITIAL_SPECIALISTS: SpecialistStateStore = {
  triage: {
    id: 'triage',
    name: 'Dr. Aegis — General Triage',
    roleBadge: '[Triage]',
    category: 'triage',
    avatarColor: '#00a884',
    avatarBgLight: '#e6f7f2',
    avatarBgDark: '#0a332c',
    avatarIconName: 'Stethoscope',
    isPinned: true,
    unreadCount: 0,
    isTyping: false,
    draftText: '',
    statusSubtitle: 'online • Chief Triage Officer',
    infoBio: 'Autonomous clinical triage engine backed by fine-tuned PubMedBERT on CUDA and deterministic emergency safety guardrails. Evaluates symptoms and routes to specialized Bangalore care facilities.',
    credentials: 'MD / Clinical AI Architecture • AI Safety Protocol v3.0',
    composerPlaceholder: 'Describe your symptoms, duration, and severity...',
    quickPrompts: [
      'Fever & body ache',
      'Headache check',
      'Stomach pain',
      'When to see a doctor?'
    ],
    systemPrompt: 'You are Dr. Aegis, a senior general clinical triage AI. Evaluate patient symptoms with rigorous clinical safety protocol. Identify red flags immediately.',
    lastMessageTimestamp: minutesAgo(2),
    messages: [
      {
        id: 'triage-m1',
        sender: 'bot',
        text: 'Hello, I am Dr. Aegis — Chief Clinical Triage Officer. Please describe your primary symptoms, onset time, and severity rating (1-10).\n\nIf your consultation requires laboratory investigations, blood pressure logging, or dietary recovery, I can directly refer you to our specialized personas.',
        timestamp: formatTime(minutesAgo(12)),
        createdAt: minutesAgo(12),
        status: 'read',
        quickReplies: ['Fever & body ache', 'Check CBC blood report', 'Log BP reading']
      },
      {
        id: 'triage-m2',
        sender: 'user',
        text: 'I have had a mild fever and joint ache for 2 days. Also received my blood test report yesterday.',
        timestamp: formatTime(minutesAgo(6)),
        createdAt: minutesAgo(6),
        status: 'read'
      },
      {
        id: 'triage-m3',
        sender: 'bot',
        text: 'Clinical Triage Assessment\n\nPossible Conditions: Viral Prodrome / Dengue Surveillance\nUrgency Level: Moderate (Within 24 Hours)\n\nRecommended Action: Maintain oral rehydration therapy, monitor core temperature every 4-6 hours, and avoid NSAIDs until platelet count is verified.',
        timestamp: formatTime(minutesAgo(2)),
        createdAt: minutesAgo(2),
        status: 'read',
        referralCard: {
          targetChannelId: 'labs',
          specialistName: 'PathoLab AI — Lab Report Analyzer',
          specialtyBadge: '[Labs]',
          avatarColor: '#3b82f6',
          description: 'Multi-modal CBC & biomarker analyzer. Interprets platelets, leukocytes, and inflammatory markers.',
          buttonText: 'Message PathoLab AI',
          promptPreset: 'I have a 2-day fever and joint pain. Here is my blood test summary:'
        },
        recommendedHospitals: [
          {
            name: 'Bowring & Lady Curzon Hospital',
            zone: 'Central Bangalore',
            specialties: ['General Medicine', 'Fever Clinic', '24x7 Emergency'],
            distance: 1.4,
            phone: '+91 80 2559 1362'
          },
          {
            name: 'Manipal Hospital — HAL Old Airport Rd',
            zone: 'East Bangalore',
            specialties: ['Infectious Diseases', 'Hematology', 'Tertiary ICU'],
            distance: 3.2,
            phone: '+91 80 2502 4444'
          },
          {
            name: "St. John's Medical College Hospital",
            zone: 'Koramangala',
            specialties: ['Internal Medicine', 'Emergency Care', 'Laboratory Medicine'],
            distance: 4.8,
            phone: '+91 80 2206 5000'
          }
        ]
      }
    ]
  },

  labs: {
    id: 'labs',
    name: 'PathoLab AI — Lab Report Analyzer',
    roleBadge: '[Labs]',
    category: 'labs',
    avatarColor: '#3b82f6',
    avatarBgLight: '#eff6ff',
    avatarBgDark: '#172554',
    avatarIconName: 'FlaskConical',
    isPinned: false,
    unreadCount: 1,
    isTyping: false,
    draftText: '',
    statusSubtitle: 'online • Diagnostic Pathology AI',
    infoBio: 'Multi-modal laboratory analysis assistant. Reads PDF lab reports, scanned slips, or typed values. Computes reference intervals for CBC, Platelets (WHO Dengue criteria), and age-adjusted ESR.',
    credentials: 'CLIA / WHO Laboratory Diagnostic Reference Protocol',
    composerPlaceholder: 'Upload a lab PDF/photo or paste blood test values...',
    quickPrompts: [
      'Analyze CBC report',
      'Platelet count 120k',
      'HbA1c 6.2% range',
      'Thyroid TSH check'
    ],
    systemPrompt: 'You are PathoLab AI, a laboratory analysis specialist. Parse numerical values, reference ranges, and interpret clinical implications.',
    lastMessageTimestamp: minutesAgo(8),
    messages: [
      {
        id: 'labs-m1',
        sender: 'bot',
        text: 'PathoLab AI ready. Upload your CBC report (PDF/image) or paste numerical values (e.g., Hemoglobin 10.2 g/dL, WBC 11,500/µL, Platelets 140k). I will grade reference ranges and flag clinical risks.',
        timestamp: formatTime(minutesAgo(25)),
        createdAt: minutesAgo(25),
        status: 'read',
        quickReplies: ['Analyze CBC report', 'Platelet 120,000 /µL', 'HbA1c 6.2% range']
      },
      {
        id: 'labs-m2',
        sender: 'bot',
        text: 'Sample lab range insight: Platelets below 150,000/µL in acute febrile illness warrants daily monitoring for viral fever or dengue markers.',
        timestamp: formatTime(minutesAgo(8)),
        createdAt: minutesAgo(8),
        status: 'read',
        vitalsSummary: [
          { label: 'Hemoglobin (Hb)', value: '14.1 g/dL (Normal)', status: 'normal' },
          { label: 'Total WBC (Leukocytes)', value: '6,800 /µL (Normal)', status: 'normal' },
          { label: 'Platelet Count', value: '142,000 /µL (Borderline)', status: 'warning', clinical_note: 'Mild thrombocytopenia. Repeat in 48 hours.' },
          { label: 'Westergren ESR', value: '16 mm/hr (Normal)', status: 'normal' }
        ]
      }
    ]
  },

  cardio: {
    id: 'cardio',
    name: 'CardioVitals — BP & Heart Tracker',
    roleBadge: '[Vitals]',
    category: 'specialists',
    avatarColor: '#ef4444',
    avatarBgLight: '#fef2f2',
    avatarBgDark: '#450a0a',
    avatarIconName: 'Activity',
    isPinned: false,
    unreadCount: 0,
    isTyping: false,
    draftText: '',
    statusSubtitle: 'online • Cardiology & Vitals Engine',
    infoBio: 'Cardiovascular hemodynamics and risk stratification. Computes Mean Arterial Pressure (MAP) and Pulse Pressure (PP) under AHA/ACC 2017 clinical guidelines. Enforces strict hypertensive crisis veto.',
    credentials: 'AHA / ACC 2017 Guidelines • Clinical Hemodynamics Engine',
    composerPlaceholder: 'Log your BP (e.g., 128/84) and resting heart rate...',
    quickPrompts: [
      'Log BP reading',
      'High resting HR',
      'Post-exercise pulse',
      'BP cuff tips'
    ],
    systemPrompt: 'You are CardioVitals, a cardiovascular triage AI. Analyze blood pressure logs, heart rate variability patterns, and detect hypertensive emergencies.',
    lastMessageTimestamp: minutesAgo(40),
    messages: [
      {
        id: 'cardio-m1',
        sender: 'bot',
        text: 'CardioVitals ready. Log your systolic/diastolic blood pressure (e.g., 128/84) and pulse. \n\n⚠️ Safety Disclaimer: For crushing chest pain radiating to the jaw/left arm or sudden breathlessness, please dial emergency services (112 / 108) without delay.',
        timestamp: formatTime(minutesAgo(40)),
        createdAt: minutesAgo(40),
        status: 'read',
        quickReplies: ['Log 120/80 mmHg', 'Resting pulse 82 bpm', 'AHA BP Categories']
      }
    ]
  },

  derm: {
    id: 'derm',
    name: 'DermVision — Skin & Rash Triage',
    roleBadge: '[Derm]',
    category: 'specialists',
    avatarColor: '#ec4899',
    avatarBgLight: '#fdf2f8',
    avatarBgDark: '#500724',
    avatarIconName: 'Sparkles',
    isPinned: false,
    unreadCount: 0,
    isTyping: false,
    draftText: '',
    statusSubtitle: 'online • Dermatological AI',
    infoBio: 'Cutaneous symptom and morphology triage engine. Screens lesion borders, erythema blanching tests, and screens for anaphylaxis/mucosal red flags. Strictly non-prescriptive.',
    credentials: 'Dermatology Triage Engine • Fitzpatrick Scale Standard',
    composerPlaceholder: 'Describe the rash, itchiness, or attach a skin photo...',
    quickPrompts: [
      'Sudden itchy rash',
      'Acne vs. folliculitis',
      'Sunburn care',
      'Insect bite swelling'
    ],
    systemPrompt: 'You are DermVision, an AI dermatology triage assistant. Evaluate skin conditions, itchiness, morphology, and red flags like mucosal involvement.',
    lastMessageTimestamp: minutesAgo(65),
    messages: [
      {
        id: 'derm-m1',
        sender: 'bot',
        text: 'DermVision online. Describe the location, border characteristics, whether lesions blanch under light pressure, and if fever or mucosal involvement is present.',
        timestamp: formatTime(minutesAgo(65)),
        createdAt: minutesAgo(65),
        status: 'read',
        quickReplies: ['Itchy hives', 'Facial redness', 'Dry peeling patches']
      }
    ]
  },

  nutri: {
    id: 'nutri',
    name: 'NutriCare — Diet & Recovery',
    roleBadge: '[Diet]',
    category: 'specialists',
    avatarColor: '#10b981',
    avatarBgLight: '#ecfdf5',
    avatarBgDark: '#064e3b',
    avatarIconName: 'Salad',
    isPinned: false,
    unreadCount: 0,
    isTyping: false,
    draftText: '',
    statusSubtitle: 'online • Clinical Dietitian AI',
    infoBio: 'Evidence-based recovery nutrition and clinical hydration calculator. Computes daily fluid targets via Holliday-Segar + febrile insensible loss adjustments and formulates therapeutic Indian recovery diets.',
    credentials: 'RD / Clinical Nutrition Protocol • Holliday-Segar & WHO Guidelines',
    composerPlaceholder: 'Ask about recovery meals, hydration, or deficiencies...',
    quickPrompts: [
      'Calculate fluid needs',
      'Post-fever recovery diet',
      'Iron-rich Indian meals',
      'Electrolyte ORS recipe'
    ],
    systemPrompt: 'You are NutriCare, an expert clinical nutritionist AI. Provide personalized, gentle recovery diets, electrolyte formulas, and micronutrient advice.',
    lastMessageTimestamp: minutesAgo(120),
    messages: [
      {
        id: 'nutri-m1',
        sender: 'bot',
        text: 'NutriCare session active. Let me know if you are recovering from fever, managing dehydration, or looking for gut-friendly Indian meal plans (Khichdi, tender coconut water, ORS).',
        timestamp: formatTime(minutesAgo(120)),
        createdAt: minutesAgo(120),
        status: 'read',
        quickReplies: ['Calculate fluid needs', 'Post-fever meal plan', 'Electrolyte formula']
      }
    ]
  }
};

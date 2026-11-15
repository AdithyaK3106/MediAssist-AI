import { ChannelId, Message } from '@/types/chat';

const formatTime = () => {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
};

export const generateSpecialistReply = async (
  channelId: ChannelId,
  userMessage: string
): Promise<Partial<Message>> => {
  const query = userMessage.toLowerCase();
  const time = formatTime();

  // 1. Triage: Dr. Aegis
  if (channelId === 'triage') {
    if (query.includes('chest') || query.includes('heart') || query.includes('bp') || query.includes('blood pressure')) {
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

    if (query.includes('blood') || query.includes('cbc') || query.includes('platelet') || query.includes('report') || query.includes('lab') || query.includes('test')) {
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

    if (query.includes('skin') || query.includes('rash') || query.includes('itch') || query.includes('spot') || query.includes('bite') || query.includes('acne')) {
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
    return {
      text: `Dermatology Triage Evaluation:\n\n• Cutaneous Assessment: Acute erythematous lesions with pruritus (itching) are frequently triggered by contact dermatitis, viral exanthems, or allergic urticaria.\n• Immediate Home Measures:\n  1. Apply cool, moist compresses to soothe inflammatory flare.\n  2. Avoid hot showers and harsh chemical soaps.\n  3. Refrain from scratching to prevent secondary bacterial impetiginization.\n• Red Flag Warning: If you notice lip/tongue swelling, facial puffiness, or difficulty swallowing, seek emergency medical care immediately for anaphylaxis.`,
      timestamp: time,
      quickReplies: ['Blanching test tips', 'Cool compress steps', 'When to see a dermatologist']
    };
  }

  // 5. Nutri: NutriCare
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

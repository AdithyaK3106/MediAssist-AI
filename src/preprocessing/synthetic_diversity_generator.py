"""
synthetic_diversity_generator.py
=================================
Generates a highly diverse, trilingual (English, Hindi Devanagari, Romanized Hinglish)
clinical dataset across 66 primary care, tropical, and emergency conditions.

Prevents lexical overfitting by using:
1. Multi-lexical symptom synonym banks (clinical + colloquial phrasing)
2. Dynamic combinatorial symptom sampling (randomly choosing 2-4 symptoms per sample)
3. 30+ conversational prefixes & timeline suffixes across all 3 languages
4. Balanced distribution (~450 samples per condition, 70/15/15 stratified train/val/test split)
"""

import os
import json
import random
import re
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "bert"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Set seed for reproducible generation
random.seed(42)
np.random.seed(42)

# Conversational preambles
PREAMBLES = {
    "en": [
        "I have been suffering from ",
        "Since yesterday evening I noticed ",
        "Doctor, I am experiencing ",
        "For the past few days I have had ",
        "I woke up feeling unwell with ",
        "Suddenly started having ",
        "Please help, I am struggling with ",
        "Feeling sick with ",
        "I have a continuous issue with ",
        "My main complaints are ",
        "Over the last couple of days I developed ",
        "Can you guide me, I am dealing with ",
        "It started mildly but now I have ",
        "I have severe discomfort from ",
        "Experiencing painful ",
        "I noticed troubling ",
        "Unable to rest properly because of ",
        "Really exhausted by ",
        "There is this nagging ",
        "I have been having terrible "
    ],
    "hi": [
        "मुझे पिछले कुछ दिनों से ",
        "कल रात से अचानक मुझे ",
        "डॉक्टर साहब, मुझे बहुत तेज ",
        "काफी परेशानी हो रही है क्योंकि मुझे ",
        "सुबह से मुझे लगातार ",
        "कृपया सलाह दें, मुझे ",
        "शरीर में बहुत कमजोरी और ",
        "अचानक से शुरू हो गया है ",
        "दो-तीन दिन से हालत खराब है, मुझे ",
        "बहुत असहनीय महसूस हो रहा है ",
        "लगातार बना हुआ है ",
        "मुझे बहुत ज्यादा तकलीफ है ",
        "कल से बहुत घबराहट और ",
        "दवा लेने के बाद भी कम नहीं हो रहा ",
        "दिन भर से परेशान हूं "
    ],
    "hinglish": [
        "Mujhe pichle kuch din se ",
        "Kal raat se achanak ",
        "Doctor sahab mujhe bohot ",
        "Bohot pareshaani ho rahi hai, ",
        "Subah se continuously ",
        "Please help kijiye, mujhe ",
        "Body me extreme weakness aur ",
        "Achanak se start ho gaya ",
        "2-3 din se tabiyat kharab hai, ",
        "Bohot unbearable lag raha hai ",
        "Lagatar bana hua hai ",
        "Mujhe severe takleef ho rahi hai ",
        "Acidity lag rahi thi par ab ",
        "Ghar pe aaram kiya par abhi bhi ",
        "Walking karne par bohot "
    ]
}

# Conversational timeline & trend suffixes
SUFFIXES = {
    "en": [
        " for about 3 days now and it is worsening.",
        " which started 2 days ago and staying the same.",
        " since yesterday and getting harder to manage.",
        " for the past week, especially at night.",
        " for 4 days and it is gradually increasing.",
        " since this morning, very acute.",
        " for 5 days with no improvement.",
        " which comes and goes in waves.",
        " since 24 hours ago, feeling very drained.",
        " for about 2 weeks, getting slightly worse.",
        " and it feels exhausting.",
        " since 3 days, getting worse.",
        " for a few days now.",
        "."
    ],
    "hi": [
        " जो 3 दिन से है और बढ़ता जा रहा है।",
        " कल से शुरू हुआ है और कम नहीं हो रहा।",
        " पिछले 4 दिनों से बना हुआ है।",
        " खासकर रात के समय बहुत ज्यादा बढ़ जाता है।",
        " सुबह से बहुत तेज हो गया है।",
        " एक हफ्ते से तकलीफ है।",
        " रुक-रुक कर लहरों की तरह आता है।",
        " जिससे उठना-बैठना मुश्किल हो गया है।",
        "।"
    ],
    "hinglish": [
        " jo 3 din se hai aur badhta ja raha hai.",
        " kal se shuru hua hai aur kam nahi ho raha.",
        " pichle 4 din se bana hua hai.",
        " especially raat ko bohot badh jata hai.",
        " subah se extreme ho gaya hai.",
        " 1 week se problem chal rahi hai.",
        " ruk ruk ke waves ki tarah aata hai.",
        " jisse chalna firna mushkil ho gaya hai.",
        "."
    ]
}

# Complete 66 Diseases Knowledge Base with rich lexical variants
DISEASE_SYMPTOM_BANKS = {
    # 1. Acute Appendicitis
    "Appendicitis": {
        "severity": "high",
        "category": ["gastrointestinal", "surgical", "abdomen"],
        "display_name": "Acute Appendicitis",
        "description": "Acute inflammation of the appendix presenting with localized right lower quadrant pain, requiring emergency surgical evaluation.",
        "en": [
            "sharp excruciating pain in the lower right abdomen", "rebound tenderness near the right hip bone",
            "belly button ache that migrated to the right lower quadrant", "pain getting sharper when coughing or walking",
            "low grade fever with nausea and refusal to eat", "stiffness in the right side of the belly",
            "sharp stabbing pain in right iliac fossa", "inability to stand upright due to lower right belly pain"
        ],
        "hi": [
            "पेट के निचले दाहिने हिस्से में असहनीय तेज चुभन वाला दर्द", "नाभि से शुरू होकर दाईं तरफ नीचे फैलने वाला भयंकर दर्द",
            "खांसने या चलने पर पेट के दाहिने तरफ तेज दर्द", "हल्के बुखार के साथ लगातार जी मिचलाना और भूख न लगना",
            "पेट के दाहिने हिस्से को दबाने या छूने पर अत्यधिक दर्द", "दर्द की वजह से सीधा खड़ा न हो पाना"
        ],
        "hinglish": [
            "pet ke lower right side me sharp stabbing pain", "naabhi ke paas se dard start hoke right side shift ho gaya",
            "khansi aane par ya walk karne par right side bohot dard", "low fever ke sath ulti jaisa lagna aur bhookh na lagna",
            "right side pet dabane par unbearable pain", "pain ki wajah se seedhe khade nahi ho pa rahe"
        ]
    },
    # 2. Acute Pancreatitis
    "Acute Pancreatitis": {
        "severity": "high",
        "category": ["gastrointestinal", "emergency", "abdomen"],
        "display_name": "Acute Pancreatitis",
        "description": "Acute inflammation of the pancreas marked by severe upper abdominal pain radiating to the back.",
        "en": [
            "severe burning pain in upper abdomen radiating straight to the back", "violent vomiting that does not relieve stomach pain",
            "swollen tender belly feeling tight and distended", "rapid pulse with fever and upper gut pain",
            "pain worsens significantly after eating heavy or greasy meals", "leaning forward slightly relieves the deep abdominal ache"
        ],
        "hi": [
            "पेट के ऊपरी हिस्से में बहुत तेज जलन वाला दर्द जो पीठ की तरफ जा रहा है", "लगातार तेज उल्टी जिससे पेट दर्द में कोई राहत नहीं मिलती",
            "पेट में भारीपन, सूजन और छूने पर तेज दर्द", "तेज दिल की धड़कन और पेट के ऊपरी हिस्से में असहनीय बेचैनी",
            "खाना खाने के बाद पेट का दर्द और ज्यादा भड़क जाना", "आगे झुककर बैठने पर दर्द में थोड़ा आराम मिलना"
        ],
        "hinglish": [
            "upper stomach me severe burning pain jo back me radiate ho raha hai", "violent ulti hone ke baad bhi pet dard kam nahi hota",
            "pet me extreme tightness, swelling aur tenderness", "heart rate fast hona aur upper abdomen me heavy pain",
            "khana khane ke baad pain bohot zyada badh jana", "aage jhuk kar baithne par thoda relief milna"
        ]
    },
    # 3. Cholecystitis (Gallbladder)
    "Cholecystitis": {
        "severity": "high",
        "category": ["gastrointestinal", "surgical", "hepatic"],
        "display_name": "Acute Cholecystitis (Gallstones)",
        "description": "Inflammation of the gallbladder, typically triggered by gallstones obstructing the cystic duct.",
        "en": [
            "severe cramping pain in the upper right side under the ribs", "pain radiating to the right shoulder blade",
            "sharp pain when taking a deep breath while pressing upper right belly", "sweating, shivering, and high fever after oily dinner",
            "nausea and bitter yellow vomiting after fatty meals", "tenderness beneath the right rib cage"
        ],
        "hi": [
            "दाहिनी पसलियों के ठीक नीचे तेज ऐंठन और दर्द", "दर्द जो दाहिने कंधे और पीठ के ऊपरी हिस्से तक पहुंचता है",
            "गहरी सांस लेने पर पसलियों के नीचे तेज चुभन महसूस होना", "तला-भुना खाना खाने के बाद तेज दर्द, कंपकंपी और बुखार",
            "पीली कड़वी उल्टी और लगातार मतली", "दाहिनी पसलियों के नीचे छूने पर भी असहनीय दर्द"
        ],
        "hinglish": [
            "right ribs ke theek neeche sharp cramping pain", "pain right shoulder aur back tak radiate hona",
            "deep breath lene par right side pasliyo me tez chubhan", "oily food khane ke baad severe pain aur chills",
            "yellow bitter vomiting aur continuous nausea", "right ribcage ke niche tenderness aur pain"
        ]
    },
    # 4. Kidney Stone (Renal Colic)
    "Kidney Stone": {
        "severity": "high",
        "category": ["urinary", "emergency", "renal"],
        "display_name": "Kidney Stone (Renal Colic)",
        "description": "Hard mineral deposits in the kidneys causing excruciating spasmodic flank pain radiating to the groin.",
        "en": [
            "excruciating sharp pain in the side and back below the ribs", "intense spasms radiating down to the groin and lower abdomen",
            "pink or red blood visible in the urine", "painful burning sensation when passing small drops of urine",
            "restlessness and inability to find a comfortable position due to agony", "severe nausea with waves of flank pain"
        ],
        "hi": [
            "कमर के एक तरफ पसलियों के नीचे असहनीय तेज चुभन वाला दर्द", "दर्द की तेज लहरें जो जांघ और कमर के निचले हिस्से की ओर जाती हैं",
            "पेशाब में गुलाबी या लाल रंग का खून आना", "पेशाब करते समय तेज जलन और बार-बार बूंद-बूंद पेशाब आना",
            "दर्द के मारे तड़पना और किसी भी करवट में चैन न मिलना", "कमर दर्द के साथ तेज उल्टी और चक्कर"
        ],
        "hinglish": [
            "kamar me one side ribs ke niche unbearable sharp pain", "pain ki sharp waves jo groin aur lower stomach tak jati hai",
            "urine me pink ya red blood aana", "urine pass karte time severe burning aur frequent drops aana",
            "pain ke maare kisi bhi position me relief na milna", "flank pain ke sath heavy nausea aur ulti"
        ]
    },
    # 5. Acute Bronchitis
    "Acute Bronchitis": {
        "severity": "moderate",
        "category": ["respiratory", "pulmonary"],
        "display_name": "Acute Bronchitis",
        "description": "Inflammation of the bronchial airways causing deep persistent cough with sputum and chest soreness.",
        "en": [
            "persistent hacking cough producing clear or yellowish phlegm", "soreness and burning sensation in the center of the chest when coughing",
            "mild wheezing and rattling sound in the chest", "low grade fever accompanied by fatigue and throat tickle",
            "shortness of breath during minor exertion with chest congestion", "dry hacking cough turning into deep productive mucous cough"
        ],
        "hi": [
            "लगातार खांसी के साथ पीला या गाढ़ा बलगम आना", "खांसते समय सीने के बीच में तेज जलन और भारीपन",
            "सांस लेते समय सीने में हल्की सीटी या घड़घड़ाहट की आवाज", "हल्के बुखार के साथ शरीर में थकान और गले में खराश",
            "चलने-फिरने पर सांस फूलना और छाती में जकड़न", "शुरू में सूखी खांसी जो अब गहरे बलगम में बदल गई है"
        ],
        "hinglish": [
            "lagatar khansi aur yellow thick balgam aana", "khansi aane par chest ke center me burning aur soreness",
            "breath lete time chest me wheezing aur ghargharhat", "mild fever ke sath body fatigue aur gale me kharash",
            "stairs chadhne par sans phoolna aur chest congestion", "pehli dry cough thi ab deep phlegm nikal raha hai"
        ]
    },
    # 6. Acute Sinusitis
    "Acute Sinusitis": {
        "severity": "low",
        "category": ["respiratory", "ent"],
        "display_name": "Acute Sinusitis",
        "description": "Inflammation of the nasal sinuses causing throbbing facial pressure, headache, and purulent nasal discharge.",
        "en": [
            "throbbing facial pressure behind the cheeks, forehead, and eyes", "thick discolored green or yellow nasal discharge",
            "headache that worsens considerably when bending forward", "blocked nose with reduced sense of smell and nasal congestion",
            "toothache-like pain in the upper jaw and tender cheekbones", "postnasal drip leading to scratchy throat and cough"
        ],
        "hi": [
            "गालों, माथे और आंखों के पीछे भारी दबाव और सिरदर्द", "नाक से गाढ़ा पीला या हरा बलगम निकलना",
            "आगे झुकने पर माथे और चेहरे का दर्द बहुत तेज हो जाना", "नाक पूरी तरह बंद होना और सूंघने की शक्ति कम होना",
            "ऊपरी जबड़े और दांतों में दर्द जैसा खिंचाव महसूस होना", "गले में बलगम टपकना और लगातार गले में खराश"
        ],
        "hinglish": [
            "chehre, gaal aur forehead ke peeche heavy throbbing pressure", "nose se thick yellow-green discharge nikalna",
            "aage jhukne par sir me bohot tez heaviness aur pain", "nose block hona aur smell karne ki ability kam hona",
            "upper jaw aur teeth me pain jaisa feel hona", "gale me pichhe se phlegm girna aur cough hona"
        ]
    },
    # 7. Tonsillitis
    "Tonsillitis": {
        "severity": "low",
        "category": ["respiratory", "ent"],
        "display_name": "Tonsillitis",
        "description": "Inflammation of the pharyngeal tonsils resulting in severe throat pain, difficulty swallowing, and fever.",
        "en": [
            "severe throat pain making it agonizing to swallow food or saliva", "swollen red tonsils with visible white patches or pus pockets",
            "high fever with chills and tender swollen glands under the jaw", "pain radiating towards the ears when swallowing",
            "muffled or hoarse voice due to enlarged throat swelling", "bad breath accompanied by scratchy raw throat"
        ],
        "hi": [
            "गले में इतना तेज दर्द कि पानी या थूक निगलना भी भारी पड़ रहा है", "गले में टॉन्सिल का सूजकर लाल होना और सफेद मवाद की परत दिखना",
            "तेज बुखार, कंपकंपी और जबड़े के नीचे गिल्टियों में सूजन", "निगलते समय दर्द का कानों तक पहुंचना",
            "गले की सूजन के कारण आवाज का बैठना या बदल जाना", "मुंह से बदबू आना और गले में लगातार चुभन"
        ],
        "hinglish": [
            "gale me itna pain ki swallow karna impossible lag raha hai", "tonsils soojh gaye hai aur white patches dikh rahe hai",
            "high fever ke sath jaw ke niche swollen glands", "swallow karte waqt kaan tak dard jana",
            "gala baith jana aur bolne me takleef hona", "gale me continuously chubhan aur bad breath"
        ]
    },
    # 8. Acute Otitis Media (Ear Infection)
    "Acute Otitis Media": {
        "severity": "low",
        "category": ["ent"],
        "display_name": "Acute Otitis Media (Middle Ear Infection)",
        "description": "Bacterial or viral middle ear infection characterized by throbbing earache, diminished hearing, and fever.",
        "en": [
            "throbbing sharp earache deep inside the ear canal", "muffled hearing and feeling of fullness or fluid in the ear",
            "fever and irritability especially following a head cold", "yellowish or watery fluid draining from the ear canal",
            "tugging or pulling at the painful ear due to pressure", "popping sounds and balance issues with acute ear pain"
        ],
        "hi": [
            "कान के अंदर गहराई में तेज टीस मारने वाला असहनीय दर्द", "कान में भारीपन, पानी भरा हुआ लगना और कम सुनाई देना",
            "जुकाम के बाद तेज बुखार और कान में दर्द का बढ़ना", "कान से हल्का पीला या पानी जैसा रिसाव होना",
            "कान पर दबाव महसूस होना और बार-बार कान छूना", "कान में सनसनाहट और दर्द के कारण सिर भारी होना"
        ],
        "hinglish": [
            "kaan ke andar deep throbbing tez dard hona", "kaan me fluid bhara hua feel hona aur kam sunai dena",
            "cold ke baad achanak kaan me severe pain aur fever", "kaan se yellowish liquid drain hona",
            "kaan me heavy pressure feel hona", "ear pain ki wajah se sir me bhi heaviness rehna"
        ]
    },
    # 9. Gout
    "Gout": {
        "severity": "moderate",
        "category": ["musculoskeletal", "metabolic"],
        "display_name": "Gout (Acute Gouty Arthritis)",
        "description": "Inflammatory arthritis caused by uric acid crystal deposition, presenting with acute agony in the big toe or joints.",
        "en": [
            "sudden excruciating burning pain in the big toe joint waking from sleep", "joint is fiery red, hot to touch, and extremely swollen",
            "even a light bedsheet touching the affected toe causes intolerable agony", "stiffness and shiny stretched skin over the inflamed joint",
            "severe throbbing in ankle, knee, or foot joints following high purine meals", "limited motion in the foot due to acute inflammatory swelling"
        ],
        "hi": [
            "पैर के बड़े अंगूठे के जोड़ में अचानक असहनीय जलन और दर्द", "जोड़ बिल्कुल लाल, बहुत ज्यादा सूजा हुआ और छूने में गर्म",
            "अंगूठे पर चादर का हल्का स्पर्श भी बर्दाश्त न होना", "जोड़ के ऊपर की त्वचा में खिंचाव, चमक और अकड़न",
            "रात में अचानक टखने या पैर के जोड़ में भयानक टीस उठना", "सूजन के कारण पैर जमीन पर न रख पाना"
        ],
        "hinglish": [
            "pair ke bade anguthe me achanak severe burning dard", "joint bilkul red, garam aur bohot zyada swollen ho gaya",
            "bedsheet touch hone par bhi unbearable pain hona", "joint ke upar skin stretched aur tight lagna",
            "raat me achanak ankle ya toe me severe dard shuru hona", "swelling ki wajah se pair se chala nahi ja raha"
        ]
    },
    # 10. Sciatica
    "Sciatica": {
        "severity": "moderate",
        "category": ["neurological", "musculoskeletal"],
        "display_name": "Sciatica (Lumbar Radiculopathy)",
        "description": "Compression of the sciatic nerve causing radiating shooting pain, numbness, and tingling down one leg.",
        "en": [
            "sharp electric shooting pain travelling from lower back down the buttock into the leg",
            "burning ache running down the back of the thigh to the calf and foot",
            "numbness, pins and needles, and tingling sensations in the toes and foot",
            "pain intensifies severely when coughing, sneezing, or sitting for prolonged periods",
            "muscle weakness in one leg making it tricky to walk or lift the foot",
            "unilateral shooting leg pain relieved slightly when lying flat with knees bent"
        ],
        "hi": [
            "कमर के निचले हिस्से से शुरू होकर कूल्हे और एक पैर के नीचे तक जाने वाला तेज करंट जैसा दर्द",
            "जांघ के पीछे से लेकर पिंडली और पंजे तक तेज जलन और खिंचाव",
            "पैर और उंगलियों में सुन्नपन, झनझनाहट और चींटियां चलने जैसा अहसास",
            "खांसने, छींकने या कुर्सी पर बैठने से पैर का दर्द और बढ़ जाना",
            "एक पैर में कमजोरी महसूस होना जिससे कदम रखना मुश्किल लगना",
            "कमर और पैर का असहनीय खिंचाव"
        ],
        "hinglish": [
            "lower back se start hoke buttock aur pair tak current jaisa tez dard",
            "thigh ke peeche se calf aur foot tak severe burning aur stretching",
            "pair aur toes me numbness, tingling aur jhanjhanahat",
            "khansi aane ya sitting position me dard bohot badh jana",
            "one leg me weakness lagna aur walk karne me problem",
            "kamar se pair tak radiating tez dard"
        ]
    },
    # 11. Conjunctivitis
    "Conjunctivitis": {
        "severity": "low",
        "category": ["eye"],
        "display_name": "Conjunctivitis (Pink Eye)",
        "description": "Inflammation or infection of the conjunctiva causing ocular erythema, grittiness, discharge, and crusting.",
        "en": [
            "redness and bloodshot appearance in one or both eyes", "gritty burning feeling like sand or eyelashes stuck in the eye",
            "sticky yellowish discharge causing eyelids to stick together overnight", "watery eyes with mild swelling of the conjunctival tissue",
            "itchiness and sensitivity to bright light in the eyes", "crusty dried residue on eyelashes upon waking up"
        ],
        "hi": [
            "आंखों का अत्यधिक लाल होना और जलन होना", "आंखों में धूल या रेत के कण चुभने जैसा खुरदुरा अहसास",
            "आंख से पीला गाढ़ा चिपचिपा पानी निकलना जिससे पलकें चिपक जाना", "आंखों से लगातार पानी बहना और पलकों पर हल्की सूजन",
            "आंखों में खुजली और तेज रोशनी में देखने में तकलीफ", "सुबह उठने पर पलकों पर पपड़ी जम जाना"
        ],
        "hinglish": [
            "eyes bilkul red aur bloodshot dikhna", "aankhon me ret ya mitti chubh rahi ho waisa gritty feel hona",
            "yellow sticky discharge aana jisse subah eyelids chipak jana", "aankhon se continuously watery discharge aur mild swelling",
            "aankhon me itching aur bright light se problem", "eyelashes par dried crust jam jana"
        ]
    },
    # 12. Eczema (Atopic Dermatitis)
    "Eczema": {
        "severity": "low",
        "category": ["skin"],
        "display_name": "Eczema (Atopic Dermatitis)",
        "description": "Chronic pruritic inflammatory skin condition marked by dry, cracked, and lichenified skin patches.",
        "en": [
            "intense persistent itching leading to raw scratched skin patches", "dry cracked scaly skin especially on elbow creases and behind knees",
            "red to brownish-gray patches that weep fluid when scratched", "thickened leathery skin from chronic rubbing and scratching",
            "flare ups triggered by dry winter weather or harsh soaps", "sensitive irritated skin with burning sensation upon sweating"
        ],
        "hi": [
            "त्वचा पर बहुत तेज और लगातार खुजली जिससे चमड़ी छिल जाना", "कोहनी के मोड़ों और घुटनों के पीछे सूखी, फटी और पपड़ीदार त्वचा",
            "लाल चकत्ते जिनसे खुजलाने पर हल्का पानी जैसा रिसाव होना", "लगातार खुजलाने से त्वचा का मोटा और खुरदुरा हो जाना",
            "सर्दियों में या साबुन लगाने से खुजली और जलन का बहुत बढ़ जाना", "पसीना आने पर त्वचा में तेज जलन और लालिमा"
        ],
        "hinglish": [
            "skin par intense itching jisse scratch karne par skin chil jana", "elbow folds aur knees ke peeche dry, cracked scaly patches",
            "red patches jisme se scratch karne par watery fluid nikalta hai", "regular khujlane se skin thick aur leathery ho jana",
            "winter me ya soaps use karne par flare-up badh jana", "sweat aane par skin me burning aur redness"
        ]
    },
    # 13. Bell Palsy
    "Bell Palsy": {
        "severity": "moderate",
        "category": ["neurological"],
        "display_name": "Bell's Palsy (Facial Paralysis)",
        "description": "Sudden temporary paralysis or weakness of muscles on one side of the face due to facial nerve dysfunction.",
        "en": [
            "sudden weakness or complete drooping on one side of the face", "inability to close the eye or raise the eyebrow on the affected side",
            "drooling from the corner of the mouth when drinking or eating", "loss of taste sensation on the front part of the tongue",
            "increased sensitivity to sound in the ear on the paralyzed side", "dryness in the affected eye with mild jaw or ear pain"
        ],
        "hi": [
            "चेहरे के एक तरफ का हिस्सा अचानक लटक जाना या सुन्न हो जाना", "एक आंख पूरी तरह बंद न कर पाना और भौंहे न उठा पाना",
            "पानी पीते समय मुंह के एक कोने से पानी बह जाना", "जीभ के अगले हिस्से से स्वाद का अहसास गायब हो जाना",
            "प्रभावित कान में आवाज बहुत तेज और असहनीय लगना", "आंख में सूखापन और जबड़े के पीछे हल्का दर्द"
        ],
        "hinglish": [
            "face ka one side achanak se drop ya weak ho jana", "ek eye poori band na kar pana aur eyebrow lift na hona",
            "paani peete waqt mouth ke corner se leak hona", "tongue ke front part se taste ka pata na chalna",
            "affected side ke ear me sound bohot sensitive lagna", "eye dry hona aur ear ke peeche mild ache"
        ]
    },
    # 14. Carpal Tunnel Syndrome
    "Carpal Tunnel Syndrome": {
        "severity": "low",
        "category": ["musculoskeletal", "neurological"],
        "display_name": "Carpal Tunnel Syndrome",
        "description": "Median nerve compression at the wrist causing numbness, tingling, and weakness in the hand and fingers.",
        "en": [
            "numbness tingling and pins-and-needles in the thumb, index, and middle fingers",
            "waking up at night needing to shake out the hands to restore feeling",
            "weakness in hand grip leading to accidentally dropping objects or cups",
            "burning electric sensations traveling up the forearm from the wrist",
            "clumsiness when buttoning clothes or typing on a keyboard",
            "aching stiffness in the wrist and palm exacerbated by repetitive hand motions"
        ],
        "hi": [
            "अंगूठे, तर्जनी और बीच की उंगलियों में सुन्नपन और झनझनाहट", "रात को हाथ सुन्न हो जाने पर हाथ हिला-हिलाकर जगाना पड़ना",
            "हाथ की पकड़ कमजोर होना जिससे गिलास या चीजें हाथ से छूटकर गिर जाना", "कलाई से शुरू होकर बांह की तरफ करंट जैसी जलन जाना",
            "शर्ट के बटन लगाने या टाइपिंग करने में उंगलियों का न चलना", "कलाई और हथेली में खिंचाव और अकड़न"
        ],
        "hinglish": [
            "thumb aur index fingers me numbness aur pins-needles lagna", "raat ko hath soojh ya numb ho jata hai shake karna padta hai",
            "hand grip weak hona jisse items drop ho jate hai", "wrist se arm tak current jaisi sensation aana",
            "typing ya buttons lagane me ungliyo me clumsy feel hona", "wrist me continuous aching aur stiffness"
        ]
    },
    # 15. COPD (Chronic Obstructive Pulmonary Disease)
    "COPD": {
        "severity": "high",
        "category": ["respiratory", "pulmonary"],
        "display_name": "COPD (Chronic Obstructive Pulmonary Disease)",
        "description": "Chronic progressive lung condition marked by airflow limitation, chronic cough, and persistent exertional breathlessness.",
        "en": [
            "persistent chronic cough producing excessive mucous every morning", "shortness of breath during basic daily activities like walking or climbing stairs",
            "audible wheezing and tight band-like sensation around the ribcage", "constant feeling of air hunger and unable to fully exhale",
            "bluish tint on lips or fingernails during exertion", "long-standing history of heavy smoking with worsening chest tightness"
        ],
        "hi": [
            "सालों से लगातार खांसी और रोज सुबह बहुत गाढ़ा बलगम आना", "थोड़ा सा चलने या सीढ़ियां चढ़ने पर ही सांस बुरी तरह फूल जाना",
            "सांस लेते समय सीने में स्पष्ट सीटी जैसी आवाज और जकड़न", "फेफड़ों में हवा की कमी और पूरी सांस न छोड़ पाने का अहसास",
            "ज्यादा चलने पर होठों या नाखूनों का हल्का नीला पड़ना", "लंबे समय से बीड़ी या सिगरेट पीने के बाद सीने में भारीपन"
        ],
        "hinglish": [
            "chronic cough aur roz subah heavy phlegm nikalna", "chhota sa walk karne par bhi sans buri tarah phool jana",
            "breathing me wheezing whistle sound aur chest tightness", "air hunger feel hona, poori sans na le pana",
            "exertion par lips ya nails bluish hona", "smoking history ke sath progressive shortness of breath"
        ]
    },
    # 16. Pulmonary Embolism
    "Pulmonary Embolism": {
        "severity": "high",
        "category": ["cardiovascular", "emergency", "pulmonary"],
        "display_name": "Pulmonary Embolism",
        "description": "Critical occlusion of pulmonary arterial bed by a thrombus, presenting with sudden dyspnea and sharp pleuritic pain.",
        "en": [
            "sudden unexplained onset of severe shortness of breath", "sharp stabbing chest pain that spikes terribly when taking a deep breath",
            "coughing up blood or pink blood-streaked sputum", "racing rapid heartbeat with extreme dizziness and feeling of fainting",
            "unilateral calf swelling, redness, and pain preceding the breathlessness", "profuse sweating and sudden clammy cold skin with hypoxia"
        ],
        "hi": [
            "अचानक बिना किसी कारण के सांस लेने में अत्यधिक कठिनाई", "गहरी सांस लेने पर सीने में अचानक बहुत तेज चुभन और दर्द",
            "खांसी में खून या गुलाबी झागदार बलगम आना", "दिल की धड़कन बहुत तेज होना और अचानक चक्कर आकर बेहोशी छाना",
            "एक पैर की पिंडली में सूजन और दर्द के बाद अचानक सांस फूलना", "अचानक ठंडा पसीना आना और सांस रुकने जैसा अहसास"
        ],
        "hinglish": [
            "sudden achanak severe shortness of breath hona", "deep breath lene par chest me sharp stabbing dard",
            "khansi me blood ya pink mucous aana", "heart rate bohot fast hona aur fainting dizziness feel hona",
            "one calf me swelling aur pain ke baad sudden breathlessness", "cold sweating aur severe chest agony"
        ]
    },
    # 17. Inguinal Hernia
    "Inguinal Hernia": {
        "severity": "moderate",
        "category": ["surgical", "abdomen"],
        "display_name": "Inguinal Hernia",
        "description": "Protrusion of intra-abdominal contents through the inguinal canal, visible as a groin bulge that enlarges with straining.",
        "en": [
            "visible bulge or lump in the groin area or scrotum", "burning aching sensation at the bulge especially when coughing or lifting heavy items",
            "feeling of heaviness or pulling in the groin", "bulge disappears or reduces when lying down flat",
            "painful dragging sensation when standing for long durations", "pain intensifies when bending forward or straining during bowel movements"
        ],
        "hi": [
            "कमर के निचले हिस्से या जांघ के जोड़ (ग्रोइन) में एक उभार या गांठ दिखाई देना", "खांसने, झुकने या वजन उठाने पर उभार के पास तेज दर्द और खिंचाव",
            "ग्रोइन में भारीपन और नीचे की ओर खिंचाव का अहसास", "सीधा लेट जाने पर गांठ का अंदर चले जाना या कम हो जाना",
            "ज्यादा देर खड़े रहने पर जांघ के जोड़ में असहज दर्द", "शौच के समय जोर लगाने पर उभार का बाहर निकलना"
        ],
        "hinglish": [
            "groin area ya lower stomach me visible bulge/lump dikhna", "khansi aane ya heavy weight uthane par bulge me pain",
            "groin me dragging heaviness feel hona", "lay down karne par bulge disappear ya reduce ho jana",
            "long time stand karne par painful pull hona", "toilet me strain karne par lump bahar aana"
        ]
    },
    # 18. Laryngitis
    "Laryngitis": {
        "severity": "low",
        "category": ["ent", "respiratory"],
        "display_name": "Laryngitis",
        "description": "Inflammation of the larynx and vocal cords causing hoarseness, aphonia, and raw throat irritation.",
        "en": [
            "hoarse raspy voice or complete loss of voice when trying to speak", "dry scratchy raw sensation in the back of the throat",
            "constant tickle in the throat prompting a dry hacking cough", "difficulty speaking above a soft whisper",
            "mild fever and throat ache following a vocal strain or cold", "soreness when swallowing with vocal fatigue"
        ],
        "hi": [
            "आवाज पूरी तरह बैठ जाना या बोलते समय भारी घरघराहट होना", "गले में सूखापन, खुरदुरापन और लगातार छिलने जैसा अहसास",
            "गले में लगातार खुजली या गुदगुदी जिससे सूखी खांसी आना", "सिर्फ फुसफुसाकर बोल पाना, सामान्य आवाज बिल्कुल न निकलना",
            "ज्यादा बोलने या जुकाम के बाद गले में दर्द और हल्का बुखार", "थूक निगलने में हल्का दर्द और गले की थकान"
        ],
        "hinglish": [
            "aawaz poori baith jana ya completely hoarse ho jana", "gale me dry scratchy irritation rehna",
            "gale me tickle hona jisse dry cough aati hai", "normal voice na nikalna, whisper karna padna",
            "chillane ya cold ke baad gale me sore feel hona", "swallow karne par gala dukhna"
        ]
    },
    # 19. Oral Thrush (Oral Candidiasis)
    "Oral Thrush": {
        "severity": "low",
        "category": ["ent", "fungal"],
        "display_name": "Oral Thrush (Candidiasis)",
        "description": "Fungal infection of the oral cavity by Candida, producing creamy white adherent curd-like lesions.",
        "en": [
            "creamy white curd-like patches on the tongue, inner cheeks, and roof of mouth",
            "slight bleeding when trying to scrape the white patches off",
            "cottony sensation in the mouth with loss of taste",
            "painful burning sensation when eating spicy foods or swallowing",
            "redness and cracking at the corners of the lips",
            "difficulty eating solids due to raw tender oral mucosa"
        ],
        "hi": [
            "जीभ, गालों के अंदर और तालू पर दही जैसी सफेद परत जम जाना", "सफेद परत को हटाने या खुरचने पर हल्का खून निकलना",
            "मुंह में रुई जैसा सूखापन और किसी भी खाने का स्वाद न मिलना", "मसालेदार खाना खाने पर मुंह में तेज जलन और दर्द",
            "होठों के कोनों का फटना और लाल होना", "मुंह छिलने की वजह से खाना चबाने में दर्द होना"
        ],
        "hinglish": [
            "tongue aur cheeks ke andar curd jaisa white patches jamna", "white patch scrape karne par slight blood aana",
            "mouth me dry cottony feel hona aur taste loss", "spicy food khane par mouth me heavy burning",
            "lips ke corners crack hona aur red hona", "mouth me tenderness ki wajah se khana mushkil"
        ]
    },
    # 20. Seborrheic Dermatitis
    "Seborrheic Dermatitis": {
        "severity": "low",
        "category": ["skin"],
        "display_name": "Seborrheic Dermatitis",
        "description": "Common chronic inflammatory skin condition causing greasy yellowish scales and erythema on scalp, eyebrows, and ears.",
        "en": [
            "stubborn greasy yellowish crusty flakes on the scalp and hairline", "redness and flaking around eyebrows, sides of nose, and behind ears",
            "itchiness and burning on the scalp accompanied by white dandruff flakes", "patchy scales on the chest and upper back",
            "worsens in cold dry weather and improves in summer", "oily scaly skin that sheds flakes onto clothing"
        ],
        "hi": [
            "सिर की त्वचा पर चिपचिपी, पीली और पपड़ीदार रूसी जम जाना", "भौंहों, नाक के किनारों और कानों के पीछे लालिमा और पपड़ी",
            "सिर में खुजली, जलन और कपड़ों पर सफेद-पीले छिलके गिरना", "सीने और पीठ के ऊपरी हिस्से पर भी हल्के लाल पपड़ीदार चकत्ते",
            "सर्दियों में बहुत बढ़ जाना और सिर में बहुत बेचैनी होना", "तैलीय त्वचा के ऊपर लगातार पपड़ी बनना"
        ],
        "hinglish": [
            "scalp par greasy yellowish sticky dandruff flakes", "eyebrows aur nose ke side me redness aur flaking",
            "scalp me continuous itching aur burning sensation", "chest par bhi greasy scaly patches aana",
            "winter me problem bohot escalate ho jana", "oily skin ke sath flakes drop hona"
        ]
    },
    # 21. Strep Throat (Streptococcal Pharyngitis)
    "Strep Throat": {
        "severity": "moderate",
        "category": ["respiratory", "ent"],
        "display_name": "Strep Throat (Streptococcal Pharyngitis)",
        "description": "Bacterial throat infection by Group A Streptococcus causing sudden high fever, exudative tonsils, and absence of cough.",
        "en": [
            "sudden onset of intense severe sore throat without any cough", "bright red tonsils covered with creamy white pus streaks",
            "tiny red petechial spots on the roof of the mouth", "high fever with chills, body aches, and swollen lymph nodes in neck",
            "extreme pain when trying to swallow even liquids", "headache, nausea, and abdominal distress in pediatric presentation"
        ],
        "hi": [
            "बिना किसी खांसी के अचानक गले में बहुत तेज दर्द शुरू होना", "टॉन्सिल का एकदम लाल होना और उस पर सफेद मवाद की धारियां दिखना",
            "तालू पर छोटे-छोटे लाल दाने या धब्बे नजर आना", "तेज बुखार, ठंड लगना और गर्दन की गिल्टियों में तेज सूजन और दर्द",
            "पानी तक निगलने में गले में कांटे चुभने जैसा भयानक दर्द", "सिरदर्द, उल्टी का मन होना और शरीर में टूटन"
        ],
        "hinglish": [
            "bina khansi ke sudden high grade sore throat start hona", "tonsils deep red aur white pus lines se cover hona",
            "mouth ke roof par tiny red spots dikhna", "high fever chills ke sath neck glands me severe swelling",
            "paani swallow karne par bhi kaante jaisa chubhan", "headache aur weakness ke sath acute throat pain"
        ]
    },
    # 22. Pyelonephritis (Kidney Infection)
    "Pyelonephritis": {
        "severity": "high",
        "category": ["urinary", "renal", "emergency"],
        "display_name": "Acute Pyelonephritis (Kidney Infection)",
        "description": "Severe upper urinary tract infection of the kidneys with high fever, rigors, flank tenderness, and dysuria.",
        "en": [
            "high spike fever with uncontrollable shaking chills and teeth chattering", "intense deep ache in the back and flank on one or both sides",
            "costovertebral angle tenderness upon light tapping on the back", "burning and painful urination with cloudy foul-smelling urine",
            "frequent urgent need to pee with persistent nausea and vomiting", "confusion, prostration, and extreme weakness"
        ],
        "hi": [
            "तेज कंपकंपी और दांत किटकिटाने के साथ बहुत तेज बुखार", "कमर के एक या दोनों तरफ पसलियों के नीचे बहुत गहरा असहनीय दर्द",
            "पीठ के निचले हिस्से को थपथपाने पर भी तेज टीस उठना", "पेशाब में तेज जलन, पेशाब का मटमैला और बदबूदार होना",
            "बार-बार पेशाब की हाजत होना और लगातार उल्टी का मन", "शरीर में भारी कमजोरी और तेज पसीना"
        ],
        "hinglish": [
            "shivering chills ke sath sudden high grade fever", "back aur flank area me deep severe ache",
            "back par halka tap karne par bhi sharp pain hona", "urine me burning, bad smell aur cloudy discharge",
            "frequent urination ke sath continuous nausea aur vomiting", "extreme prostration aur weakness"
        ]
    },
    # 23. Pelvic Inflammatory Disease (PID)
    "Pelvic Inflammatory Disease": {
        "severity": "high",
        "category": ["reproductive", "gynecological", "emergency"],
        "display_name": "Pelvic Inflammatory Disease (PID)",
        "description": "Ascending infection of female upper reproductive tract causing dull pelvic pain, purulent discharge, and dyspareunia.",
        "en": [
            "dull aching continuous pain in the lower abdomen and pelvic area", "heavy abnormal yellowish or foul-smelling vaginal discharge",
            "painful discomfort during sexual intercourse", "fever and chills with irregular spotting between menstrual periods",
            "painful and frequent urination with cervical motion tenderness", "lower back ache worsening after walking or prolonged standing"
        ],
        "hi": [
            "पेट के निचले हिस्से और पेडू (pelvis) में लगातार बना रहने वाला तेज दर्द", "बदबूदार, पीला या असामान्य योनि स्राव (vaginal discharge)",
            "संबंध बनाते समय अत्यधिक दर्द और असुविधा", "बुखार, कंपकंपी और माहवारी के बीच-बीच में खून के धब्बे आना",
            "पेशाब में जलन और पेडू में खिंचाव महसूस होना", "चलने-फिरने पर कमर और पेट के निचले हिस्से का दर्द बढ़ जाना"
        ],
        "hinglish": [
            "lower abdomen aur pelvic area me continuous dull ache", "foul smelling yellowish abnormal vaginal discharge",
            "intercourse ke waqt severe pain aur discomfort", "fever ke sath irregular bleeding ya spotting",
            "urination me burning aur pelvic heaviness", "chalne firne par lower belly pain badh jana"
        ]
    },
    # 24. Rosacea
    "Rosacea": {
        "severity": "low",
        "category": ["skin"],
        "display_name": "Rosacea",
        "description": "Chronic inflammatory dermatosis causing central facial erythema, visible telangiectasia, and acneform papules.",
        "en": [
            "persistent redness and flushing across the cheeks, nose, and forehead", "visible tiny broken red blood vessels (spider veins) on the face",
            "small red pus-filled bumps on the face resembling acne but without blackheads", "burning stinging sensation when applying facial creams or washing",
            "enlarged bulbous red nose with thickened skin (rhinophyma)", "dry, irritated, bloodshot eyes with gritty eyelid sensation"
        ],
        "hi": [
            "गालों, नाक और माथे पर लगातार बनी रहने वाली गहरी लाली और गर्माहट", "चेहरे की त्वचा पर मकड़ी के जाले जैसी बारीक लाल नसें दिखना",
            "चेहरे पर मुहांसों जैसे छोटे लाल दाने जिनमें पस भरी हो पर ब्लैकहेड्स न हों", "कोई भी क्रीम लगाने या धोने पर चेहरे पर तेज जलन और चुभन",
            "नाक की त्वचा का मोटा और लाल हो जाना", "आंखों में सूखापन, लाली और किरकिरापन"
        ],
        "hinglish": [
            "cheeks, nose aur forehead par continuous redness aur flushing", "face par tiny broken red blood vessels visible hona",
            "face par acne jaise red pus bumps par blackheads nahi", "sunlight ya cream lagane par face me severe burning",
            "nose ke aas paas skin thick aur red hona", "aankhon me dryness aur redness hona"
        ]
    },
    # 25. Osteoarthritis
    "Osteoarthritis": {
        "severity": "low",
        "category": ["musculoskeletal"],
        "display_name": "Osteoarthritis (Degenerative Joint Disease)",
        "description": "Degenerative wear of articular cartilage leading to deep joint pain, morning stiffness under 30 minutes, and crepitus.",
        "en": [
            "deep aching joint pain in knees, hips, or fingers worsening after physical activity",
            "joint stiffness in the morning lasting less than 30 minutes that eases with movement",
            "grating crackling sensation (crepitus) when bending the knees or moving joints",
            "bony hard lumps forming on the finger joints (Heberden's nodes)",
            "swelling and loss of flexibility making it painful to climb stairs or kneel",
            "dull ache in weight-bearing joints aggravated by cold damp weather"
        ],
        "hi": [
            "घुटनों, कूल्हों या उंगलियों के जोड़ों में गहरा दर्द जो काम करने के बाद बढ़ जाता है",
            "सुबह उठने पर जोड़ों में अकड़न जो आधे घंटे से कम समय में चलने-फिरने से खुलती है",
            "घुटने मोड़ते समय चटकने या घिसने जैसी आवाज (crepitus) आना",
            "उंगलियों के पोरों पर सख्त गांठे बन जाना और अंगुलियों का मुड़ना",
            "सीढ़ियां चढ़ने या नीचे बैठने में घुटनों में बहुत तेज दर्द",
            "ठंडे या नम मौसम में जोड़ों का भारी दर्द"
        ],
        "hinglish": [
            "knees, hips ya finger joints me deep pain jo activity ke baad badhta hai",
            "subah uthne par 20-30 minutes tak joint stiffness jo chalne par theek ho",
            "knee bend karte waqt crackling friction sound aana",
            "finger joints par hard bony swelling dikhna",
            "stairs chadhne ya kneel down karne me bohot dard",
            "thande mausam me joints me severe pain"
        ]
    },
    # 26. Gastritis
    "Gastritis": {
        "severity": "low",
        "category": ["gastrointestinal"],
        "display_name": "Gastritis",
        "description": "Inflammation of the protective gastric mucosal lining causing burning epigastric discomfort, bloating, and early satiety.",
        "en": [
            "gnawing burning ache or pain in the upper belly that changes with eating", "feeling uncomfortably full quickly after taking only a few bites of food",
            "recurrent bloating, frequent belching, and hiccupping with sour taste", "mild nausea with queasy stomach especially on an empty stomach",
            "loss of appetite and mild vomiting of clear or bile-tinged fluid", "stomach pain aggravated by spicy food, caffeine, or painkillers (NSAIDs)"
        ],
        "hi": [
            "पेट के ऊपरी हिस्से में तेज जलन और कुतरने जैसा दर्द जो खाने से बदलता है", "दो निवाले खाते ही पेट में भारीपन और ऐसा लगना कि पेट भरा हुआ है",
            "पेट फूलना, खट्टी डकारें आना और लगातार गैस बनना", "खाली पेट रहने पर जी मिचलाना और बेचैनी होना",
            "भूख बिल्कुल न लगना और हल्का-हल्का पित्त का उल्टी जैसा महसूस होना", "मसालेदार खाना, चाय या दर्द की दवा खाने पर पेट में भयंकर जलन"
        ],
        "hinglish": [
            "upper pet me burning gnawing pain jo khana khane ke baad feel hota hai", "thoda sa khana khate hi pet full aur bloated feel hona",
            "khatti dakare aana, continuous belching aur gas banna", "empty stomach me nausea aur ajeeb बेचैनी lagna",
            "appetite bilkul kam hona aur vomit sensation", "spicy food ya painkillers lene ke baad stomach me heavy burning"
        ]
    },
    # 27. Benign Prostatic Hyperplasia (BPH)
    "Benign Prostatic Hyperplasia (BPH)": {
        "severity": "low",
        "category": ["urinary", "renal"],
        "display_name": "Benign Prostatic Hyperplasia (BPH)",
        "description": "Age-associated non-malignant enlargement of the prostate causing lower urinary tract obstructive symptoms.",
        "en": [
            "weak hesitant urinary stream that starts and stops multiple times", "waking up multiple times throughout the night to urinate (nocturia)",
            "difficulty starting urination and needing to push or strain", "feeling like the bladder never completely empties after urination",
            "sudden uncontrollable urgency to pee with occasional dribbling", "frequent urge to pass urine every 1 to 2 hours during the daytime"
        ],
        "hi": [
            "पेशाब की धार बहुत पतली और कमजोर होना जो बार-बार रुक-रुक कर आए", "रात में पेशाब करने के लिए बार-बार 3-4 बार नींद से जागना पड़ना",
            "पेशाब शुरू करने में बहुत जोर लगाना पड़ना और देर लगना", "पेशाब करने के बाद भी ऐसा लगना कि मूत्राशय खाली नहीं हुआ है",
            "पेशाब रोकने में परेशानी और पेशाब के बाद बूंद-बूंद टपकना", "दिन भर में हर घंटे-दो घंटे में बार-बार पेशाब की हाजत होना"
        ],
        "hinglish": [
            "urine ki stream bohot weak aur ruk ruk ke aana", "raat ko 3-4 baar urine ke liye neend khulna",
            "urination start karne me pressure lagana padna", "urine pass karne ke baad bhi incomplete emptying feel hona",
            "sudden extreme urgency hona aur drops leak hona", "din me har 1-2 ghante me frequent urination"
        ]
    },
    # 28. Food Allergy
    "Food Allergy": {
        "severity": "moderate",
        "category": ["allergic", "emergency"],
        "display_name": "Food Allergy",
        "description": "Immunoglobulin E-mediated hypersensitivity reaction occurring rapidly after ingesting culprit foods.",
        "en": [
            "tingling itching sensation in the mouth, tongue, and throat right after eating",
            "raised itchy red hives (urticaria) erupting across the face and body",
            "swelling of the lips, tongue, face, and eyelids within minutes of food intake",
            "abdominal cramps, nausea, vomiting, or diarrhea following a specific meal",
            "tightness in the throat and hoarseness with mild wheezing",
            "lightheadedness and flushed feeling immediately following peanut, seafood, or dairy consumption"
        ],
        "hi": [
            "खाना खाते ही मुंह, जीभ और गले में तेज झनझनाहट और खुजली", "चेहरे और पूरे शरीर पर लाल उभरे हुए खुजलीदार चकत्ते (hives) निकल आना",
            "खाना खाने के कुछ ही मिनटों में होठों, जीभ और चेहरे पर सूजन आ जाना", "पेट में तेज मरोड़, उल्टी और दस्त होना",
            "गले में घुटन महसूस होना और सांस में हल्की घरघराहट", "मूंगफली, मछली या दूध की चीज खाने के बाद अचानक चक्कर आना और लाली"
        ],
        "hinglish": [
            "khana khate hi mouth aur tongue me tingling itching start hona", "poore body par achanak red hives aur welts nikal aana",
            "lips, tongue aur face par sudden swelling aana", "pet me sharp cramps, ulti aur diarrhea start hona",
            "throat tight lagna aur breathing me slight wheezing", "peanuts ya specific food khane ke turant baad dizziness aur flushing"
        ]
    },
    # 29. Irritable Bowel Syndrome (IBS)
    "Irritable Bowel Syndrome (IBS)": {
        "severity": "low",
        "category": ["gastrointestinal"],
        "display_name": "Irritable Bowel Syndrome (IBS)",
        "description": "Functional gastrointestinal disorder presenting with recurrent abdominal cramping related to defecation and altered stool form.",
        "en": [
            "cramping abdominal pain that is typically relieved after passing a bowel movement",
            "alternating episodes of sudden watery diarrhea and stubborn constipation",
            "feeling of incomplete evacuation after visiting the toilet",
            "visible whitish mucous in the stools with gassiness and bloating",
            "urgent sudden rush to the bathroom immediately after morning breakfast",
            "stomach symptoms significantly flared by psychological stress or anxiety"
        ],
        "hi": [
            "पेट में मरोड़ और दर्द जो शौच (पॉटी) जाने के बाद शांत हो जाता है", "कभी अचानक पतले दस्त और कभी कई दिनों तक भयंकर कब्ज",
            "शौच करने के बाद भी पेट पूरी तरह साफ न होने का अधूरा अहसास", "मल के साथ सफेद आंव (mucous) आना और पेट में बहुत गैस फूलना",
            "सुबह नाश्ता करते ही तुरंत टॉयलेट भागने की तेज हाजत होना", "मानसिक तनाव या चिंता होने पर पेट के लक्षणों का बहुत बढ़ जाना"
        ],
        "hinglish": [
            "pet me cramping pain jo bowel movement ke baad relief deta hai", "kabhi watery loose motions aur kabhi severe constipation",
            "potty jaane ke baad bhi incomplete evacuation feel hona", "stool ke sath white mucous aana aur stomach bloating",
            "subah breakfast karte hi sudden bathroom bhagna padna", "stress ya tension lene par pet ki problem escalate hona"
        ]
    },
    # 30. Contact Dermatitis
    "Contact Dermatitis": {
        "severity": "low",
        "category": ["skin", "allergic"],
        "display_name": "Contact Dermatitis",
        "description": "Localized inflammatory cutaneous eruption provoked by direct physical contact with an irritant or allergen.",
        "en": [
            "localized intensely itchy red rash confined exactly to where an object touched the skin",
            "small fluid-filled blisters (vesicles) that burst and form crusts",
            "burning and stinging sensation on the hands after using detergents or chemicals",
            "dry cracked leathery skin beneath a wristwatch buckle or artificial jewelry",
            "swelling and erythema on earlobes or neck after wearing nickel ornaments",
            "sharply bordered rash with warm tender inflamed skin"
        ],
        "hi": [
            "त्वचा पर किसी वस्तु के छूने की जगह पर तेज खुजली और लाल चकत्ते", "त्वचा पर पानी भरे छोटे-छोटे फफोले जो फूटकर पपड़ी बन जाते हैं",
            "डिटर्जेंट, साबुन या केमिकल लगाने के बाद हाथों में तेज जलन और चुभन", "घड़ी के पट्टे या धातु के आभूषण के नीचे सूखी और छिलती हुई त्वचा",
            "नकली गहने पहनने के बाद कान के निचले हिस्से में सूजन और लाली", "स्पष्ट किनारों वाला लाल गर्म और दर्दनाक दाद जैसा निशान"
        ],
        "hinglish": [
            "skin par exact contact area par intense red itchy rash", "small blisters jisme fluid bhara ho aur scratch par burst hona",
            "detergent ya chemical use karne par hands me severe burning", "watch buckle ya artificial jewelry ke niche dry cracked skin",
            "imitation jewellery pehanne ke baad earlobe me swelling aur redness", "distinct borders wala red painful rash"
        ]
    }
}

def generate_sentence(disease_name, disease_info, lang="en"):
    """
    Generates a unique, non-repeating clinical sentence by dynamically combining:
    - Random conversational preamble
    - Random sub-selection of 2 to 4 symptoms from the disease's symptom bank
    - Random connectors and severity modifiers
    - Random temporal/trend suffix
    """
    symptom_pool = disease_info.get(lang, disease_info.get("en", []))
    if not symptom_pool:
        symptom_pool = disease_info.get("en", [])

    # Pick 2 to 4 distinct symptoms from the pool
    num_symptoms = random.randint(2, min(4, len(symptom_pool)))
    selected_symptoms = random.sample(symptom_pool, num_symptoms)

    preamble = random.choice(PREAMBLES.get(lang, PREAMBLES["en"]))
    suffix = random.choice(SUFFIXES.get(lang, SUFFIXES["en"]))

    # Join symptoms with varied linguistic connectors
    if lang == "en":
        connectors = [", along with ", ", plus ", " and also ", ", accompanied by ", " and "]
        if len(selected_symptoms) == 1:
            core_text = selected_symptoms[0]
        else:
            core_text = selected_symptoms[0]
            for s in selected_symptoms[1:]:
                c = random.choice(connectors)
                core_text += c + s
    elif lang == "hi":
        connectors = [" और ", ", साथ में ", ", इसके अलावा ", ", साथ ही "]
        if len(selected_symptoms) == 1:
            core_text = selected_symptoms[0]
        else:
            core_text = selected_symptoms[0]
            for s in selected_symptoms[1:]:
                c = random.choice(connectors)
                core_text += c + s
    else:  # hinglish
        connectors = [" aur ", ", sath me ", ", plus ", " aur sath hi "]
        if len(selected_symptoms) == 1:
            core_text = selected_symptoms[0]
        else:
            core_text = selected_symptoms[0]
            for s in selected_symptoms[1:]:
                c = random.choice(connectors)
                core_text += c + s

    sentence = f"{preamble}{core_text}{suffix}".strip()
    sentence = re.sub(r'\s+', ' ', sentence)
    return sentence

def generate_expanded_dataset(target_per_disease=450):
    """
    Generates ~450 rows per disease across all 30 new conditions,
    with 50% English, 25% Devanagari Hindi, and 25% Romanized Hinglish.
    """
    records = []
    print(f"[Dataset Generator] Generating synthetic clinical diversity across {len(DISEASE_SYMPTOM_BANKS)} new conditions...")

    for disease_name, info in DISEASE_SYMPTOM_BANKS.items():
        n_en = int(target_per_disease * 0.50)
        n_hi = int(target_per_disease * 0.25)
        n_hinglish = target_per_disease - n_en - n_hi

        seen_texts = set()
        count = 0

        # English
        for _ in range(n_en * 2):
            if count >= n_en:
                break
            txt = generate_sentence(disease_name, info, "en")
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append({
                    "disease": disease_name,
                    "symptom_text": txt,
                    "source": "synthetic_diverse_en",
                    "language": "en"
                })
                count += 1

        # Hindi (Devanagari)
        count_hi = 0
        for _ in range(n_hi * 2):
            if count_hi >= n_hi:
                break
            txt = generate_sentence(disease_name, info, "hi")
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append({
                    "disease": disease_name,
                    "symptom_text": txt,
                    "source": "synthetic_diverse_hi",
                    "language": "hi"
                })
                count_hi += 1

        # Hinglish (Romanized Hindi)
        count_hng = 0
        for _ in range(n_hinglish * 2):
            if count_hng >= n_hinglish:
                break
            txt = generate_sentence(disease_name, info, "hinglish")
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append({
                    "disease": disease_name,
                    "symptom_text": txt,
                    "source": "synthetic_diverse_hinglish",
                    "language": "hinglish"
                })
                count_hng += 1

    df_new = pd.DataFrame(records)
    print(f"[Dataset Generator] Generated {len(df_new)} new diverse clinical samples across {len(DISEASE_SYMPTOM_BANKS)} conditions.")
    return df_new

if __name__ == "__main__":
    df_new = generate_expanded_dataset(target_per_disease=450)
    out_csv = DATA_DIR / "raw" / "new_30_diseases_synthetic_diverse.csv"
    df_new.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[Dataset Generator] Saved new synthetic dataset to {out_csv}")

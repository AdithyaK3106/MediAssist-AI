"""
MediAssist AI — Presentation Slide Deck Generator
Generates a 12-slide widescreen (16:9) PowerPoint presentation styled strictly
according to C:\\Users\\urbra\\Downloads\\DESIGN.md (Flat Design, 2D, bold solid colors,
no gradients, no heavy shadows, clean typography, geometric shapes).
Enriched with live Next.js WhatsApp frontend screenshots and empirical EDA/ML figures
strictly where required.
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ── DESIGN.md FLAT COLOR PALETTE ──────────────────────────────────────────────
COLOR_BG            = RGBColor(255, 255, 255) # Pure Flat White (#FFFFFF)
COLOR_SURFACE       = RGBColor(244, 246, 248) # Crisp Light Gray Surface (#F4F6F8)
COLOR_SURFACE_ALT   = RGBColor(238, 242, 246) # Secondary Surface (#EEF2F6)
COLOR_BORDER        = RGBColor(226, 232, 240) # 1px Clean Stroke (#E2E8F0)
COLOR_BORDER_STRONG = RGBColor(203, 213, 225) # Stronger border (#CBD5E1)

COLOR_PRIMARY       = RGBColor(26, 26, 26)    # Charcoal / Off-Black (#1A1A1A)
COLOR_SECONDARY     = RGBColor(74, 74, 74)    # Neutral Gray Body (#4A4A4A)
COLOR_MUTED         = RGBColor(115, 115, 115) # Muted Text (#737373)

COLOR_ACCENT_BLUE   = RGBColor(0, 102, 255)   # Electric Flat Blue (#0066FF)
COLOR_ACCENT_GREEN  = RGBColor(0, 168, 132)   # WhatsApp / Medical Emerald (#00A884)
COLOR_ACCENT_RED    = RGBColor(229, 57, 53)   # Emergency Red (#E53935)
COLOR_ACCENT_AMBER  = RGBColor(217, 119, 6)   # Warning Amber (#D97706)
COLOR_ACCENT_PURPLE = RGBColor(124, 58, 237)  # Specialty Purple (#7C3AED)

FONT_FAMILY = "Segoe UI"
FONT_MONO   = "Consolas"

def create_presentation():
    prs = Presentation()
    # 16:9 Widescreen aspect ratio: 13.333 x 7.5 inches
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs

def set_slide_background(slide, color=COLOR_BG):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_header(slide, category_text, title_text, category_color=COLOR_ACCENT_BLUE):
    """Adds a standardized Flat Design header block to content slides."""
    # Category Pill / Tag
    badge = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.8), Inches(0.45), Inches(3.4), Inches(0.32)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = category_color
    badge.line.fill.background()
    
    tf_b = badge.text_frame
    tf_b.word_wrap = False
    tf_b.margin_left = Inches(0.12)
    tf_b.margin_top = Inches(0.04)
    p_b = tf_b.paragraphs[0]
    p_b.text = category_text.upper()
    p_b.font.name = FONT_FAMILY
    p_b.font.size = Pt(9.5)
    p_b.font.bold = True
    p_b.font.color.rgb = RGBColor(255, 255, 255)

    # Main Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.85), Inches(11.733), Inches(0.65))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = Inches(0)
    tf_t.margin_top = Inches(0)
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.name = FONT_FAMILY
    p_t.font.size = Pt(21)
    p_t.font.bold = True
    p_t.font.color.rgb = COLOR_PRIMARY

    # Flat 1px Divider Line
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.8), Inches(1.55), Inches(11.733), Inches(0.015)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_BORDER
    line.line.fill.background()

def add_card(slide, left, top, width, height, bg_color=COLOR_SURFACE, border_color=COLOR_BORDER):
    """Adds a flat geometric rectangular card container."""
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    return card

def add_metric_box(slide, left, top, width, height, value_text, label_text, sub_text=None, val_color=COLOR_ACCENT_BLUE):
    """Draws a prominent flat metric stat box."""
    add_card(slide, left, top, width, height, bg_color=COLOR_SURFACE, border_color=COLOR_BORDER)
    
    tx_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.12), width - Inches(0.4), height - Inches(0.24))
    tf = tx_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    
    p_val = tf.paragraphs[0]
    p_val.text = value_text
    p_val.font.name = FONT_FAMILY
    p_val.font.size = Pt(24)
    p_val.font.bold = True
    p_val.font.color.rgb = val_color
    
    p_lbl = tf.add_paragraph()
    p_lbl.text = label_text
    p_lbl.font.name = FONT_FAMILY
    p_lbl.font.size = Pt(11)
    p_lbl.font.bold = True
    p_lbl.font.color.rgb = COLOR_PRIMARY
    p_lbl.space_before = Pt(3)
    
    if sub_text:
        p_sub = tf.add_paragraph()
        p_sub.text = sub_text
        p_sub.font.name = FONT_FAMILY
        p_sub.font.size = Pt(9.5)
        p_sub.font.color.rgb = COLOR_MUTED
        p_sub.space_before = Pt(2)

def add_image_card(slide, left, top, width, height, image_path, caption_title, caption_desc, border_color=COLOR_BORDER):
    """
    Renders a framed 2D flat container card embedding an image or plot
    with a clean flat caption tag and descriptive text. Strictly adheres to DESIGN.md.
    """
    # 1. Base card container
    card = add_card(slide, left, top, width, height, bg_color=COLOR_SURFACE, border_color=border_color)
    
    if not os.path.exists(image_path):
        return card

    pad = Inches(0.18)
    caption_h = Inches(0.72)
    img_avail_w = width - (pad * 2)
    img_avail_h = height - caption_h - (pad * 2.2)

    # Calculate aspect ratio
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
    
    aspect = orig_w / orig_h
    avail_aspect = img_avail_w / img_avail_h

    if aspect > avail_aspect:
        final_w = img_avail_w
        final_h = img_avail_w / aspect
    else:
        final_h = img_avail_h
        final_w = img_avail_h * aspect

    # Center horizontally and vertically within image area
    img_left = left + pad + (img_avail_w - final_w) / 2
    img_top = top + pad + (img_avail_h - final_h) / 2

    # Add Picture
    slide.shapes.add_picture(image_path, img_left, img_top, final_w, final_h)

    # 1px Flat Border around Image
    frame = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, img_left, img_top, final_w, final_h)
    frame.fill.background()
    frame.line.color.rgb = COLOR_BORDER
    frame.line.width = Pt(1)

    # Caption Box below image
    cap_top = top + height - caption_h - pad
    cap_box = slide.shapes.add_textbox(left + pad, cap_top, width - (pad * 2), caption_h)
    tf = cap_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_title = tf.paragraphs[0]
    p_title.text = caption_title.upper()
    p_title.font.name = FONT_FAMILY
    p_title.font.size = Pt(9.5)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_ACCENT_BLUE

    p_desc = tf.add_paragraph()
    p_desc.text = caption_desc
    p_desc.font.name = FONT_FAMILY
    p_desc.font.size = Pt(8.5)
    p_desc.font.color.rgb = COLOR_MUTED
    p_desc.space_before = Pt(2)
    return card

# ==============================================================================
# SLIDE BUILDERS (12 SLIDES)
# ==============================================================================

def build_slide_1(prs):
    """Slide 1: Title & Hero Slide"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)

    # Top Category Badge
    badge = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.7), Inches(3.6), Inches(0.36))
    badge.fill.solid()
    badge.fill.fore_color.rgb = COLOR_ACCENT_BLUE
    badge.line.fill.background()
    p_b = badge.text_frame.paragraphs[0]
    p_b.text = "HEALTHCARE AI & CLINICAL SAFETY"
    p_b.font.name = FONT_FAMILY
    p_b.font.size = Pt(10)
    p_b.font.bold = True
    p_b.font.color.rgb = RGBColor(255, 255, 255)

    # Hero Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(11.733), Inches(1.1))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "MediAssist AI"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    # Subtitle
    sub_box = slide.shapes.add_textbox(Inches(0.8), Inches(2.35), Inches(11.733), Inches(1.2))
    tf_s = sub_box.text_frame
    tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]
    p_s.text = (
        "A Hybrid 5-Layer Defense-in-Depth Architecture with Multi-Specialist Channels, "
        "Edge-Quantized Transformers, and Deterministic Clinical Formulations for Safety-Aware Healthcare Triage"
    )
    p_s.font.name = FONT_FAMILY
    p_s.font.size = Pt(16)
    p_s.font.color.rgb = COLOR_SECONDARY
    p_s.line_spacing = 1.25

    # 4 Flat Key Metric Hero Badges
    metrics = [
        ("66 Conditions", "Taxonomy Coverage", "Outpatient, Surgical & Endemic", COLOR_ACCENT_BLUE),
        ("117.7 ms", "CPU Inference Latency", "INT8 ONNX Runtime Edge", COLOR_ACCENT_GREEN),
        ("100.0%", "Escalation Accuracy", "Deterministic Safety Firewall", COLOR_ACCENT_RED),
        ("0.00%", "Prescribing Liability", "Strict Zero-Medication Bar", COLOR_PRIMARY)
    ]
    card_w = Inches(2.78)
    card_gap = Inches(0.2)
    card_top = Inches(4.0)
    card_h = Inches(1.6)

    for i, (val, lbl, sub, col) in enumerate(metrics):
        left = Inches(0.8) + i * (card_w + card_gap)
        add_metric_box(slide, left, card_top, card_w, card_h, val, lbl, sub, val_color=col)

    # Metadata Footer Card
    foot_card = add_card(slide, Inches(0.8), Inches(6.0), Inches(11.733), Inches(0.8), bg_color=COLOR_SURFACE_ALT, border_color=COLOR_BORDER)
    tx_f = slide.shapes.add_textbox(Inches(1.0), Inches(6.12), Inches(11.333), Inches(0.55))
    tf_f = tx_f.text_frame
    tf_f.word_wrap = True
    p_f = tf_f.paragraphs[0]
    p_f.text = (
        "Author: Adithya K | MediAssist AI Research Labs | Department of Computer Science & Engineering\n"
        "Deployment: Laptop Edge (Intel/AMD CPU + RTX 4060 GPU) | Automated Test Status: 22/22 Passing (100%)"
    )
    p_f.font.name = FONT_FAMILY
    p_f.font.size = Pt(10)
    p_f.font.color.rgb = COLOR_MUTED
    p_f.line_spacing = 1.2

def build_slide_2(prs):
    """Slide 2: The Healthcare Crisis & The Generative LLM Hazard"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "PROBLEM STATEMENT & CLINICAL RISK", "The Outpatient Triage Crisis & Critical Failure Modes of Monolithic LLMs")

    col_w = Inches(3.75)
    col_gap = Inches(0.24)
    top_y = Inches(1.8)
    h_box = Inches(5.1)

    cards_data = [
        ("The Outpatient Overload", COLOR_ACCENT_BLUE, [
            ("Primary Care Saturation: ", "Overcrowded outpatient emergency departments face severe patient backlogs, leading to catastrophic delays in high-acuity interventions."),
            ("Rural & Semi-Urban Scarcity: ", "Secondary and tertiary healthcare facilities in non-metropolitan corridors face critical doctor shortages (>1:1,500 patient ratios)."),
            ("Delayed Triage Escalation: ", "Patients often ignore subtle high-risk red-flag symptoms (e.g. unilateral numbness, silent chest pressure) until irreversible organ damage occurs.")
        ]),
        ("Monolithic LLM Failures", COLOR_ACCENT_RED, [
            ("Lethal Hallucination Risks: ", "Generalist generative LLMs (e.g. GPT-4, Llama) frequently fabricate reassuring home remedies for impending acute myocardial infarction."),
            ("Unreliable Dosage Prescribing: ", "Generative outputs recommend hazardous pediatric/adult medication dosages with zero liability or clinical pharmacokinetic verification."),
            ("Dangerous Arithmetic Calculation: ", "Statistical token generators struggle with basic clinical formulas (Centor, Holliday-Segar, MAP), producing erroneous medical calculations.")
        ]),
        ("Architectural Imperatives", COLOR_ACCENT_GREEN, [
            ("Deterministic Veto Firewall: ", "Life-threatening emergencies must halt conversational AI immediately and mandate emergency escalation (112/108 routing)."),
            ("Sub-150ms Edge Execution: ", "Triage models must operate on consumer hardware without cloud API cost, network latency, or patient privacy leakage."),
            ("Multi-Specialist Channeling: ", "Patients require normalized, dedicated agent channels (Labs, Vitals, Nutrition, Dermatology) with durable state isolation.")
        ])
    ]

    for i, (title, accent, bullets) in enumerate(cards_data):
        left = Inches(0.8) + i * (col_w + col_gap)
        add_card(slide, left, top_y, col_w, h_box)
        
        # Color bar indicator on top of card
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top_y, col_w, Inches(0.06))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = accent
        top_bar.line.fill.background()

        tx = slide.shapes.add_textbox(left + Inches(0.25), top_y + Inches(0.2), col_w - Inches(0.5), h_box - Inches(0.35))
        tf = tx.text_frame
        tf.word_wrap = True
        
        p_t = tf.paragraphs[0]
        p_t.text = title
        p_t.font.name = FONT_FAMILY
        p_t.font.size = Pt(14)
        p_t.font.bold = True
        p_t.font.color.rgb = COLOR_PRIMARY

        for b_title, b_desc in bullets:
            p_b = tf.add_paragraph()
            p_b.space_before = Pt(10)
            p_b.font.size = Pt(10)
            p_b.font.name = FONT_FAMILY
            
            run_title = p_b.add_run()
            run_title.text = "• " + b_title
            run_title.font.bold = True
            run_title.font.color.rgb = COLOR_PRIMARY

            run_desc = p_b.add_run()
            run_desc.text = b_desc
            run_desc.font.color.rgb = COLOR_SECONDARY

def build_slide_3(prs):
    """Slide 3: Hybrid 5-Layer Defense-in-Depth Architecture"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "ARCHITECTURE & METHODOLOGY", "Decoupling Conversational AI from Deterministic Safety & Clinical Math")

    col_w = Inches(3.75)
    col_gap = Inches(0.24)
    top_y = Inches(1.8)
    h_box = Inches(5.1)

    tiers = [
        ("Tier 1: Client & Quantization", COLOR_ACCENT_BLUE, [
            ("WhatsApp-Style Responsive Web: ", "Mobile-first Next.js 16 frontend with dual WhatsApp light (#EFEAE2) and dark (#111B21) themes."),
            ("SSE Word-by-Word Streaming: ", "Real-time Server-Sent Events delivering immediate perceived responsiveness (<250ms time-to-first-token)."),
            ("INT8 ONNX Runtime Edge: ", "4x post-training quantized PubMedBERT checkpoint running on standard CPU with sub-120ms latency and 105MB footprint.")
        ]),
        ("Tier 2: Safety & Context Core", COLOR_ACCENT_RED, [
            ("Layer 2 Emergency Firewall: ", "Deterministic regex and keyword pre-inference veto intercepting FAST stroke, ACS infarction, and anaphylaxis."),
            ("ACID SQLite Context Bus: ", "Session persistence (mediassist_sessions.db) preserving cross-channel vitals, demographics, and lab markers."),
            ("Layer 3.5 Consistency Validator: ", "Resolves co-occurring symptom ambiguity via anatomical category overlap and outlier penalty rules.")
        ]),
        ("Tier 3: Clinical Math & Routing", COLOR_ACCENT_GREEN, [
            ("Deterministic Clinical Math: ", "Hardcoded peer-reviewed clinical formulas: Centor (pharyngitis), Pediatric Vitals, MAP, and Holliday-Segar."),
            ("Specialty-Weighted Routing: ", "82-hospital geospatial recommender using Haversine distance and 2x specialty capability matching."),
            ("Zero-Prescription Guardrail: ", "Programmatically prohibits pharmaceutical dosage advice, restricting guidance strictly to physiological comfort.")
        ])
    ]

    for i, (title, accent, bullets) in enumerate(tiers):
        left = Inches(0.8) + i * (col_w + col_gap)
        add_card(slide, left, top_y, col_w, h_box)
        
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top_y, col_w, Inches(0.06))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = accent
        top_bar.line.fill.background()

        tx = slide.shapes.add_textbox(left + Inches(0.25), top_y + Inches(0.2), col_w - Inches(0.5), h_box - Inches(0.35))
        tf = tx.text_frame
        tf.word_wrap = True
        
        p_t = tf.paragraphs[0]
        p_t.text = title
        p_t.font.name = FONT_FAMILY
        p_t.font.size = Pt(14)
        p_t.font.bold = True
        p_t.font.color.rgb = COLOR_PRIMARY

        for b_title, b_desc in bullets:
            p_b = tf.add_paragraph()
            p_b.space_before = Pt(10)
            p_b.font.size = Pt(10)
            p_b.font.name = FONT_FAMILY
            
            run_title = p_b.add_run()
            run_title.text = "• " + b_title
            run_title.font.bold = True
            run_title.font.color.rgb = COLOR_PRIMARY

            run_desc = p_b.add_run()
            run_desc.text = b_desc
            run_desc.font.color.rgb = COLOR_SECONDARY

def build_slide_4(prs):
    """Slide 4: Multi-Specialist Channels & Durable Context Bus (Split-Screen with Live Frontend UI Screenshot)"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "MULTI-AGENT CLINICAL INTERFACE", "5-Specialist Normalized Channels with Durable SQLite Context Persistence")

    # Left Column: Structured Explanation Cards (5.7" wide)
    left_1 = Inches(0.8)
    top_y = Inches(1.8)
    w_1 = Inches(5.7)
    h_box = Inches(5.1)

    add_card(slide, left_1, top_y, w_1, h_box)
    tx1 = slide.shapes.add_textbox(left_1 + Inches(0.25), top_y + Inches(0.2), w_1 - Inches(0.5), h_box - Inches(0.4))
    tf1 = tx1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "5 Normalized Specialist Channels"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    specialists = [
        ("Dr. Aegis (Triage): ", "Chief clinical router evaluating timelines, safety vetoes, and 66-condition classifier.", COLOR_ACCENT_BLUE),
        ("PathoLab AI (Labs): ", "Parses CBC reports, WHO Dengue thrombocytopenia, and CLSI leukocyte intervals.", COLOR_ACCENT_PURPLE),
        ("CardioVitals (Heart): ", "Hemodynamic MAP, pulse pressure, and AAP pediatric / AHA adult blood pressure matrix.", COLOR_ACCENT_RED),
        ("DermVision (Skin): ", "Lesion morphology, blanching capillary refill, and topical soothing protocols.", COLOR_ACCENT_AMBER),
        ("NutriCare (Recovery): ", "Holliday-Segar fluid maintenance, febrile loss compensation, and WHO ORS balance.", COLOR_ACCENT_GREEN)
    ]

    for name, desc, col in specialists:
        p_s = tf1.add_paragraph()
        p_s.space_before = Pt(4)
        p_s.font.size = Pt(9.5)
        p_s.font.name = FONT_FAMILY

        run_n = p_s.add_run()
        run_n.text = "• " + name
        run_n.font.bold = True
        run_n.font.color.rgb = col

        run_d = p_s.add_run()
        run_d.text = desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Divider line inside card
    p_div = tf1.add_paragraph()
    p_div.space_before = Pt(8)
    p_div.text = "ACID SQLite Context Bus Features"
    p_div.font.name = FONT_FAMILY
    p_div.font.size = Pt(13)
    p_div.font.bold = True
    p_div.font.color.rgb = COLOR_ACCENT_BLUE

    bus_features = [
        ("Zero Context Confusion: ", "Isolates history per channel; rash, CBC, and vitals never cross-contaminate."),
        ("Thread-Safe Persistence: ", "Demographics, vitals, and timeline saved to mediassist_sessions.db in real time."),
        ("1-Click Referral Jump: ", "Interactive referral cards in chat bubbles trigger instant specialist handoffs.")
    ]

    for b_title, b_desc in bus_features:
        p_b = tf1.add_paragraph()
        p_b.space_before = Pt(4)
        p_b.font.size = Pt(9.5)
        p_b.font.name = FONT_FAMILY

        run_t = p_b.add_run()
        run_t.text = "• " + b_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_PRIMARY

        run_d = p_b.add_run()
        run_d.text = b_desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Right Column: Framed Live Next.js Screenshot Card (5.8" wide)
    left_2 = Inches(6.833)
    w_2 = Inches(5.7)
    img_path = "reports/figures/frontend_whatsapp_light.png"
    add_image_card(
        slide, left_2, top_y, w_2, h_box,
        image_path=img_path,
        caption_title="Figure 1: Production WhatsApp Web UI",
        caption_desc="Live multi-specialist triage with inline referral card jumping to PathoLab AI and Bangalore facility locator."
    )

def build_slide_5(prs):
    """Slide 5: Layer 2 Emergency Safety Firewall (Split-Screen with Before/After Safety Plot)"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "SAFETY ENGINE & VETO CONTROLS", "Non-Negotiable Veto Authority Halting Downstream Machine Learning")

    # Left Column: Emergency Trigger Protocols (5.7" wide)
    left_1 = Inches(0.8)
    top_y = Inches(1.8)
    w_1 = Inches(5.7)
    h_box = Inches(5.1)

    add_card(slide, left_1, top_y, w_1, h_box)
    tx1 = slide.shapes.add_textbox(left_1 + Inches(0.25), top_y + Inches(0.2), w_1 - Inches(0.5), h_box - Inches(0.4))
    tf1 = tx1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "Deterministic Pre-Inference Veto Protocols"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_RED

    emergencies = [
        ("FAST Stroke Protocol: ", "Triggers on facial drooping, slurred speech, or unilateral limb weakness. Halts all ML classification and dials 112/108 immediately."),
        ("Acute Coronary Syndrome (ACS): ", "Triggers on crushing retrosternal chest pain radiating to left arm/jaw with diaphoresis. Zero home remedies permitted; routes to emergency cath lab."),
        ("Respiratory & Hemorrhagic Crisis: ", "Triggers on massive hemoptysis, acute stridor, or cyanosis. Completely suppresses self-care and routes to nearest verified ICU bed."),
        ("Toxicology & Trauma Bypass: ", "Triggers on venomous snake bites and chemical ingestion. Bypasses conversational clarifying questions and initiates antivenom center navigation.")
    ]

    for title, desc in emergencies:
        p_e = tf1.add_paragraph()
        p_e.space_before = Pt(8)
        p_e.font.size = Pt(9.5)
        p_e.font.name = FONT_FAMILY

        run_t = p_e.add_run()
        run_t.text = "• " + title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_PRIMARY

        run_d = p_e.add_run()
        run_d.text = desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Stat Highlight Box inside left column
    p_stat = tf1.add_paragraph()
    p_stat.space_before = Pt(14)
    p_stat.text = "Empirical Safety Verification: 100.0% Emergency Sensitivity"
    p_stat.font.name = FONT_FAMILY
    p_stat.font.size = Pt(11)
    p_stat.font.bold = True
    p_stat.font.color.rgb = COLOR_ACCENT_RED

    p_stat_sub = tf1.add_paragraph()
    p_stat_sub.space_before = Pt(2)
    p_stat_sub.text = "0.00% Missed Emergency Rate (MER) verified across 14,287 patient records and 7/7 automated adversarial safety test suites."
    p_stat_sub.font.name = FONT_FAMILY
    p_stat_sub.font.size = Pt(9)
    p_stat_sub.font.color.rgb = COLOR_MUTED

    # Right Column: Framed Before/After Safety Plot Card (5.8" wide)
    left_2 = Inches(6.833)
    w_2 = Inches(5.7)
    img_path = "reports/figures/before_after_safety.png"
    add_image_card(
        slide, left_2, top_y, w_2, h_box,
        image_path=img_path,
        caption_title="Figure 2: Empirical Safety Firewall Verification",
        caption_desc="Before vs. after safety intervention showing 100% emergency escalation accuracy and complete suppression of dangerous home care."
    )

def build_slide_6(prs):
    """Slide 6: Edge Quantization & Latency Profiling"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "EDGE QUANTIZATION & LATENCY PROFILING", "Sub-150ms Edge Inference via Post-Training INT8 ONNX Quantization")

    # 4 Top Metric Cards
    metrics = [
        ("105 MB", "Model Checkpoint Size", "74.8% reduction from 418 MB", COLOR_ACCENT_BLUE),
        ("117.71 ms", "CPU Inference Latency", "32x faster than 3,800ms baseline", COLOR_ACCENT_GREEN),
        ("99.4%", "Cosine Embed Fidelity", "Lossless semantic preservation", COLOR_PRIMARY),
        ("0.00 ms", "GPU Dependency", "100% CPU execution on consumer hardware", COLOR_ACCENT_AMBER)
    ]
    card_w = Inches(2.78)
    card_gap = Inches(0.2)
    card_top = Inches(1.8)
    card_h = Inches(1.5)

    for i, (val, lbl, sub, col) in enumerate(metrics):
        left = Inches(0.8) + i * (card_w + card_gap)
        add_metric_box(slide, left, card_top, card_w, card_h, val, lbl, sub, val_color=col)

    # Latency Comparison Table Card
    tbl_top = Inches(3.55)
    tbl_h = Inches(3.35)
    add_card(slide, Inches(0.8), tbl_top, Inches(11.733), tbl_h)

    # PowerPoint Table
    rows = 4
    cols = 5
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(1.0), Inches(3.75), Inches(11.333), Inches(2.2))
    tbl = tbl_shape.table

    tbl.columns[0].width = Inches(3.2)
    tbl.columns[1].width = Inches(2.0)
    tbl.columns[2].width = Inches(2.0)
    tbl.columns[3].width = Inches(2.0)
    tbl.columns[4].width = Inches(2.133)

    table_data = [
        ["Model Architecture & Precision", "Disk Footprint", "Single-Batch Latency", "Target Hardware", "Clinical Verdict"],
        ["Fine-Tuned PubMedBERT (FP32 PyTorch)", "418 MB", "3,820 ms", "NVIDIA CUDA GPU Required", "Too slow for CPU edge triage"],
        ["PubMedBERT ONNX Runtime (FP32)", "416 MB", "320 ms", "x86-64 / ARM CPU", "Sub-optimal memory pressure"],
        ["MediAssist INT8 Dynamic ONNX (Ours)", "105 MB", "117.71 ms", "Consumer Laptop CPU", "Production-Ready Edge Standard"]
    ]

    for r_idx, row in enumerate(table_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_FAMILY
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_PRIMARY
                p.font.bold = True
                p.font.size = Pt(10.5)
                p.font.color.rgb = RGBColor(255, 255, 255)
            else:
                p.font.size = Pt(10)
                cell.fill.solid()
                if r_idx == 3: # Highlight our model
                    cell.fill.fore_color.rgb = COLOR_SURFACE_ALT
                    p.font.bold = True
                    p.font.color.rgb = COLOR_ACCENT_GREEN if c_idx == 4 or c_idx == 2 else COLOR_PRIMARY
                else:
                    cell.fill.fore_color.rgb = COLOR_BG
                    p.font.color.rgb = COLOR_SECONDARY

    # Footer note below table
    tx_sub = slide.shapes.add_textbox(Inches(1.0), Inches(6.15), Inches(11.333), Inches(0.55))
    tf_sub = tx_sub.text_frame
    p_sub = tf_sub.paragraphs[0]
    p_sub.text = "Benchmarked on Intel Core i7 / AMD Ryzen laptop CPU without discrete GPU acceleration. Verified via export_onnx.py."
    p_sub.font.name = FONT_FAMILY
    p_sub.font.size = Pt(9.5)
    p_sub.font.color.rgb = COLOR_MUTED

def build_slide_7(prs):
    """Slide 7: Consistency Validator & Outlier Rules (Split-Screen with EDA Co-Occurrence Heatmap)"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "CLINICAL CONSISTENCY & OUTLIER RULES", "Resolving Co-Occurring Ambiguity via Category Overlap & Clinical Rules")

    # Left Column: Structured Methodology Cards (5.7" wide)
    col_w = Inches(5.7)
    left_1 = Inches(0.8)
    top_y = Inches(1.8)
    h_box = Inches(5.1)

    add_card(slide, left_1, top_y, col_w, h_box)
    tx1 = slide.shapes.add_textbox(left_1 + Inches(0.25), top_y + Inches(0.2), col_w - Inches(0.5), h_box - Inches(0.4))
    tf1 = tx1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "The Co-Occurrence Trap & Disambiguation"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    bullets_l = [
        ("The Co-Occurrence Trap: ", "Generic words like 'face' or 'facial' frequently appear in both dermatological reports (facial acne) and neurological reports (facial drooping)."),
        ("Anatomical Disambiguation: ", "Restricts generic facial descriptors strictly to dermatology, reserving neurological classification solely for focal deficits (facial palsy, numbness, drooping)."),
        ("Category Overlap Penalties: ", "Computes patient somatic systems against predicted categories. Non-overlapping conditions receive a severe 0.1x probability penalty."),
        ("Clinical Outlier Rule 5 (Acne vs. PCOS): ", "Balances primary Acne against PCOS and prompts targeted questions regarding menstrual regularity and weight gain."),
        ("Clinical Outlier Rule 6 (Trauma Bypass): ", "High-acuity presentations (Snake bite puncture wounds, acute peritonitis) bypass conversational questions and route directly to trauma facilities.")
    ]

    for b_title, b_desc in bullets_l:
        p_b = tf1.add_paragraph()
        p_b.space_before = Pt(6)
        p_b.font.size = Pt(9.5)
        p_b.font.name = FONT_FAMILY

        run_t = p_b.add_run()
        run_t.text = "• " + b_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_ACCENT_BLUE

        run_d = p_b.add_run()
        run_d.text = b_desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Right Column: Framed EDA Co-Occurrence Heatmap Card (5.8" wide)
    left_2 = Inches(6.833)
    w_2 = Inches(5.7)
    img_path = "reports/figures/symptoms_cooccurrence.png"
    add_image_card(
        slide, left_2, top_y, w_2, h_box,
        image_path=img_path,
        caption_title="Figure 3: EDA Symptom Co-Occurrence Heatmap",
        caption_desc="Correlation matrix across 14,287 patient records proving extensive overlap between infectious and somatic symptoms requiring consistency filtering."
    )

def build_slide_8(prs):
    """Slide 8: Deterministic Clinical Math & Physiological Formulas"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "DETERMINISTIC CLINICAL MATH", "Peer-Reviewed Physiological Formulations Grounded Across Life Stages")

    # 3 Equation Cards on Top Row
    card_w = Inches(3.75)
    card_gap = Inches(0.24)
    top_1 = Inches(1.8)
    h_top = Inches(2.2)

    equations = [
        ("Centor Pharyngitis Score", "Tonsillar exudate (+1), tender cervical nodes (+1), fever >38°C (+1), absence of cough (+1), age modifier.\nRange: 0-4. Score ≥3 warrants bacterial strep test / clinical consult; score ≤1 guides supportive home care.", COLOR_ACCENT_BLUE),
        ("Pediatric & Geriatric Vitals", "Auto-calibrates normal vital sign baselines by age bracket: Neonate (HR 100-160), Infant (HR 90-150), Child (HR 70-120), Adult/Geriatric.\nPrevents erroneous tachycardia/bradycardia alerts in infants.", COLOR_ACCENT_GREEN),
        ("Hemodynamic MAP & Fluid Loss", "Mean Arterial Pressure: MAP = DBP + 1/3(SBP - DBP)\nHolliday-Segar Maintenance: 100 mL/kg for first 10 kg + 50 mL/kg next 10 kg + 20 mL/kg thereafter + 12% per °C fever >37.5°C.", COLOR_ACCENT_PURPLE)
    ]

    for i, (title, desc, col) in enumerate(equations):
        left = Inches(0.8) + i * (card_w + card_gap)
        add_card(slide, left, top_1, card_w, h_top)
        
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top_1, card_w, Inches(0.06))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = col
        top_bar.line.fill.background()

        tx = slide.shapes.add_textbox(left + Inches(0.25), top_1 + Inches(0.18), card_w - Inches(0.5), h_top - Inches(0.3))
        tf = tx.text_frame
        tf.word_wrap = True

        p_t = tf.paragraphs[0]
        p_t.text = title
        p_t.font.name = FONT_FAMILY
        p_t.font.size = Pt(13)
        p_t.font.bold = True
        p_t.font.color.rgb = COLOR_PRIMARY

        p_d = tf.add_paragraph()
        p_d.text = desc
        p_d.font.name = FONT_FAMILY
        p_d.font.size = Pt(9.5)
        p_d.font.color.rgb = COLOR_SECONDARY
        p_d.space_before = Pt(6)
        p_d.line_spacing = 1.2

    # Bottom Table: Age-Stratified Physiological Baselines
    bot_top = Inches(4.2)
    bot_h = Inches(2.7)
    add_card(slide, Inches(0.8), bot_top, Inches(11.733), bot_h)

    rows = 5
    cols = 5
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(1.0), Inches(4.35), Inches(11.333), Inches(2.2))
    tbl = tbl_shape.table

    tbl.columns[0].width = Inches(2.5)
    tbl.columns[1].width = Inches(2.2)
    tbl.columns[2].width = Inches(2.2)
    tbl.columns[3].width = Inches(2.2)
    tbl.columns[4].width = Inches(2.233)

    vitals_table = [
        ["Patient Age Bracket", "Heart Rate (BPM)", "Respiratory Rate (/min)", "Systolic BP (mmHg)", "Fever Threshold (°C)"],
        ["Neonate (0 - 28 days)", "100 - 165 bpm", "30 - 60 /min", "60 - 85 mmHg", "≥ 38.0°C (Immediate Emergency)"],
        ["Infant (1 - 12 months)", "90 - 150 bpm", "25 - 45 /min", "70 - 100 mmHg", "≥ 38.3°C (Urgent Evaluation)"],
        ["Child (1 - 12 years)", "70 - 120 bpm", "18 - 30 /min", "80 - 110 mmHg", "≥ 38.5°C (Febrile Monitoring)"],
        ["Adult & Geriatric (12+ yrs)", "60 - 100 bpm", "12 - 20 /min", "90 - 120 mmHg", "≥ 38.0°C (Clinical Triage)"]
    ]

    for r_idx, row in enumerate(vitals_table):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_FAMILY
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT

            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_PRIMARY
                p.font.bold = True
                p.font.size = Pt(10)
                p.font.color.rgb = RGBColor(255, 255, 255)
            else:
                p.font.size = Pt(9.5)
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_BG if r_idx % 2 == 1 else COLOR_SURFACE_ALT
                if c_idx == 4 and "Immediate Emergency" in val:
                    p.font.bold = True
                    p.font.color.rgb = COLOR_ACCENT_RED
                else:
                    p.font.color.rgb = COLOR_SECONDARY

def build_slide_9(prs):
    """Slide 9: SSE Live Streaming Architecture & Deferred Artifacts"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "STREAMING & FULL-STACK INTERACTION", "Word-by-Word Live Token Streaming with Deferred Clinical Artifacts")

    col_w = Inches(5.7)
    left_1 = Inches(0.8)
    left_2 = Inches(6.833)
    top_y = Inches(1.8)
    h_box = Inches(5.1)

    # Left Column: SSE Streaming Protocol
    add_card(slide, left_1, top_y, col_w, h_box)
    tx1 = slide.shapes.add_textbox(left_1 + Inches(0.35), top_y + Inches(0.3), col_w - Inches(0.7), h_box - Inches(0.6))
    tf1 = tx1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "Server-Sent Events (SSE) Protocol"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_BLUE

    sse_bullets = [
        ("Sub-250ms First Token: ", "Bypasses standard REST request-response blocking. Yields natural conversational tokens progressively over HTTP text/event-stream."),
        ("Eliminating Triage Anxiety: ", "Patients in clinical distress see continuous typing feedback rather than waiting 4-5 seconds in uncertainty."),
        ("Pacing Control: ", "Tokens stream at 30-50 tokens/sec, matching natural human reading comprehension speed."),
        ("Clean Stream Interruption: ", "If patient aborts or network drops, event stream closes cleanly without server memory leaks.")
    ]

    for b_title, b_desc in sse_bullets:
        p_b = tf1.add_paragraph()
        p_b.space_before = Pt(12)
        p_b.font.size = Pt(10.5)
        p_b.font.name = FONT_FAMILY

        run_t = p_b.add_run()
        run_t.text = "• " + b_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_ACCENT_BLUE

        run_d = p_b.add_run()
        run_d.text = b_desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Right Column: Deferred Clinical Artifacts
    add_card(slide, left_2, top_y, col_w, h_box)
    tx2 = slide.shapes.add_textbox(left_2 + Inches(0.35), top_y + Inches(0.3), col_w - Inches(0.7), h_box - Inches(0.6))
    tf2 = tx2.text_frame
    tf2.word_wrap = True

    p2 = tf2.paragraphs[0]
    p2.text = "Deferred Interactive Artifacts"
    p2.font.name = FONT_FAMILY
    p2.font.size = Pt(15)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_ACCENT_GREEN

    art_bullets = [
        ("The Jitter-Free Principle: ", "Complex interactive UI cards (Referral buttons, Bangalore hospital lists, Quick-reply starter chips) remain hidden while text streams."),
        ("Zero Layout Shift (CLS): ", "Prevents jarring layout jumps and scrolling jitter during active reading."),
        ("Event metadata Signal: ", "When backend finishes streaming clinical text, it transmits an event: metadata packet containing structured clinical entities."),
        ("Instantaneous Post-Stream Reveal: ", "Frontend smoothly renders interactive hospital cards, specialist buttons, and formulas at the bottom of the completed bubble.")
    ]

    for a_title, a_desc in art_bullets:
        p_a = tf2.add_paragraph()
        p_a.space_before = Pt(12)
        p_a.font.size = Pt(10.5)
        p_a.font.name = FONT_FAMILY

        run_t = p_a.add_run()
        run_t.text = "• " + a_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_ACCENT_GREEN

        run_d = p_a.add_run()
        run_d.text = a_desc
        run_d.font.color.rgb = COLOR_SECONDARY

def build_slide_10(prs):
    """Slide 10: Geospatial Infrastructure & Hospital Routing (Split-Screen with Live Hospital Locator Screenshot)"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "GEOSPATIAL INFRASTRUCTURE & ETHICS", "Specialty-Weighted Proximity Navigation & Zero-Liability Guardrails")

    col_w = Inches(5.7)
    left_1 = Inches(0.8)
    top_y = Inches(1.8)
    h_box = Inches(5.1)

    # Left Column: Bangalore Hospital Engine & Zero-Prescription Guardrail (5.7" wide)
    add_card(slide, left_1, top_y, col_w, h_box)
    tx1 = slide.shapes.add_textbox(left_1 + Inches(0.25), top_y + Inches(0.2), col_w - Inches(0.5), h_box - Inches(0.4))
    tf1 = tx1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "82-Hospital Geospatial Navigation"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_BLUE

    hosp_bullets = [
        ("82 Verified Facilities: ", "Curated dataset across Central, South, North, East, West, Whitefield, Electronic City, and Yelahanka."),
        ("ICU Bed Tiers: ", "Categorizes facilities by ICU capacity (Tier 1: >50 beds, Tier 2: 20-50 beds, Tier 3: <20 beds) and 24/7 hotline status."),
        ("Haversine Proximity: ", "Computes exact great-circle distance between patient coordinates and hospital casualty wards."),
        ("2x Specialty Boost: ", "Applies rank_score = distance * 0.50 to facilities matching active specialist channels (e.g. cardiac centers for CardioVitals).")
    ]

    for b_title, b_desc in hosp_bullets:
        p_b = tf1.add_paragraph()
        p_b.space_before = Pt(4)
        p_b.font.size = Pt(9.5)
        p_b.font.name = FONT_FAMILY

        run_t = p_b.add_run()
        run_t.text = "• " + b_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_ACCENT_BLUE

        run_d = p_b.add_run()
        run_d.text = b_desc
        run_d.font.color.rgb = COLOR_SECONDARY

    p_g = tf1.add_paragraph()
    p_g.space_before = Pt(8)
    p_g.text = "Strict Zero-Prescription Guardrail"
    p_g.font.name = FONT_FAMILY
    p_g.font.size = Pt(13)
    p_g.font.bold = True
    p_g.font.color.rgb = COLOR_ACCENT_RED

    zero_bullets = [
        ("Elimination of Liability: ", "Pharmaceutical dosing recommendation is programmatically removed from all system prompts and layers."),
        ("Anti-Hallucination Bar: ", "Refuses to recommend antibiotics, antihypertensives, NSAIDs, or alteration of prescription regimens."),
        ("Physiological Care Only: ", "Restricts home guidance to non-pharmacological comfort (cool compresses, fluid replacement, rest).")
    ]

    for z_title, z_desc in zero_bullets:
        p_z = tf1.add_paragraph()
        p_z.space_before = Pt(4)
        p_z.font.size = Pt(9.5)
        p_z.font.name = FONT_FAMILY

        run_t = p_z.add_run()
        run_t.text = "• " + z_title
        run_t.font.bold = True
        run_t.font.color.rgb = COLOR_ACCENT_RED

        run_d = p_z.add_run()
        run_d.text = z_desc
        run_d.font.color.rgb = COLOR_SECONDARY

    # Right Column: Framed Live Hospital Locator Card Screenshot (5.8" wide)
    left_2 = Inches(6.833)
    w_2 = Inches(5.7)
    img_path = "reports/figures/frontend_hospital_locator.png"
    add_image_card(
        slide, left_2, top_y, w_2, h_box,
        image_path=img_path,
        caption_title="Figure 4: Production Bangalore Hospital Locator",
        caption_desc="Production UI showing nearest Bangalore healthcare facilities, live Haversine distances, emergency contact links, and verified ICU capacity tiers."
    )

def build_slide_11(prs):
    """Slide 11: Experimental Benchmarks & Automated Verification (Split-Screen with Confusion Matrix)"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "EMPIRICAL BENCHMARKS & VERIFICATION", "Quantitative Benchmark Comparison Across 14,287 Clinical Samples")

    # Left Column: Concise Benchmark Comparison Table Card (5.7" wide)
    left_1 = Inches(0.8)
    top_y = Inches(1.8)
    w_1 = Inches(5.7)
    h_box = Inches(5.1)

    add_card(slide, left_1, top_y, w_1, h_box)
    
    # Table inside left card
    rows = 8
    cols = 4
    tbl_shape = slide.shapes.add_table(rows, cols, Inches(0.95), Inches(1.95), Inches(5.4), Inches(4.2))
    tbl = tbl_shape.table

    tbl.columns[0].width = Inches(2.1)
    tbl.columns[1].width = Inches(0.85)
    tbl.columns[2].width = Inches(0.95)
    tbl.columns[3].width = Inches(1.5)

    table_data = [
        ["Evaluation Metric", "Target", "Zero-Shot", "MediAssist AI"],
        ["Emergency Escalation (EEA)", "100.0%", "83.3%", "100.0% (Zero Misses)"],
        ["Missed Emergency (MER)", "0.00%", "16.7%", "0.00% (Safety Veto)"],
        ["Top-1 Condition Accuracy", "> 85.0%", "61.2%", "95.52% (2,144 Test)"],
        ["Top-3 Differential Recall", "> 95.0%", "81.5%", "97.43% (Calibrated)"],
        ["Storage Footprint", "< 200 MB", "4,000 MB", "105 MB (INT8 ONNX)"],
        ["CPU Inference Latency", "< 150 ms", "3,800 ms", "117.71 ms (>30x)"],
        ["PyTest Suite Pass Rate", "100.0%", "N/A", "22/22 (100% Passing)"]
    ]

    for r_idx, row in enumerate(table_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_FAMILY
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_PRIMARY
                p.font.bold = True
                p.font.size = Pt(9)
                p.font.color.rgb = RGBColor(255, 255, 255)
            else:
                p.font.size = Pt(8.5)
                cell.fill.solid()
                cell.fill.fore_color.rgb = COLOR_BG if r_idx % 2 == 1 else COLOR_SURFACE_ALT

                if c_idx == 3: # MediAssist column
                    p.font.bold = True
                    p.font.color.rgb = COLOR_ACCENT_GREEN if "100" in val or "95" in val or "117" in val or "105" in val else COLOR_PRIMARY
                elif c_idx == 2: # Zero-shot failure
                    p.font.color.rgb = COLOR_ACCENT_RED if "16.7" in val or "83.3" in val else COLOR_SECONDARY
                else:
                    p.font.color.rgb = COLOR_SECONDARY

    # Footer note below table inside left card
    tx_sub = slide.shapes.add_textbox(Inches(0.95), Inches(6.25), Inches(5.4), Inches(0.5))
    tf_sub = tx_sub.text_frame
    p_sub = tf_sub.paragraphs[0]
    p_sub.text = "Verified via automated PyTest regression suite: tests/test_safety.py (7/7) & tests/test_hybrid_architecture.py (15/15)."
    p_sub.font.name = FONT_FAMILY
    p_sub.font.size = Pt(8)
    p_sub.font.color.rgb = COLOR_MUTED

    # Right Column: Framed Confusion Matrix Card (5.8" wide)
    left_2 = Inches(6.833)
    w_2 = Inches(5.7)
    img_path = "reports/figures/confusion_matrix.png"
    add_image_card(
        slide, left_2, top_y, w_2, h_box,
        image_path=img_path,
        caption_title="Figure 5: Empirical Confusion Matrix",
        caption_desc="Standardized confusion matrix across disease cohorts validating 95.52% top-1 diagnostic classification accuracy."
    )

def build_slide_12(prs):
    """Slide 12: Deliverables Summary & Strategic Roadmap"""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_background(slide, COLOR_BG)
    add_header(slide, "CONCLUSION & STRATEGIC ROADMAP", "Summary of Deliverables, Edge Privacy & Future Directions")

    # 4 Strategic Roadmap Cards (2x2 Grid)
    card_w = Inches(5.7)
    card_h = Inches(2.35)
    top_1 = Inches(1.8)
    top_2 = Inches(4.35)
    left_1 = Inches(0.8)
    left_2 = Inches(6.833)

    roadmap_items = [
        (left_1, top_1, "Phase 1: Edge Privacy & Zero Data Egress", COLOR_ACCENT_BLUE, [
            ("Local-First Architecture: ", "INT8 ONNX model executes entirely in memory on consumer edge hardware."),
            ("Complete Data Sovereignty: ", "Patient symptoms, physiological vitals, and geolocation never leave local device."),
            ("Zero Cloud API Cost: ", "Eliminates token billing ($0 per turn) and network outage vulnerability.")
        ]),
        (left_2, top_1, "Phase 2: Multi-Modal Lab Report OCR", COLOR_ACCENT_PURPLE, [
            ("Automated Parsing: ", "Direct ingestion of PDF and photographed CBC slips using PyMuPDF and OCR."),
            ("Deterministic Reference Ranges: ", "Flags abnormal WBC, hemoglobin, and platelets against WHO guidelines."),
            ("Automated Lab-to-Specialist Routing: ", "Auto-refers thrombocytopenia to PathoLab AI persona.")
        ]),
        (left_1, top_2, "Phase 3: Electronic Health Record (EHR) Integration", COLOR_ACCENT_GREEN, [
            ("FHIR / ABDM Standards: ", "Conforms to Ayushman Bharat Digital Mission (ABDM) standards for patient health records."),
            ("Physician Summary Generation: ", "Outputs structured clinical handoff packets with Centor, vitals timeline, and differentials."),
            ("Bi-Directional Telehealth: ", "1-click patient handoff to licensed Karnataka tele-consultation portals.")
        ]),
        (left_2, top_2, "Phase 4: Prospective Clinical Trial Validation", COLOR_ACCENT_AMBER, [
            ("IRB Ethical Review: ", "Preparing clinical protocol submission for outpatient triage benchmarking."),
            ("Inter-Rater Concordance: ", "Comparing MediAssist triage urgency against board-certified emergency physicians."),
            ("Public Deployment: ", "Open-source release for public health clinics across Karnataka state.")
        ])
    ]

    for l, t, title, col, bullets in roadmap_items:
        add_card(slide, l, t, card_w, card_h)
        
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, card_w, Inches(0.06))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = col
        top_bar.line.fill.background()

        tx = slide.shapes.add_textbox(l + Inches(0.25), t + Inches(0.18), card_w - Inches(0.5), card_h - Inches(0.3))
        tf = tx.text_frame
        tf.word_wrap = True

        p_t = tf.paragraphs[0]
        p_t.text = title
        p_t.font.name = FONT_FAMILY
        p_t.font.size = Pt(13)
        p_t.font.bold = True
        p_t.font.color.rgb = COLOR_PRIMARY

        for b_title, b_desc in bullets:
            p_b = tf.add_paragraph()
            p_b.space_before = Pt(6)
            p_b.font.size = Pt(9.5)
            p_b.font.name = FONT_FAMILY

            run_t = p_b.add_run()
            run_t.text = "• " + b_title
            run_t.font.bold = True
            run_t.font.color.rgb = COLOR_PRIMARY

            run_d = p_b.add_run()
            run_d.text = b_desc
            run_d.font.color.rgb = COLOR_SECONDARY

# ==============================================================================
# MAIN GENERATION PIPELINE
# ==============================================================================

def main():
    prs = create_presentation()
    
    print("Building Slide 1: Hero & Title...")
    build_slide_1(prs)
    
    print("Building Slide 2: Problem Statement & Clinical Risk...")
    build_slide_2(prs)
    
    print("Building Slide 3: 5-Layer Hybrid Architecture...")
    build_slide_3(prs)
    
    print("Building Slide 4: Multi-Specialist Channels & Context Bus (with Live Frontend Screenshot)...")
    build_slide_4(prs)
    
    print("Building Slide 5: Emergency Safety Firewall & Veto (with Safety Plot)...")
    build_slide_5(prs)
    
    print("Building Slide 6: Edge Quantization & Latency Profiling...")
    build_slide_6(prs)
    
    print("Building Slide 7: Consistency Validator & Outlier Rules (with EDA Co-Occurrence Heatmap)...")
    build_slide_7(prs)
    
    print("Building Slide 8: Deterministic Clinical Math & Formulas...")
    build_slide_8(prs)
    
    print("Building Slide 9: SSE Live Streaming & Deferred Artifacts...")
    build_slide_9(prs)
    
    print("Building Slide 10: Geospatial Infrastructure & Ethics (with Bangalore Hospital Locator UI)...")
    build_slide_10(prs)
    
    print("Building Slide 11: Experimental Benchmarks & Verification (with Confusion Matrix)...")
    build_slide_11(prs)
    
    print("Building Slide 12: Conclusion & Strategic Roadmap...")
    build_slide_12(prs)

    output_path = "research/MediAssist_AI_Presentation.pptx"
    prs.save(output_path)
    print(f"\n[SUCCESS] Widescreen presentation slide deck saved to: {output_path}")

if __name__ == "__main__":
    main()

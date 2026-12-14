import time
import os
from playwright.sync_api import sync_playwright

os.makedirs('reports/figures', exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, channel='msedge')
    
    # ── 1. LIGHT MODE ─────────────────────────────────────────────────────────
    context_light = browser.new_context(viewport={'width': 1366, 'height': 800}, device_scale_factor=2)
    page_l = context_light.new_page()
    page_l.goto('http://localhost:3000', wait_until='networkidle')
    time.sleep(1.5)
    
    # Full Light UI
    page_l.screenshot(path='reports/figures/frontend_whatsapp_light.png')
    print('Captured frontend_whatsapp_light.png')
    
    # Main chat stage (light)
    page_l.locator('main').first.screenshot(path='reports/figures/frontend_chat_stage.png')
    print('Captured frontend_chat_stage.png')
    
    # Switch to PathoLab AI
    labs_btn = page_l.locator('text=PathoLab AI').first
    if labs_btn.count() > 0:
        labs_btn.click()
        time.sleep(1)
        page_l.locator('main').first.screenshot(path='reports/figures/frontend_labs_stage.png')
        print('Captured frontend_labs_stage.png')
        
    context_light.close()
    
    # ── 2. DARK MODE ──────────────────────────────────────────────────────────
    context_dark = browser.new_context(viewport={'width': 1366, 'height': 800}, device_scale_factor=2)
    page_d = context_dark.new_page()
    page_d.goto('http://localhost:3000', wait_until='networkidle')
    page_d.evaluate("() => { localStorage.setItem('theme', 'dark'); document.documentElement.classList.add('dark'); }")
    time.sleep(1)
    
    # Full Dark UI
    page_d.screenshot(path='reports/figures/frontend_whatsapp_dark.png')
    print('Captured frontend_whatsapp_dark.png')
    
    # Chat Stage Dark
    page_d.locator('main').first.screenshot(path='reports/figures/frontend_chat_stage_dark.png')
    print('Captured frontend_chat_stage_dark.png')
    
    context_dark.close()
    browser.close()
    print('All captures completed successfully!')

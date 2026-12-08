"""Visit the Streamlit app in a real browser so it counts as traffic; wake it if it is asleep.

Asks no questions, so it uses no LLM quota. Fails if the app does not load.
"""
from playwright.sync_api import sync_playwright

URL = "https://mcfcrag.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)

    wake = page.get_by_role("button", name="Yes, get this app back up!")
    app = page.frame_locator('iframe[title="streamlitApp"]').get_by_text("Ask the MCFC Decision")

    wake.or_(app).first.wait_for(timeout=120_000)
    if wake.is_visible():
        print("App was asleep: waking it")
        wake.click()
    app.first.wait_for(timeout=600_000)          # waking can reinstall and reload everything
    print("App is up")
    page.wait_for_timeout(60_000)                # stay long enough for the session to register
    browser.close()

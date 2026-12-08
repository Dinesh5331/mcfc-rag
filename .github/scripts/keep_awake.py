"""Visit the Streamlit app in a real browser so it counts as traffic; wake it if it is asleep.

Asks no questions, so it uses no LLM quota. Fails if the app does not load.
"""
import sys, time
from playwright.sync_api import sync_playwright

URL = "https://mcfcrag.streamlit.app/"
WAIT_SECONDS = 600          # waking can reinstall and reload everything


def visit(page):
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    # two separate locators: one is on the outer page, the other inside the app's iframe
    wake = page.get_by_role("button", name="Yes, get this app back up!")
    app = page.frame_locator('iframe[title="streamlitApp"]').get_by_text("Ask the MCFC Decision").first

    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        if app.is_visible():
            return
        if wake.is_visible():
            print("App was asleep: waking it")
            wake.click()
        page.wait_for_timeout(5_000)
    raise TimeoutError(f"app did not load; page title is {page.title()!r} at {page.url}")


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    try:
        visit(page)
    except Exception as e:
        # ::error:: puts the reason on the run's summary page
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
    print("::notice::App is up")
    page.wait_for_timeout(60_000)        # stay long enough for the session to register
    browser.close()

# browser_agent.py
# Playwright wrapper that launches Chromium maximized (full-screen)
# and captures viewport screenshots WITHOUT auto-close on errors.

from playwright.sync_api import sync_playwright
import time

ZOOM = 0.75  # adjust if you want page zoom

class BrowserAgent:
    def __init__(self, start_url="https://www.naanmudhalvan.tn.gov.in/", headless=False):
        self.start_url = start_url
        self.headless = headless
        self.play = None
        self.browser = None
        self.context = None
        self.page = None

    def start(self):
        self.play = sync_playwright().start()

        # Start Chromium with flags
        self.browser = self.play.chromium.launch(
            headless=self.headless,
            args=[
                "--start-maximized",
                "--ignore-certificate-errors",   # allow SSL bypass
                "--disable-web-security",
                "--allow-insecure-localhost"
            ]
        )

        # Allow insecure certificates in context as well
        self.context = self.browser.new_context(
            no_viewport=True,
            ignore_https_errors=True
        )

        self.page = self.context.new_page()

        # ---------- SAFE PAGE LOAD (WILL NEVER CRASH) ----------
        print(f"[*] Opening URL: {self.start_url}")
        try:
            self.page.goto(
                self.start_url,
                wait_until="domcontentloaded",
                timeout=20000
            )
            print("[+] Page loaded successfully.")
        except Exception as e:
            print("\n[!] WARNING: Page could not load automatically.")
            print("[!] Reason:", e)
            print("[!] Browser will stay open. You can navigate manually.\n")
            # DO NOT EXIT, DO NOT CLOSE BROWSER
            pass

        # ---------- Try to apply zoom ----------
        try:
            self.page.evaluate(f"document.body.style.zoom = '{ZOOM}';")
        except:
            pass

        time.sleep(0.6)

    def stop(self):
        # Do not crash if browser already closed
        try:
            if self.browser:
                self.browser.close()
        except:
            pass

        try:
            if self.play:
                self.play.stop()
        except:
            pass

    def screenshot_viewport(self):
        time.sleep(0.4)
        try:
            return self.page.screenshot(full_page=False)
        except Exception as e:
            print("[!] Screenshot error:", e)
            return None

    def get_window_screen_info(self):
        try:
            return self.page.evaluate("""() => ({
                screenX: window.screenX || 0,
                screenY: window.screenY || 0,
                DPR: window.devicePixelRatio || 1,
                innerW: window.innerWidth || 0,
                innerH: window.innerHeight || 0
            })""")
        except:
            return {"screenX": 0, "screenY": 0, "DPR": 1, "innerW": 1200, "innerH": 800}

    def click_next_if_present(self):
        selectors = [
            "button:has-text('Next')",
            "button:has-text('Submit')",
            "button:has-text('Continue')"
        ]
        for sel in selectors:
            try:
                el = self.page.query_selector(sel)
                if el:
                    el.click()
                    time.sleep(0.35)
                    return True
            except:
                continue
        return False

    def get_page_text(self):
        """
        Extracts all visible text from the current page.
        """
        try:
            return self.page.evaluate("() => document.body.innerText")
        except Exception as e:
            print("[!] Error getting page text:", e)
            return ""

    def display_in_new_page(self, html_content):
        """
        Opens a new tab and displays the given HTML content.
        """
        try:
            new_page = self.context.new_page()
            new_page.set_content(html_content)
            new_page.bring_to_front()
            return new_page
        except Exception as e:
            print("[!] Error displaying in new page:", e)
            return None

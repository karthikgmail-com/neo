# main.py
# Main runner — single-threaded, full-screen browser, calibrated pixel-clicker

import time, io, html
import sys
import platform

# Conditional import for cross-platform non-blocking input
if platform.system() == "Windows":
    import msvcrt
else:
    import select

from PIL import Image
from browser_agent import BrowserAgent
from solver_agent import solve_image_for_bbox, ask_gemini_for_text
from pixel_clicker import bbox_to_screen_center, click_point
from calibration import prompt_and_get_click

VIEWPORT_SIZE = (1200, 800)   # fallback if page doesn't provide innerW/innerH
DEBUG_FULL = "debug_full.png"
DEBUG_BBOX = "debug_bbox.png"

def save_debug(img_bytes, bbox):
    try:
        im = Image.open(io.BytesIO(img_bytes))
        im.save(DEBUG_FULL)
        if bbox:
            W,H = im.size
            x1 = int(bbox[0]*W); y1 = int(bbox[1]*H)
            x2 = int(bbox[2]*W); y2 = int(bbox[3]*H)
            crop = im.crop((x1,y1,x2,y2))
            crop.save(DEBUG_BBOX)
            print(f"[+] Saved {DEBUG_BBOX}")
        else:
            print("[!] No bbox to crop")
    except Exception as e:
        print("[!] Save debug error:", e)

def enter_pressed_nonblocking():
    if platform.system() == "Windows":
        if msvcrt.kbhit():
            ch = msvcrt.getch()
            return ch in (b'\r', b'\n')
    else:
        i, o, e = select.select([sys.stdin], [], [], 0.0001)
        for s in i:
            if s == sys.stdin:
                _ = sys.stdin.readline()
                return True
    return False

def run_gemini_ask_mode(agent):
    print("\n[*] Switched to 'Ask Gemini' mode.")
    input("Navigate to the page with the text, then press ENTER to send to Gemini...")

    page_text = agent.get_page_text()
    if not page_text or not page_text.strip():
        print("[!] No text found on the page.")
        return

    print(f"[*] Sending {len(page_text)} characters to Gemini...")
    response = ask_gemini_for_text(page_text)

    if response:
        print("[+] Gemini Response:")
        print(response)
        # Format and display in a new tab
        html_content = f"""
        <html>
        <head><title>Gemini Response</title></head>
        <body>
            <h1>Gemini Response</h1>
            <pre>{html.escape(response)}</pre>
        </body>
        </html>
        """
        agent.display_in_new_page(html_content)
        print("\n[*] Response displayed in a new tab.")
    else:
        print("[!] No response from Gemini.")

def main():
    print("=== Auto-solver / Ask Gemini ===")
    agent = BrowserAgent(start_url="https://www.naanmudhalvan.tn.gov.in/", headless=False)
    agent.start()
    input("Navigate to the desired page in the opened browser, then press ENTER here...")

    mode = input("Choose mode: (1) Auto-solver or (2) Ask Gemini: ").strip()

    if mode == '2':
        run_gemini_ask_mode(agent)
        input("Press ENTER to exit.")
        agent.stop()
        return

    # --- Auto-solver mode (default) ---
    do_cal = input("Calibrate? (y/N): ").strip().lower()
    calibrated_center = None
    if do_cal == "y":
        calibrated_center = prompt_and_get_click("Click CENTER of browser viewport, then press ENTER here.")
        print("Calibrated center:", calibrated_center)

    input("Press ENTER to START solver. Press ENTER anytime to STOP.\n")
    print("[*] Solver running... (press ENTER to stop)")

    cycle = 0
    try:
        while True:
            if enter_pressed_nonblocking():
                print("\n[*] Stop requested by user.")
                break

            cycle += 1
            print(f"\n--- CYCLE {cycle} ---")
            try:
                img_bytes = agent.screenshot_viewport()
            except Exception as e:
                print("[!] Screenshot error:", e)
                break

            result = solve_image_for_bbox(img_bytes)
            if not result:
                print("[!] No answer detected, retrying...")
                save_debug(img_bytes, None)
                time.sleep(1)
                continue

            ans = result.get("answer_text")
            bbox = result.get("bbox")
            print("[+] Answer:", ans)
            print("[+] BBox:", bbox)
            save_debug(img_bytes, bbox)

            vp = agent.get_window_screen_info()
            # compute click point
            try:
                sx, sy = bbox_to_screen_center(bbox, vp, viewport_size=VIEWPORT_SIZE)
                if calibrated_center:
                    calx, caly = calibrated_center
                    top_left_x = calx - (VIEWPORT_SIZE[0]//2)
                    top_left_y = caly - (VIEWPORT_SIZE[1]//2)
                    img_cx = int((bbox[0]+bbox[2])/2 * VIEWPORT_SIZE[0])
                    img_cy = int((bbox[1]+bbox[3])/2 * VIEWPORT_SIZE[1])
                    sx = top_left_x + img_cx
                    sy = top_left_y + img_cy
                print(f"[+] Clicking at: ({sx},{sy})")
                click_point(sx, sy)
            except Exception as e:
                print("[!] Click mapping error:", e)

            # attempt Next/Submit
            try:
                if agent.click_next_if_present():
                    print("[+] Clicked Next/Submit")
            except Exception:
                pass

            time.sleep(0.8)

    finally:
        print("[*] Stopping browser...")
        agent.stop()
        print("[*] Exiting.")

if __name__ == "__main__":
    main()

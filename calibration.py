# calibration.py
# Simple user-assisted calibration using pyautogui

import pyautogui, time

def prompt_and_get_click(prompt_msg="Move mouse to center of browser viewport and click, then press ENTER here."):
    print(prompt_msg)
    print("You have 3 seconds to position the cursor, then click the browser viewport.")
    time.sleep(3)
    input("After clicking in the browser viewport, press ENTER here to record coordinates...")
    x,y = pyautogui.position()
    print(f"Recorded: ({x},{y})")
    return x,y

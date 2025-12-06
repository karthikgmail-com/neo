# pixel_clicker.py
# Map normalized bbox -> screen coords, then click using pyautogui

import pyautogui, time

def bbox_to_screen_center(bbox_norm, viewport_info, viewport_size=(1200,800)):
    """
    bbox_norm: [x1,y1,x2,y2] normalized relative to viewport screenshot
    viewport_info: dict from page.evaluate() giving screenX, screenY, DPR, innerW, innerH
    viewport_size: expected viewport pixel size used for mapping; best to use actual innerW/innerH
    """
    if not bbox_norm:
        raise ValueError("bbox_norm is None")
    screenX = int(viewport_info.get("screenX", 0))
    screenY = int(viewport_info.get("screenY", 0))
    DPR = float(viewport_info.get("DPR", 1.0))
    # choose viewport size: prefer actual innerW/innerH if provided
    vw = int(viewport_info.get("innerW", viewport_size[0]))
    vh = int(viewport_info.get("innerH", viewport_size[1]))

    x1 = int(bbox_norm[0] * vw)
    y1 = int(bbox_norm[1] * vh)
    x2 = int(bbox_norm[2] * vw)
    y2 = int(bbox_norm[3] * vh)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    screen_x = screenX + cx
    screen_y = screenY + cy
    return screen_x, screen_y

def click_point(x, y, duration=0.12):
    pyautogui.moveTo(x, y, duration=duration)
    pyautogui.click()
    time.sleep(0.12)

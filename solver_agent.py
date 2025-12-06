# solver_agent.py
# Gemini Vision + OCR fallback for google-generativeai >=1.2.0
import io, json, re
import pytesseract
from PIL import Image
import google.generativeai as genai
from config import GEMINI_API_KEY, MODEL_ID

# ---------- CONFIG ----------
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(MODEL_ID)

# ---------- helpers ----------
def _clean(s):
    if not s: return ""
    return re.sub(r"\s+", " ", s).strip()

def ask_gemini_for_bbox(img_bytes, instruction=None):
    if instruction is None:
        instruction = (
            "Read this screenshot of a question. Return ONLY valid JSON with fields:\n"
            "{\"answer_text\":\"...\",\"bbox\":[x1,y1,x2,y2]}\n"
            "Coordinates must be normalized between 0 and 1 (fractions of image width/height)."
        )
    try:
        resp = model.generate_content(
            [
                instruction,
                {"mime_type": "image/png", "data": img_bytes}
            ]
        )
        raw = getattr(resp, "text", None) or ""
        if not raw:
            return None
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        return parsed
    except Exception as e:
        print("[Gemini Error]:", e)
        return None

def ocr_bbox(img_bytes, answer_text):
    try:
        pil = Image.open(io.BytesIO(img_bytes))
        data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT)
        tokens = [t for t in re.split(r'\W+', answer_text.lower()) if t]
        if not tokens:
            return None
        boxes=[]
        n = len(data['text'])
        for i in range(n):
            txt = (data['text'][i] or "").strip().lower()
            conf = data['conf'][i]
            try:
                conf_i = int(conf)
            except:
                conf_i = -1
            if conf_i < 30 or not txt:
                continue
            for tk in tokens:
                if tk in txt:
                    x = int(data['left'][i]); y = int(data['top'][i])
                    w = int(data['width'][i]); h = int(data['height'][i])
                    boxes.append((x,y,x+w,y+h))
                    break
        if not boxes:
            return None
        x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
        W,H = pil.size
        return [x1/W, y1/H, x2/W, y2/H]
    except Exception as e:
        print("[OCR error]:", e)
        return None

def solve_image_for_bbox(img_bytes):
    """
    Returns dict {'answer_text': str, 'bbox': [x1,y1,x2,y2]} or None.
    """
    parsed = ask_gemini_for_bbox(img_bytes)
    if parsed and 'answer_text' in parsed:
        ans = _clean(parsed['answer_text'])
        bbox = parsed.get('bbox')
        if bbox:
            return {"answer_text": ans, "bbox": bbox}
        # fallback: OCR-based bbox
        ob = ocr_bbox(img_bytes, ans)
        return {"answer_text": ans, "bbox": ob}
    # fallback only OCR -> try to extract text and ask text model? skip for now
    return None

def ask_gemini_for_text(text, instruction=None):
    """
    Sends a text query to Gemini and returns the text response.
    """
    if instruction is None:
        instruction = "Please analyze the following text and provide a comprehensive response:"

    try:
        resp = model.generate_content([instruction, text])
        return getattr(resp, "text", None) or ""
    except Exception as e:
        print("[Gemini Error]:", e)
        return f"Error communicating with Gemini: {e}"

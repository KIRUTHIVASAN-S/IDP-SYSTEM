import cv2 as cv
import numpy as np
import pytesseract
import re

# Tesseract Path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ----------------------------------
# PREPROCESSING (HIGH ACCURACY)
# ----------------------------------
def preprocess(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Resize (improves OCR accuracy)
    gray = cv.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv.INTER_CUBIC)

    # Sharpen image
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv.filter2D(gray, -1, kernel)

    # Binary threshold
    _, thresh = cv.threshold(sharp, 150, 255, cv.THRESH_BINARY)

    return thresh


# ----------------------------------
# OCR FUNCTION
# ----------------------------------
def run_ocr(img):
    config = r'--oem 3 --psm 6 -l eng'
    text = pytesseract.image_to_string(img, config=config)
    return text


# ----------------------------------
# FIELD EXTRACTION (ROBUST)
# ----------------------------------
def extract_fields(text):
    data = {
        "invoice_number": None,
        "date": None,
        "amount": None
    }

    clean = text.lower()

    # Invoice Number (handles OCR errors like "teoice")
    match = re.findall(r'(?:invoice|inv|teoice)[^\d]*(\d{5,})', clean)
    if match:
        data["invoice_number"] = match[0]

    # Date
    match = re.findall(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', clean)
    if match:
        data["date"] = match[0]

    # Amount (improved logic)
    amounts = re.findall(r'\d+\.\d{2}', clean)

    if amounts:
    # Take highest value (usually total)
       data["amount"] = max(amounts, key=lambda x: float(x))

    return data


# ----------------------------------
# MAIN PIPELINE
# ----------------------------------
def process_image(file_bytes):
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv.imdecode(nparr, cv.IMREAD_COLOR)

        if img is None:
            return {"status": "error", "message": "Invalid image"}

        # Step 1: preprocess
        processed = preprocess(img)

        # Step 2: OCR
        text = run_ocr(processed)

        # Debug print (VERY IMPORTANT)
        print("\n===== OCR OUTPUT =====\n")
        print(text)
        print("\n======================\n")

        # Step 3: extract fields
        data = extract_fields(text)

        print("\n[EXTRACTED DATA]\n", data)

        return {
            "status": "success",
            "text_sample": text[:200],
            "data": data
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
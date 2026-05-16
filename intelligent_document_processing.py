# -*- coding: utf-8 -*-

import cv2 as cv
import numpy as np
import os
import kagglehub
import pytesseract
import re
import json

# ----------------------------------
# Set Tesseract Path (Windows)
# ----------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ----------------------------------
# Download Dataset
# ----------------------------------
dataset_path = kagglehub.dataset_download(
    "osamahosamabdellatif/high-quality-invoice-images-for-ocr"
)
print("[INFO] Dataset downloaded at:", dataset_path)

# ----------------------------------
# Preprocessing Function
# ----------------------------------
def preprocess_document(image_path, save_path):
    img = cv.imread(image_path)

    if img is None:
        print("[ERROR] Cannot read:", image_path)
        return None

    img = cv.resize(img, None, fx=1.5, fy=1.5, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    thresh = cv.adaptiveThreshold(
        blur, 255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY,
        11, 2
    )

    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)

    # Deskew
    coords = np.column_stack(np.where(cleaned > 0))
    if len(coords) > 0:
        angle = cv.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle

        (h, w) = cleaned.shape
        M = cv.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        cleaned = cv.warpAffine(
            cleaned, M, (w, h),
            flags=cv.INTER_CUBIC,
            borderMode=cv.BORDER_REPLICATE
        )

    cv.imwrite(save_path, cleaned)
    return cleaned

# ----------------------------------
# Structured Data Extraction
# ----------------------------------
def extract_invoice_fields(text):
    data = {}

    invoice_no = re.findall(r'Invoice[\s:]*([A-Za-z0-9-]+)', text, re.IGNORECASE)
    data["invoice_number"] = invoice_no[0] if invoice_no else "Not Found"

    date = re.findall(r'(\d{2}[/-]\d{2}[/-]\d{4})', text)
    data["date"] = date[0] if date else "Not Found"

    amount = re.findall(r'(?:Total|Amount)[^\d]*(\d+\.\d{2})', text, re.IGNORECASE)
    data["amount"] = amount[0] if amount else "Not Found"

    return data

# ----------------------------------
# Process Images
# ----------------------------------
output_dir = "processed_invoices"
os.makedirs(output_dir, exist_ok=True)

limit = 500
count = 0
all_results = []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.lower().endswith((".png", ".jpg", ".jpeg")):

            input_path = os.path.join(root, file)
            safe_name = input_path.replace(dataset_path, "").replace("\\", "_").replace("/", "_")
            output_path = os.path.join(output_dir, safe_name)

            processed_img = preprocess_document(input_path, output_path)

            if processed_img is not None:
                text = pytesseract.image_to_string(processed_img)
                structured = extract_invoice_fields(text)

                structured["file"] = file
                all_results.append(structured)

                count += 1
                print(f"[OK] {count}/{limit}: {file}")

            if count >= limit:
                break
    if count >= limit:
        break

print("[DONE] Processed:", count)

# ----------------------------------
# Save JSON Output
# ----------------------------------
with open("invoice_data.json", "w") as f:
    json.dump(all_results, f, indent=4)

print("[INFO] JSON saved as invoice_data.json")

# ----------------------------------
# Show Sample Comparison
# ----------------------------------
if len(all_results) > 0:
    sample_file = all_results[0]["file"]

    # Find original file again
    for root, dirs, files in os.walk(dataset_path):
        if sample_file in files:
            original_path = os.path.join(root, sample_file)
            break

    processed_path = os.path.join(output_dir, original_path.replace(dataset_path, "").replace("\\", "_").replace("/", "_"))

    raw_img = cv.imread(original_path, cv.IMREAD_GRAYSCALE)
    processed_img = cv.imread(processed_path, cv.IMREAD_GRAYSCALE)

    raw_text = pytesseract.image_to_string(raw_img)
    processed_text = pytesseract.image_to_string(processed_img)

    print("\n[RAW TEXT SAMPLE]\n", raw_text[:500])
    print("\n[PROCESSED TEXT SAMPLE]\n", processed_text[:500])

    cv.imshow("Processed Invoice", processed_img)
    cv.waitKey(0)
    cv.destroyAllWindows()
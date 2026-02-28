import pytesseract
import cv2
import re
import os
import numpy as np

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_data_from_image(image_path):
    if not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
        return None, "ERROR: Tesseract OCR is missing."

    try:
        stream = open(image_path, "rb")
        bytes = bytearray(stream.read())
        numpyarray = np.asarray(bytes, dtype=np.uint8)
        img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)

        if img is None: return None, "Invalid Image"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, lang='eng+vie') 
        text_lower = text.lower()
        
        data = {}
        def find_val(keywords, default):
            for kw in keywords:
                match = re.search(rf'{kw}.*?[:=]?\s*(\d+\.?\d*)', text_lower)
                if match: 
                    try: return float(match.group(1))
                    except: pass
            return default

        data['age'] = find_val(['age', 'tuoi'], 0)
        if data['age'] > 1900: data['age'] = 2026 - data['age']

        data['trestbps'] = find_val(['bp', 'blood pressure', 'huyet ap'], 0)
        data['chol'] = find_val(['chol', 'cholesterol', 'mo mau'], 0)
        data['thalach'] = find_val(['heart rate', 'hr', 'nhip tim'], 0)
        data['oldpeak'] = find_val(['st depression', 'oldpeak'], 0)
        
        return data, text
    except Exception as e:
        return None, f"OCR Error: {str(e)}"
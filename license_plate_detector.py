# license_plate_detector.py
import cv2
import pytesseract
import pandas as pd
import datetime
import os
import re
import sys

# -----------------------------
# Configuration (EDIT THIS)
# -----------------------------
# IMPORTANT: This must point to the Tesseract executable (tesseract.exe), NOT the installer.
# Typical installation path on Windows: "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
# If you added Tesseract to PATH during install, you can comment the next line out
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Camera index (0 usually built-in / default webcam). Change to 1,2... if you have multiple devices.
CAMERA_INDEX = 0

# CSV output
CSV_FILE = "detected_plates.csv"

# Haar cascade included with OpenCV (Russian plate cascade often works reasonably well)
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

# -----------------------------
# Helpers
# -----------------------------
def sanitize_text(text: str) -> str:
    """Keep only alphanumeric and common plate characters, uppercase, strip whitespace."""
    if not text:
        return ""
    # remove non-printable, then keep letters/numbers/space/hyphen
    text = re.sub(r"[^A-Za-z0-9\- ]+", "", text)
    return text.strip().upper()

def ensure_csv(csv_path: str):
    if not os.path.exists(csv_path):
        df = pd.DataFrame(columns=["PlateNumber", "Time"])
        df.to_csv(csv_path, index=False)

# -----------------------------
# Init
# -----------------------------
if not os.path.exists(CASCADE_PATH):
    print(f"Error: cascade not found at {CASCADE_PATH}")
    sys.exit(1)

plate_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if plate_cascade.empty():
    print("Error: failed to load cascade classifier.")
    sys.exit(1)

ensure_csv(CSV_FILE)
seen_plates = set()

# -----------------------------
# Start webcam
# -----------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"Error: Could not open webcam index {CAMERA_INDEX}.")
    print("Try changing CAMERA_INDEX or check camera permissions.")
    sys.exit(1)

print("Press 'q' to quit. Press 's' to save current frame (debug).")

# -----------------------------
# Main loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Warning: empty frame, retrying...")
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect plates (scaleFactor, minNeighbors tuned - adjust if too many/too few detections)
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 20))

    for (x, y, w, h) in plates:
        # Expand ROI a little to include border
        pad_x = int(w * 0.05)
        pad_y = int(h * 0.10)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame.shape[1], x + w + pad_x)
        y2 = min(frame.shape[0], y + h + pad_y)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        plate_roi = frame[y1:y2, x1:x2]

        # Preprocess ROI for better OCR
        roi_gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
        # Resize (larger helps OCR)
        scale = 2
        roi_gray = cv2.resize(roi_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # Bilateral or Gaussian blur to reduce noise, then adaptive threshold
        roi_gray = cv2.bilateralFilter(roi_gray, 9, 75, 75)
        _, roi_thresh = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # OCR: use psm 7 (single text line) and OEM 3 (default)
        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-'
        try:
            raw_text = pytesseract.image_to_string(roi_thresh, config=custom_config)
        except Exception as e:
            raw_text = ""
            print("Tesseract error:", e)

        text = sanitize_text(raw_text)

        if text:
            # Show text on frame
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

            # Save only if new plate
            if text not in seen_plates:
                seen_plates.add(text)
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                new_row = pd.DataFrame([[text, now]], columns=["PlateNumber", "Time"])
                try:
                    new_row.to_csv(CSV_FILE, mode='a', header=False, index=False)
                    print(f"Saved Plate: {text} at {now}")
                except Exception as e:
                    print("Failed to write CSV:", e)

    # Display
    cv2.imshow("License Plate Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Save debug frame
        debug_name = f"debug_frame_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(debug_name, frame)
        print(f"Saved debug frame: {debug_name}")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Exited cleanly.")
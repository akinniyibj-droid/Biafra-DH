import csv
import glob
import os
import re
from PIL import Image, ImageOps
import pytesseract

csv_path = "_data/dh_project.csv"

with open(csv_path, "r", encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))

header = rows[0]
if "object_transcript" not in header:
    header.append("object_transcript")

id_col = header.index("objectid")
trans_col = header.index("object_transcript")

def clean_ocr_text(text):
    text = re.sub(r"-\s*\n\s*", "", text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    cleaned = [re.sub(r"\s*\n\s*", " ", p) for p in paragraphs]
    return "\n\n".join(cleaned)

updated = 0
for i in range(1, len(rows)):
    row = rows[i]
    while len(row) <= trans_col:
        row.append("")

    obj_id = row[id_col].strip()
    match = re.search(r"(\d+)$", obj_id)
    if not match or int(match.group(1)) < 21:
        continue

    matches = [
        p for p in glob.glob(os.path.join("objects", f"{obj_id}.*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    ]

    if matches:
        img_path = matches[0]
        print(f"OCR processing [{obj_id}]: {img_path}...")
        img = Image.open(img_path)
        gray = ImageOps.grayscale(img)
        raw_text = pytesseract.image_to_string(gray, config="--psm 3")
        row[trans_col] = clean_ocr_text(raw_text)
        updated += 1
    else:
        print(f"Skipping [{obj_id}]: no image file found matching objects/{obj_id}.*")

with open(csv_path, "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows(rows)

print(f"\nDone! Added OCR transcripts to {updated} records (starting from df_021) in {csv_path}.")

"""
PDF Annotation Extractor — Flask app
pikepdf + pypdfium2 + Tesseract OCR (Bengali + English)

Supports:
  - Single PDF upload
  - Folder upload (multiple PDFs at once)

Output columns: filename, page, label, text
"""

import os, io, re, csv, json, zipfile, tempfile
import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image, ImageEnhance
import pytesseract
from flask import (Flask, request, render_template,
                   send_file, redirect, url_for, flash)
from werkzeug.utils import secure_filename

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CSV_PATH   = os.path.join(OUTPUT_DIR, "annotations.csv")
JSON_PATH  = os.path.join(OUTPUT_DIR, "annotations.json")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Flask ──────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "pdf-annotator-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024   # 500 MB for folder uploads
ALLOWED_EXTENSIONS = {"pdf"}

def allowed_file(f: str) -> bool:
    return "." in f and f.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ── Constants ──────────────────────────────────────────────────────────────────
MARKUP_SUBTYPES  = {"/Highlight", "/Underline", "/Squiggly", "/StrikeOut", "/FreeText"}
RENDER_DPI       = 300
RENDER_SCALE     = RENDER_DPI / 72.0
V_PAD            = 4
H_PAD            = 2
PROXIMITY_MARGIN = 80


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(img: Image.Image) -> Image.Image:
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    if img.mode != "L":
        img = img.convert("L")
    arr = np.array(img, dtype=np.float32)
    if arr.mean() < 128:
        arr = 255.0 - arr
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo) * 255.0
    img = Image.fromarray(arr.astype(np.uint8))
    img = ImageEnhance.Contrast(img).enhance(3.0)
    img = ImageEnhance.Sharpness(img).enhance(2.5)
    if img.height < 80:
        f = max(2, 80 // max(img.height, 1))
        img = img.resize((img.width * f, img.height * f), Image.LANCZOS)
    return img


# ══════════════════════════════════════════════════════════════════════════════
# CROPPING
# ══════════════════════════════════════════════════════════════════════════════

def pdf_to_img_box(x0, y0_pdf, x1, y1_pdf, page_height,
                   h_pad=H_PAD, v_pad=V_PAD):
    top    = (page_height - y1_pdf) * RENDER_SCALE - v_pad * RENDER_SCALE
    bottom = (page_height - y0_pdf) * RENDER_SCALE + v_pad * RENDER_SCALE
    left   =  x0 * RENDER_SCALE    - h_pad * RENDER_SCALE
    right  =  x1 * RENDER_SCALE    + h_pad * RENDER_SCALE
    if right <= left or bottom <= top:
        return None
    return (int(max(0, left)), int(max(0, top)), int(right), int(bottom))


def do_crop(full_img, box):
    if box is None:
        return None
    W, H = full_img.size
    b = (box[0], box[1], min(W, box[2]), min(H, box[3]))
    if b[2] <= b[0] or b[3] <= b[1]:
        return None
    return full_img.crop(b)


# ══════════════════════════════════════════════════════════════════════════════
# OCR
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    if not text:
        return ""
    bengali = sum(1 for c in text if "\u0980" <= c <= "\u09FF")
    alpha   = sum(1 for c in text if c.isalpha())
    if alpha > 0 and bengali / alpha > 0.35:
        text = re.sub(r"^[ংঃঁ।\s\-_|\"\'.,;:!?0-9]+", "", text)
        text = re.sub(r"(?<![a-zA-Z])[a-zA-Z]{1,3}(?![a-zA-Z])", "", text)
    text = re.sub(r"[\"\']+$", "", text)
    text = re.sub(r"[|\\`~\[\]{}@#$%^&*_+=<>]", "", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def ocr_image(img: Image.Image, single_line: bool = True) -> str:
    processed = preprocess(img)
    psm_list  = [7, 13, 6] if single_line else [6, 7, 13]
    candidates = []
    for psm in psm_list:
        for lang in ("ben", "ben+eng"):
            try:
                raw = pytesseract.image_to_string(
                    processed, lang=lang, config=f"--psm {psm} --oem 1"
                )
                t = clean_text(re.sub(r"\n+", " ", raw).strip())
                if t:
                    candidates.append(t)
            except Exception:
                continue
    return max(candidates, key=len) if candidates else ""


# ══════════════════════════════════════════════════════════════════════════════
# LABEL DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def get_rect(annot) -> list | None:
    try:
        r = annot.get("/Rect")
        return [float(v) for v in r] if r else None
    except Exception:
        return None


def rects_are_near(a: list, b: list, margin: float) -> bool:
    ax0,ay0,ax1,ay1 = a
    bx0,by0,bx1,by1 = b
    bx0-=margin; by0-=margin; bx1+=margin; by1+=margin
    return not (ax1<bx0 or ax0>bx1 or ay1<by0 or ay0>by1)


def resolve_obj(ref):
    try:
        if isinstance(ref, pikepdf.Dictionary):
            return ref
        obj = ref.get_object()
        return obj if isinstance(obj, pikepdf.Dictionary) else None
    except Exception:
        return None


def build_label_maps(annots_raw: list):
    irt_map   = {}
    text_pool = []
    linked    = set()
    for idx, ref in enumerate(annots_raw):
        a = resolve_obj(ref)
        if a is None or str(a.get("/Subtype","")) != "/Text":
            continue
        contents = str(a.get("/Contents","")).strip()
        if not contents:
            continue
        irt_ref = a.get("/IRT")
        if irt_ref is not None:
            try:
                tid = irt_ref.objgen if hasattr(irt_ref,"objgen") else None
                if tid:
                    irt_map[tid] = contents
                    linked.add(idx)
                    continue
            except Exception:
                pass
        rect = get_rect(a)
        if rect:
            text_pool.append({"rect": rect, "contents": contents, "idx": idx})
    return irt_map, text_pool, linked


def get_label(annot_ref, annot, markup_idx, irt_map, text_pool, used) -> str:
    # 1. /Contents on markup
    c = str(annot.get("/Contents","")).strip()
    if c:
        return c
    # 2. /IRT reverse lookup
    try:
        oid = annot_ref.objgen if hasattr(annot_ref,"objgen") else None
        if oid and oid in irt_map:
            return irt_map[oid]
    except Exception:
        pass
    markup_rect = get_rect(annot)
    if not markup_rect or not text_pool:
        return ""
    # 3. Spatial proximity
    for e in text_pool:
        if e["idx"] in used:
            continue
        if rects_are_near(e["rect"], markup_rect, PROXIMITY_MARGIN):
            used.add(e["idx"])
            return e["contents"]
    # 4. Array adjacency
    for e in text_pool:
        if e["idx"] in used:
            continue
        if abs(e["idx"] - markup_idx) <= 2:
            used.add(e["idx"])
            return e["contents"]
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# MARKUP TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def quads_to_rects(qp: list) -> list:
    rects = []
    for i in range(0, len(qp)-7, 8):
        xs = qp[i:i+8:2]; ys = qp[i+1:i+8:2]
        rects.append((min(xs), min(ys), max(xs), max(ys)))
    return rects


def extract_markup_text(full_img, annot, page_height: float) -> str:
    rect_obj = annot.get("/Rect")
    annot_h  = float(rect_obj[3]) - float(rect_obj[1]) if rect_obj else 0

    quad_obj = annot.get("/QuadPoints")
    if quad_obj and len(quad_obj) >= 8:
        qp = [float(v) for v in quad_obj]
        chunks = []
        for (x0,y0,x1,y1) in quads_to_rects(qp):
            region = do_crop(full_img, pdf_to_img_box(x0,y0,x1,y1,page_height))
            if region:
                t = ocr_image(region, single_line=True)
                if t:
                    chunks.append(t)
        if chunks:
            return " ".join(chunks)

    if rect_obj:
        x0,y0,x1,y1 = [float(v) for v in rect_obj]
        region = do_crop(full_img, pdf_to_img_box(x0,y0,x1,y1,page_height))
        if region:
            return ocr_image(region, single_line=annot_h<=25)

    return ""


# ══════════════════════════════════════════════════════════════════════════════
# CORE EXTRACTION — single PDF
# ══════════════════════════════════════════════════════════════════════════════

def extract_annotations(pdf_path: str, filename: str = None) -> list:
    """
    Extract all markup annotations from one PDF.
    Returns list of dicts: {filename, page, label, text}
    """
    if filename is None:
        filename = os.path.basename(pdf_path)

    annotations = []
    doc_pk     = pikepdf.open(pdf_path)
    doc_pdfium = pdfium.PdfDocument(pdf_path)

    for page_idx in range(len(doc_pk.pages)):
        page_pk     = doc_pk.pages[page_idx]
        page_pdfium = doc_pdfium[page_idx]

        if "/Annots" not in page_pk:
            continue

        page_height = float(page_pk.mediabox[3])
        annots_raw  = list(page_pk["/Annots"])

        irt_map, text_pool, _ = build_label_maps(annots_raw)
        used = set()

        bitmap   = page_pdfium.render(scale=RENDER_SCALE)
        full_img = bitmap.to_pil()

        for markup_idx, annot_ref in enumerate(annots_raw):
            annot = resolve_obj(annot_ref)
            if annot is None:
                continue
            try:
                subtype = str(annot.get("/Subtype",""))
                if subtype == "/Text" or subtype not in MARKUP_SUBTYPES:
                    continue

                label = get_label(annot_ref, annot, markup_idx,
                                  irt_map, text_pool, used)
                text  = extract_markup_text(full_img, annot, page_height)

                annotations.append({
                    "filename": filename,
                    "page"    : page_idx + 1,
                    "label"   : label,
                    "text"    : text,
                })
            except Exception:
                continue

    doc_pdfium.close()
    doc_pk.close()
    return annotations


# ══════════════════════════════════════════════════════════════════════════════
# FILE OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def save_files(annotations: list) -> None:
    """
    Save annotations to CSV and JSON.

    CSV  — flat table: filename, page, label, text  (UTF-8 BOM for Excel)
    JSON — nested by filename:
           {
             "1234.pdf": [
               {"page": 1, "label": "FAC", "text": "..."},
               ...
             ],
             "5678.pdf": [ ... ]
           }
    """
    # ── CSV: flat table ────────────────────────────────────────────────────
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "page", "label", "text"])
        w.writeheader()
        w.writerows(annotations)

    # ── JSON: grouped by filename ──────────────────────────────────────────
    grouped = {}
    for ann in annotations:
        fname = ann["filename"]
        if fname not in grouped:
            grouped[fname] = []
        grouped[fname].append({
            "page" : ann["page"],
            "label": ann["label"],
            "text" : ann["text"],
        })

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(grouped, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET", "POST"])
def index():
    annotations  = None
    error        = None
    processed    = []   # list of filenames processed

    if request.method == "POST":
        mode = request.form.get("mode", "single")   # "single" or "folder"

        # ── Collect uploaded files ─────────────────────────────────────────
        if mode == "folder":
            files = request.files.getlist("folder_files")
        else:
            f = request.files.get("pdf_file")
            files = [f] if f else []

        # Filter to valid PDFs only
        pdf_files = [f for f in files
                     if f and f.filename and allowed_file(f.filename)]

        if not pdf_files:
            return render_template("index.html",
                                   error="No valid PDF files found.")

        # ── Save uploads & extract ─────────────────────────────────────────
        all_annotations = []
        errors          = []

        for file in pdf_files:
            safe_name = secure_filename(file.filename)
            # Keep original name for display (strip path separators)
            display_name = os.path.basename(file.filename.replace("\\", "/"))
            pdf_path  = os.path.join(UPLOAD_DIR, safe_name)
            file.save(pdf_path)

            try:
                annots = extract_annotations(pdf_path, filename=display_name)
                all_annotations.extend(annots)
                processed.append(display_name)
            except Exception as exc:
                errors.append(f"{display_name}: {exc}")

        if not all_annotations and errors:
            return render_template("index.html",
                                   error="Errors: " + "; ".join(errors))

        save_files(all_annotations)
        annotations = all_annotations

        return render_template("index.html",
                               annotations=annotations,
                               processed=processed,
                               count=len(annotations),
                               error="; ".join(errors) if errors else None)

    return render_template("index.html")


@app.route("/download/csv")
def download_csv():
    if not os.path.exists(CSV_PATH):
        flash("No CSV yet — upload PDFs first.")
        return redirect(url_for("index"))
    return send_file(CSV_PATH, as_attachment=True,
                     download_name="annotations.csv")


@app.route("/download/json")
def download_json():
    if not os.path.exists(JSON_PATH):
        flash("No JSON yet — upload PDFs first.")
        return redirect(url_for("index"))
    return send_file(JSON_PATH, as_attachment=True,
                     download_name="annotations.json")


if __name__ == "__main__":
    app.run(debug=True, port=5000)

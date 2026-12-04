# ================================================================
# DermaVision — FastAPI backend (FINAL)
# EfficientNetB0 + Grad-CAM + PDF + Chatbot + Excel log
#
# Excel logging uses ONE pending file at most. Rows written while the
# main Excel is locked accumulate in DermaVision_Scans_pending.xlsx,
# which merges back into DermaVision_Scans.xlsx automatically as soon
# as the main file becomes writable again.
# ================================================================
#
# Install:
#   python -m pip install fastapi uvicorn python-multipart tensorflow
#                      pillow numpy pandas matplotlib reportlab openpyxl
#
# Run:
#   python api.py
# ================================================================

import os
import io
import re
import json
import base64
import socket
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side


# ================================================================
# DEBUG FLAG
# ================================================================

DEBUG = os.environ.get("DV_DEBUG", "1") == "1"


def dprint(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)


# ================================================================
# PATHS
# ================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "efficientnetb0_balanced_best.keras")

RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRADCAM_DIR = os.path.join(RESULTS_DIR, "gradcam")
REPORT_DIR = os.path.join(RESULTS_DIR, "patient_reports")
HISTORY_DIR = os.path.join(RESULTS_DIR, "history")

for _d in (GRADCAM_DIR, REPORT_DIR, HISTORY_DIR):
    os.makedirs(_d, exist_ok=True)

EXCEL_PATH = os.path.join(HISTORY_DIR, "DermaVision_Scans.xlsx")
PENDING_EXCEL_PATH = os.path.join(HISTORY_DIR, "DermaVision_Scans_pending.xlsx")


# ================================================================
# CLASS INFORMATION
# ================================================================

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_LABELS = {
    "akiec": "Actinic keratoses / Bowen's disease",
    "bcc":   "Basal cell carcinoma",
    "bkl":   "Benign keratosis-like lesion",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic nevi",
    "vasc":  "Vascular lesion",
}

CLASS_RISK = {
    "akiec": "medium",
    "bcc":   "high",
    "bkl":   "low",
    "df":    "low",
    "mel":   "high",
    "nv":    "low",
    "vasc":  "low",
}

CLASS_SHORT_INFO = {
    "akiec": "A sun-related keratinizing skin lesion. Clinical examination is required for confirmation.",
    "bcc":   "A common type of skin cancer arising from basal cells. A healthcare professional should evaluate suspicious lesions.",
    "bkl":   "A group of benign keratosis-like lesions. Clinical assessment may be needed to distinguish similar lesions.",
    "df":    "A commonly benign fibrous skin lesion. A clinician can determine whether further examination is appropriate.",
    "mel":   "Melanoma is a potentially serious skin cancer. Suspicious lesions require professional medical evaluation.",
    "nv":    "Melanocytic nevi are commonly known as moles. Changes in a mole should be assessed by a healthcare professional.",
    "vasc":  "A vascular skin lesion associated with blood vessels. Clinical examination is recommended when diagnosis is uncertain.",
}


CLASS_KNOWLEDGE = {
    "akiec": {
        "name": "Actinic keratoses / Bowen's disease",
        "summary": (
            "Actinic keratoses (AK) are rough, scaly patches on the skin "
            "caused by years of sun exposure. Bowen's disease is a very "
            "early form of skin cancer that stays on the skin surface."
        ),
        "appearance": (
            "Often appear as dry, rough, or scaly spots — pink, red, or "
            "brown in colour. They may itch, burn, or feel tender."
        ),
        "risk": "medium",
        "action": (
            "Should be examined by a dermatologist. Treatment options "
            "include cryotherapy, topical creams, or minor surgery."
        ),
    },
    "bcc": {
        "name": "Basal cell carcinoma",
        "summary": (
            "Basal cell carcinoma (BCC) is the most common form of skin "
            "cancer. It grows slowly and rarely spreads to other parts "
            "of the body, but can damage nearby tissue if untreated."
        ),
        "appearance": (
            "Usually a shiny, pearly bump or a pink scaly patch. Sometimes "
            "a sore that bleeds, crusts, or refuses to heal."
        ),
        "risk": "high",
        "action": (
            "Requires professional evaluation. Treatment is usually "
            "surgical removal and is highly effective when caught early."
        ),
    },
    "bkl": {
        "name": "Benign keratosis-like lesion",
        "summary": (
            "Benign keratosis-like lesions (BKL) are non-cancerous skin "
            "growths. They include seborrheic keratoses, solar lentigines, "
            "and lichen-planus-like keratoses."
        ),
        "appearance": (
            "Waxy, scaly, or slightly raised patches. Colour ranges from "
            "light tan to dark brown or black. They look 'stuck on' the skin."
        ),
        "risk": "low",
        "action": (
            "Usually harmless. A dermatologist can confirm the diagnosis "
            "if a lesion changes in size, colour, or shape."
        ),
    },
    "df": {
        "name": "Dermatofibroma",
        "summary": (
            "Dermatofibroma (DF) is a common, benign fibrous nodule that "
            "usually appears on the legs. It is caused by a minor injury "
            "to the skin."
        ),
        "appearance": (
            "A small, firm, reddish-brown bump that dimples inward when "
            "pinched from the sides. Usually less than 1 cm."
        ),
        "risk": "low",
        "action": (
            "Typically no treatment is needed. Removal is optional and "
            "usually for cosmetic reasons."
        ),
    },
    "mel": {
        "name": "Melanoma",
        "summary": (
            "Melanoma is the most serious form of skin cancer. It begins "
            "in melanocytes — the cells that produce skin pigment. It can "
            "spread quickly if not treated early."
        ),
        "appearance": (
            "Usually a new or changing mole. Follow the ABCDE rule: "
            "Asymmetry, irregular Border, multiple Colours, Diameter > 6mm, "
            "and Evolving (changing) over time."
        ),
        "risk": "high",
        "action": (
            "Urgent dermatological evaluation is required. Early detection "
            "dramatically improves the outcome."
        ),
    },
    "nv": {
        "name": "Melanocytic nevi",
        "summary": (
            "Melanocytic nevi (NV) are commonly known as moles. They are "
            "benign clusters of pigment-producing cells and are extremely "
            "common — most adults have 10 to 40."
        ),
        "appearance": (
            "Small, uniform brown, tan, or pink spots. Round or oval with "
            "smooth, well-defined borders. Usually less than 6 mm."
        ),
        "risk": "low",
        "action": (
            "Generally harmless. See a doctor if a mole changes in size, "
            "shape, colour, or starts to bleed or itch (ABCDE warning signs)."
        ),
    },
    "vasc": {
        "name": "Vascular lesion",
        "summary": (
            "Vascular lesions (VASC) are abnormalities of blood vessels in "
            "the skin. They include hemangiomas, angiokeratomas, and "
            "pyogenic granulomas."
        ),
        "appearance": (
            "Red, purple, or blue patches or bumps. Colour often fades "
            "when pressed (blanching)."
        ),
        "risk": "low",
        "action": (
            "Most are benign. A doctor should evaluate any lesion that "
            "bleeds spontaneously or grows rapidly."
        ),
    },
}


# ================================================================
# LOAD MODEL
# ================================================================

print("Loading DermaVision model...")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded:", model.name)
print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)

if DEBUG:
    print("Model layer order:")
    for i, layer in enumerate(model.layers):
        print(f"  [{i}] {type(layer).__name__:35s} {layer.name}")


# ================================================================
# DETERMINISTIC INFERENCE MODEL
# ================================================================

_AUGMENTATION_TYPES = (
    tf.keras.layers.RandomFlip,
    tf.keras.layers.RandomRotation,
    tf.keras.layers.RandomZoom,
    tf.keras.layers.RandomTranslation,
    tf.keras.layers.RandomContrast,
    tf.keras.layers.RandomBrightness,
    tf.keras.layers.RandomCrop,
    tf.keras.layers.RandomWidth,
    tf.keras.layers.RandomHeight,
)


def _is_augmentation_block(layer):
    if isinstance(layer, _AUGMENTATION_TYPES):
        return True
    if isinstance(layer, tf.keras.Sequential):
        if any(isinstance(l, _AUGMENTATION_TYPES) for l in layer.layers):
            return True
    return False


def _build_inference_model(full_model):
    x = full_model.inputs[0]
    for layer in full_model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if _is_augmentation_block(layer):
            dprint("Skipping augmentation layer:", layer.name)
            continue
        x = layer(x, training=False)
    return tf.keras.Model(
        inputs=full_model.inputs,
        outputs=x,
        name="dermavision_inference",
    )


inference_model = _build_inference_model(model)
print("Inference model ready. Output:", inference_model.output_shape)


# ================================================================
# PREPROCESSING — MATCHES MODULE 06 EXACTLY
# ================================================================

def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize(
        (224, 224),
        Image.Resampling.NEAREST,
    )
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


# ================================================================
# INPUT VALIDATION — Reject non-skin images
# ================================================================

def _is_skin_image(pil_image, min_ratio=0.15):
    """
    Heuristic check: does the image contain a reasonable amount of skin?
    Converts to YCbCr and checks for standard skin-tone Cb/Cr ranges.
    """
    img = pil_image.convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)
    
    # Convert RGB to YCbCr manually (avoids cv2 dependency)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y  =  0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 128

    # Common skin-tone heuristic thresholds
    skin_mask = (
        (y > 80) & 
        (cb >= 77) & (cb <= 127) & 
        (cr >= 133) & (cr <= 173)
    )
    
    skin_ratio = np.sum(skin_mask) / skin_mask.size
    dprint(f"Validation: Skin pixel ratio = {skin_ratio:.2%}")
    
    return skin_ratio >= min_ratio


def _is_valid_lesion_image(pil_image, predicted_class, confidence, probs):
    """
    Two-stage validation:
    1. Skin ratio check (image must contain skin)
    2. Model uncertainty check (model must not be wildly uncertain)
    """
    if not _is_skin_image(pil_image):
        return False, "The uploaded image does not appear to contain human skin. Please upload a clear photo of a skin lesion."

    # Reject if the model is completely guessing (all classes ~14.2%)
    # max_confidence < 25% means the model is basically outputting noise.
    if confidence < 0.25:
        return False, "The image is too ambiguous for the model. Please upload a clearer, well-lit image of the skin lesion."

    return True, "Valid"


# ================================================================
# PREDICTION
# ================================================================

def predict(image_array):
    tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
    output = inference_model(tensor, training=False)

    if isinstance(output, dict):
        output = next(iter(output.values()))
    if isinstance(output, (list, tuple)):
        output = output[0]

    raw = np.asarray(output[0].numpy(), dtype=np.float32).reshape(-1)

    if raw.shape[0] != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {raw.shape[0]} outputs, expected {len(CLASS_NAMES)}"
        )

    looks_like_probs = (
        np.all(raw >= 0) and
        np.all(raw <= 1.0) and
        np.isclose(float(np.sum(raw)), 1.0, atol=1e-3)
    )

    if looks_like_probs:
        probs = raw
        output_kind = "probabilities"
    else:
        probs = tf.nn.softmax(raw).numpy()
        output_kind = "logits"

    probs = probs.astype(np.float32)
    probs = probs / float(np.sum(probs))

    idx = int(np.argmax(probs))
    predicted_class = CLASS_NAMES[idx]
    confidence = float(probs[idx])

    dprint("\n========== MODEL RESULT ==========")
    dprint("Model output kind :", output_kind)
    dprint("Prediction        :", predicted_class)
    dprint("Confidence        :", confidence)
    dprint("==================================\n")

    return predicted_class, confidence, probs


# ================================================================
# GRAD-CAM — MATCHES MODULE 06
# ================================================================

def _is_conv(layer):
    return isinstance(layer, (
        tf.keras.layers.Conv2D,
        tf.keras.layers.DepthwiseConv2D,
        tf.keras.layers.SeparableConv2D,
    ))


def _locate_backbone(outer_model):
    for layer in outer_model.layers:
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name.lower():
            return layer
    for layer in outer_model.layers:
        if isinstance(layer, tf.keras.Model):
            if any(_is_conv(l) for l in layer.layers):
                return layer
    return None


def _forward_before_backbone(outer_model, backbone, image_tensor):
    x = image_tensor
    for layer in outer_model.layers:
        if layer is backbone:
            break
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x, training=False)
    return x


def _forward_after_backbone(outer_model, backbone, backbone_output_tensor):
    x = backbone_output_tensor
    found = False
    for layer in outer_model.layers:
        if layer is backbone:
            found = True
            continue
        if not found:
            continue
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x, training=False)
    return x


def _postprocess_heatmap(heatmap):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all():
        return None

    mx = float(np.max(heatmap))
    if mx <= 0:
        return None

    heatmap = np.clip(heatmap / mx, 0.0, 1.0)

    raw = np.uint8(heatmap * 255.0)
    smooth = Image.fromarray(raw, mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.2)
    )
    heatmap = np.asarray(smooth, dtype=np.float32) / 255.0

    low = float(np.percentile(heatmap, 60))
    high = float(np.percentile(heatmap, 99.5))
    if high > low:
        heatmap = np.clip((heatmap - low) / (high - low), 0.0, 1.0)

    return heatmap.astype(np.float32)


def _overlay_heatmap(original_pil, heatmap):
    import matplotlib.cm as cm

    original = original_pil.convert("RGB")
    model_image = original.resize((224, 224), Image.Resampling.NEAREST)

    hm_img = Image.fromarray(
        np.uint8(np.clip(heatmap, 0, 1) * 255.0), mode="L",
    ).resize((224, 224), Image.Resampling.BILINEAR)

    hm = np.asarray(hm_img, dtype=np.float32) / 255.0
    colored = np.uint8(cm.jet(hm)[:, :, :3] * 255.0)
    color = Image.fromarray(colored, mode="RGB").convert("RGBA")

    alpha = np.clip((hm - 0.18) / 0.82, 0, 1) * 155.0
    color.putalpha(Image.fromarray(np.uint8(alpha), mode="L"))

    overlay_224 = Image.alpha_composite(
        model_image.convert("RGBA"), color,
    ).convert("RGB")

    return overlay_224.resize(original.size, Image.Resampling.BILINEAR)


def make_gradcam(image_array, class_index, original_pil):
    m = inference_model

    backbone = _locate_backbone(m)
    if backbone is None:
        raise RuntimeError("Nested EfficientNet backbone not found")

    try:
        top_conv = backbone.get_layer("top_conv")
    except Exception:
        convs = [l for l in backbone.layers if _is_conv(l)]
        if not convs:
            raise RuntimeError("No convolutional layer in backbone")
        top_conv = convs[-1]

    dprint(f"Grad-CAM: backbone={backbone.name}, target={top_conv.name}")

    gradcam_sub = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=top_conv.output,
        name="dermavision_gradcam_sub",
    )

    tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        backbone_input = _forward_before_backbone(m, backbone, tensor)
        conv_outputs = gradcam_sub(backbone_input, training=False)
        tape.watch(conv_outputs)

        x = conv_outputs
        for name in ("top_bn", "top_activation", "avg_pool"):
            try:
                layer = backbone.get_layer(name)
                x = layer(x, training=False)
            except Exception:
                continue

        predictions = _forward_after_backbone(m, backbone, x)
        predictions = tf.convert_to_tensor(predictions, dtype=tf.float32)
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("No gradients for top_conv activations")

    pooled = tf.reduce_mean(grads, axis=(1, 2))[0]
    conv_first = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_first * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0).numpy()

    if heatmap.max() <= 0:
        raise RuntimeError("Empty Grad-CAM heatmap")

    heatmap = heatmap / heatmap.max()
    heatmap = _postprocess_heatmap(heatmap)
    if heatmap is None:
        raise RuntimeError("Heatmap postprocessing failed")

    overlay = _overlay_heatmap(original_pil, heatmap)
    return overlay, heatmap


# ================================================================
# HELPERS
# ================================================================

def pil_to_data_uri(img, fmt="JPEG", quality=92):
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def heatmap_to_data_uri(heatmap, target_size=None):
    import matplotlib.cm as cm

    heatmap = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    colored = np.uint8(cm.jet(heatmap)[:, :, :3] * 255.0)
    img = Image.fromarray(colored, mode="RGB")

    if target_size is not None:
        img = img.resize(target_size, Image.Resampling.BILINEAR)

    return pil_to_data_uri(img, fmt="PNG")


def _data_uri_to_pil(uri):
    if not uri or "," not in uri:
        return None
    try:
        b64 = uri.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:
        return None


def _safe(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "patient"))[:80] or "patient"


def _safe_to_csv(df, path):
    """Write CSV; warn instead of crashing if the file is locked."""
    try:
        df.to_csv(path, index=False)
        return True
    except PermissionError:
        print(
            f"[WARN] Cannot write {path} — the file is open in Excel or "
            "another program. Close it and the next scan will be recorded."
        )
        return False
    except Exception as e:
        print(f"[WARN] CSV write failed for {path}: {e}")
        return False


# ================================================================
# SCAN SAVING
# ================================================================

def save_scan(patient, prediction, probs, original, gradcam):
    pid = _safe(patient.get("patient_id", "patient"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    scan_id = f"{pid}_{stamp}"
    scan_dir = os.path.join(GRADCAM_DIR, scan_id)

    try:
        os.makedirs(scan_dir, exist_ok=True)

        orig_path = os.path.join(scan_dir, "original.jpg")
        original.convert("RGB").save(orig_path, format="JPEG", quality=95)

        cam_path = None
        if gradcam is not None:
            cam_path = os.path.join(scan_dir, "gradcam.jpg")
            gradcam.convert("RGB").save(cam_path, format="JPEG", quality=95)

        row = {
            "scan_id": scan_id,
            "patient_id": patient.get("patient_id", "N/A"),
            "patient_name": patient.get("name", "N/A"),
            "age": patient.get("age", "N/A"),
            "sex": patient.get("sex", "N/A"),
            "phone": patient.get("phone", ""),
            "email": patient.get("email", ""),
            "notes": patient.get("notes", ""),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "image_file": orig_path,
            "gradcam_file": cam_path or "",
            "predicted_class": prediction,
            "confidence": float(probs[np.argmax(probs)]),
        }
        for i, cn in enumerate(CLASS_NAMES):
            row[f"prob_{cn}"] = float(probs[i])

        _safe_to_csv(
            pd.DataFrame([row]),
            os.path.join(scan_dir, "prediction.csv"),
        )

        try:
            with open(
                os.path.join(scan_dir, "patient_record.json"),
                "w", encoding="utf-8",
            ) as f:
                json.dump({
                    "scan_id": scan_id,
                    "patient": patient,
                    "prediction": prediction,
                    "confidence": float(probs[np.argmax(probs)]),
                    "probabilities": {
                        cn: float(probs[i]) for i, cn in enumerate(CLASS_NAMES)
                    },
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }, f, indent=2)
        except Exception as e:
            print(f"[WARN] JSON metadata write failed: {e}")

        hist_csv = os.path.join(HISTORY_DIR, "prediction_history.csv")
        try:
            df = pd.DataFrame([row])
            if os.path.exists(hist_csv):
                try:
                    prev = pd.read_csv(hist_csv)
                    df = pd.concat([prev, df], ignore_index=True)
                except Exception:
                    pass
            _safe_to_csv(df, hist_csv)
        except Exception as e:
            print(f"[WARN] History CSV append failed: {e}")

    except Exception as e:
        print(f"[WARN] save_scan partially failed: {e}")

    return scan_id, scan_dir


# ================================================================
# EXCEL LOG — single pending file, always merged back
# ================================================================

EXCEL_HEADERS = [
    "Scan ID",
    "Timestamp",
    "Patient ID",
    "Patient Name",
    "Age",
    "Sex",
    "Phone",
    "Email",
    "Notes",
    "Predicted Class",
    "Confidence (%)",
    "Risk Level",
    "AKIEC (%)",
    "BCC (%)",
    "BKL (%)",
    "DF (%)",
    "MEL (%)",
    "NV (%)",
    "VASC (%)",
    "Source Host",
]


def _make_fresh_excel_workbook():
    """Build a new workbook with the standard header row."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Scans"

    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(
        start_color="0F766E", end_color="0F766E", fill_type="solid"
    )
    header_align = Alignment(horizontal="center", vertical="center")
    thin = Side(border_style="thin", color="CBD5DF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx, header in enumerate(EXCEL_HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = border

    widths = [26, 22, 14, 22, 6, 8, 16, 24, 30, 22, 14, 12]
    widths += [10] * 7
    widths += [16]
    for i, w in enumerate(widths, start=1):
        col_letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col_letter].width = w

    ws.freeze_panes = "A2"
    return wb


def _ensure_excel_workbook():
    if os.path.exists(EXCEL_PATH):
        return
    wb = _make_fresh_excel_workbook()
    try:
        wb.save(EXCEL_PATH)
    except PermissionError:
        print(
            f"[WARN] {EXCEL_PATH} is locked. Excel log will be created "
            "when the file is closed."
        )


def _safe_to_excel(workbook, path):
    """
    Save a workbook to `path`.
    Returns True on success, False if locked.
    Never creates new files.
    """
    try:
        workbook.save(path)
        return True
    except PermissionError:
        return False
    except Exception as e:
        print(f"[WARN] Excel save failed for {path}: {e}")
        return False


def _append_row_to_pending(row, border):
    """Append a row to the single pending backup file."""
    try:
        if os.path.exists(PENDING_EXCEL_PATH):
            try:
                wb = load_workbook(PENDING_EXCEL_PATH)
                ws = wb["Scans"]
            except Exception:
                wb = _make_fresh_excel_workbook()
                ws = wb["Scans"]
        else:
            wb = _make_fresh_excel_workbook()
            ws = wb["Scans"]

        ws.append(row)
        for cell in ws[ws.max_row]:
            cell.border = border
            cell.alignment = Alignment(vertical="center")

        wb.save(PENDING_EXCEL_PATH)
        dprint(f"Row written to pending Excel: {PENDING_EXCEL_PATH}")

    except Exception as e:
        print(f"[WARN] Could not append to pending Excel: {e}")


def _try_merge_pending():
    """
    Merge the single pending backup into the main workbook.
    Returns True on success, False if the main workbook is locked.
    """
    try:
        if not os.path.exists(PENDING_EXCEL_PATH):
            return True

        try:
            main_wb = load_workbook(EXCEL_PATH)
        except PermissionError:
            return False

        main_ws = main_wb["Scans"]

        try:
            pending_wb = load_workbook(PENDING_EXCEL_PATH)
            pending_ws = pending_wb["Scans"]
        except Exception as e:
            print(f"[WARN] Cannot read pending workbook: {e}")
            return False

        for row in pending_ws.iter_rows(min_row=2, values_only=True):
            if any(cell is not None for cell in row):
                main_ws.append(list(row))

        if not _safe_to_excel(main_wb, EXCEL_PATH):
            return False

        try:
            os.remove(PENDING_EXCEL_PATH)
            print(
                "Pending Excel merged into DermaVision_Scans.xlsx and deleted."
            )
        except Exception as e:
            print(f"[WARN] Could not delete pending file: {e}")

        return True

    except Exception as e:
        print(f"[WARN] Pending merge failed: {e}")
        return False


def append_scan_to_excel(
    scan_id, patient, prediction, confidence, risk, probs, source_host=""
):
    """
    Append one row to the central Excel file.

    - If the main file is writable, write to it directly.
    - If it's locked, accumulate rows in ONE pending file until the main
      file is writable again, then merge and delete the pending file.

    At most one pending file exists at any time.
    """
    try:
        _ensure_excel_workbook()

        row = [
            scan_id,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            patient.get("patient_id", "N/A"),
            patient.get("name", "N/A"),
            patient.get("age", "N/A"),
            patient.get("sex", "N/A"),
            patient.get("phone", ""),
            patient.get("email", ""),
            patient.get("notes", ""),
            prediction,
            round(float(confidence) * 100, 2),
            risk.capitalize(),
        ]
        for cn in CLASS_NAMES:
            row.append(round(float(probs[CLASS_NAMES.index(cn)]) * 100, 2))
        row.append(source_host)

        thin = Side(border_style="thin", color="CBD5DF")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        # Step 1: if a pending file exists, try to merge it into main.
        if os.path.exists(PENDING_EXCEL_PATH):
            if not _try_merge_pending():
                _append_row_to_pending(row, border)
                return

        # Step 2: try to append directly to main.
        try:
            wb = load_workbook(EXCEL_PATH)
            ws = wb["Scans"]
            ws.append(row)
            for cell in ws[ws.max_row]:
                cell.border = border
                cell.alignment = Alignment(vertical="center")

            if _safe_to_excel(wb, EXCEL_PATH):
                dprint(f"Excel log updated: {EXCEL_PATH}")
                return
        except PermissionError:
            pass
        except Exception as e:
            print(f"[WARN] Could not load main workbook: {e}")

        # Step 3: fall back to the single pending file.
        _append_row_to_pending(row, border)

    except Exception as e:
        print(f"[WARN] Could not write to Excel log: {e}")


def _merge_backup_excels():
    """
    On startup: merge the single pending backup (if any) into the main
    workbook, and clean up any legacy timestamped backups from earlier
    versions of this file.
    """
    try:
        _ensure_excel_workbook()

        # ---- Clean up legacy timestamped backups ----
        legacy_files = sorted([
            f for f in os.listdir(HISTORY_DIR)
            if f.startswith("DermaVision_Scans_")
            and f.endswith(".xlsx")
            and f not in (
                os.path.basename(EXCEL_PATH),
                os.path.basename(PENDING_EXCEL_PATH),
            )
        ])

        if legacy_files:
            try:
                main_wb = load_workbook(EXCEL_PATH)
            except PermissionError:
                print(
                    "[WARN] Cannot merge legacy backups — main Excel is "
                    "open. Close it and restart api.py."
                )
                return

            main_ws = main_wb["Scans"]

            for fname in legacy_files:
                fpath = os.path.join(HISTORY_DIR, fname)
                try:
                    wb = load_workbook(fpath)
                    ws = wb["Scans"]
                    for row in ws.iter_rows(min_row=2, values_only=True):
                        if any(cell is not None for cell in row):
                            main_ws.append(list(row))
                    os.remove(fpath)
                    print(f"Merged and removed legacy backup {fname}")
                except Exception as e:
                    print(f"[WARN] Could not merge {fname}: {e}")

            if _safe_to_excel(main_wb, EXCEL_PATH):
                print(
                    f"Legacy backups merged into {os.path.basename(EXCEL_PATH)}"
                )
            else:
                print(
                    "[WARN] Could not save merged workbook — main Excel is "
                    "open. Close it and restart api.py."
                )
                return

        # ---- Merge the single pending backup ----
        if os.path.exists(PENDING_EXCEL_PATH):
            _try_merge_pending()

    except Exception as e:
        print(f"[WARN] Backup merge failed: {e}")


# ================================================================
# PDF BUILDING
# ================================================================

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer,
        Table, TableStyle, Image as RLImage, PageBreak,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def build_pdf(patient, prediction, confidence, risk, probabilities,
              original_pil, gradcam_pil, scan_id):
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("reportlab is not installed")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DVTitle", parent=styles["Title"], alignment=TA_CENTER,
        fontSize=22, textColor=colors.HexColor("#17324d"), spaceAfter=8,
    )
    subtitle_style = ParagraphStyle(
        "DVSubtitle", parent=styles["Normal"], alignment=TA_CENTER,
        fontSize=10, textColor=colors.HexColor("#667788"), spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "DVHeading", parent=styles["Heading2"], fontSize=14,
        textColor=colors.HexColor("#183b5b"), spaceBefore=12, spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "DVBody", parent=styles["BodyText"], fontSize=9, leading=13,
    )

    story = [
        Paragraph("DermaVision", title_style),
        Paragraph("AI-Assisted Skin Lesion Screening Report", subtitle_style),
        Paragraph(
            "Report generated: " + datetime.now().strftime("%d %B %Y, %H:%M"),
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Patient Information", heading_style),
    ]

    patient_table = [
        ["Field", "Information"],
        ["Patient ID", str(patient.get("patient_id", "N/A"))],
        ["Name", str(patient.get("name", "N/A"))],
        ["Age", str(patient.get("age", "N/A"))],
        ["Sex", str(patient.get("sex", "N/A"))],
        ["Phone", str(patient.get("phone", "N/A"))],
        ["Email", str(patient.get("email", "N/A"))],
        ["Clinical Notes", str(patient.get("notes", "N/A"))],
    ]
    t = Table(patient_table, colWidths=[45 * mm, 125 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1f8")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5df")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [t, Spacer(1, 14), Paragraph("AI Screening Result", heading_style)]

    prediction_table = [
        ["Parameter", "Result"],
        ["Predicted Class", CLASS_LABELS.get(prediction, prediction)],
        ["Class Code", prediction],
        ["Confidence", f"{confidence * 100:.2f}%"],
        ["Risk Level", risk.capitalize()],
        ["Model", "EfficientNetB0 Balanced + Focal Loss"],
    ]
    pt = Table(prediction_table, colWidths=[55 * mm, 115 * mm])
    pt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1f8")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5df")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(pt)

    story.append(Paragraph("Class Probability Distribution", heading_style))
    prob_rows = [["Class", "Category", "Probability"]]
    for cls in CLASS_NAMES:
        prob_rows.append([
            cls, CLASS_LABELS[cls],
            f"{float(probabilities.get(cls, 0)) * 100:.2f}%",
        ])
    pt2 = Table(prob_rows, colWidths=[25 * mm, 105 * mm, 40 * mm])
    pt2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1f8")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5df")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(pt2)

    story.append(PageBreak())

    def add_image(title, pil):
        story.append(Paragraph(title, heading_style))
        if pil is None:
            story.append(Paragraph("(not available)", body_style))
            return
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=92)
        buf.seek(0)
        story.append(RLImage(buf, width=80 * mm, height=80 * mm))

    add_image("Original Image", original_pil)
    add_image("Grad-CAM Visualization", gradcam_pil)

    story.append(Paragraph("General Information", heading_style))
    story.append(Paragraph(
        CLASS_SHORT_INFO.get(prediction, "Information not available."),
        body_style,
    ))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "<b>Medical Disclaimer:</b> DermaVision is an AI-assisted research "
        "prototype. The prediction shown in this report is not a confirmed "
        "medical diagnosis. The result should be reviewed by a qualified "
        "healthcare professional before any clinical decision is made.",
        body_style,
    ))
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        f"DermaVision • EfficientNetB0 • Grad-CAM • Scan ID: {scan_id}",
        subtitle_style,
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ================================================================
# FASTAPI APP
# ================================================================

app = FastAPI(title="DermaVision API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictResponse(BaseModel):
    success: bool
    patient: dict
    prediction: str
    prediction_label: str
    confidence: float
    risk: str
    probabilities: dict
    original_image: str
    gradcam_image: str | None
    gradcam_heatmap: str | None
    scan_id: str


@app.get("/")
def root():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": model.name,
        "classes": CLASS_NAMES,
    }


@app.get("/classes")
def get_classes():
    return {
        "class_names": CLASS_NAMES,
        "class_labels": CLASS_LABELS,
        "class_risk": CLASS_RISK,
    }


# ================================================================
# CHATBOT
# ================================================================

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str


def _chat_answer(question: str) -> str:
    q = question.lower().strip()

    if not q:
        return (
            "Ask me about any of the 7 DermaVision classes "
            "(AKIEC, BCC, BKL, DF, MEL, NV, VASC), Grad-CAM, or how the "
            "project works."
        )

    if q in ("hi", "hello", "hey", "hiya") or q.startswith("hello "):
        return (
            "Hello. Ask me about any of the 7 DermaVision classes "
            "(AKIEC, BCC, BKL, DF, MEL, NV, VASC), Grad-CAM, or the "
            "project workflow."
        )

    def class_answer(code: str) -> str:
        info = CLASS_KNOWLEDGE[code]
        return (
            f"{info['name']} ({code.upper()})\n\n"
            f"Overview: {info['summary']}\n\n"
            f"Appearance: {info['appearance']}\n\n"
            f"Risk level: {info['risk'].capitalize()}\n\n"
            f"Recommended action: {info['action']}"
        )

    for code in CLASS_KNOWLEDGE:
        if code in q.split() or q == code:
            return class_answer(code)

    if "melanoma" in q or "mel" in q.split():
        return class_answer("mel")
    if "mole" in q or "nevus" in q or "nevi" in q or "nv" in q.split():
        return class_answer("nv")
    if "bcc" in q.split() or "basal" in q or "basal cell" in q:
        return class_answer("bcc")
    if "akiec" in q.split() or "actinic" in q or "bowen" in q:
        return class_answer("akiec")
    if "bkl" in q.split() or "keratosis" in q:
        return class_answer("bkl")
    if "df" in q.split() or "dermatofibroma" in q or "fibroma" in q:
        return class_answer("df")
    if "vasc" in q.split() or "vascular" in q or "hemangioma" in q:
        return class_answer("vasc")

    if "list" in q or "classes" in q or "categories" in q or "7 classes" in q:
        return (
            "DermaVision recognizes 7 skin-lesion classes:\n\n"
            "1. AKIEC — Actinic keratoses / Bowen's disease\n"
            "2. BCC — Basal cell carcinoma\n"
            "3. BKL — Benign keratosis-like lesion\n"
            "4. DF — Dermatofibroma\n"
            "5. MEL — Melanoma\n"
            "6. NV — Melanocytic nevi\n"
            "7. VASC — Vascular lesion\n\n"
            "Ask about any of them for full details."
        )

    if "cancer" in q or "malignant" in q or "dangerous" in q:
        return (
            "The two potentially malignant classes in the DermaVision set "
            "are:\n\n"
            "• MEL (Melanoma) — high risk, requires urgent evaluation\n"
            "• BCC (Basal cell carcinoma) — high risk, slow-growing but "
            "requires professional evaluation\n\n"
            "AKIEC is considered a pre-cancerous condition (medium risk)."
        )

    if "benign" in q or "harmless" in q or "safe" in q:
        return (
            "The benign classes in the DermaVision set are:\n\n"
            "• NV — Melanocytic nevi (moles)\n"
            "• BKL — Benign keratosis-like lesions\n"
            "• DF — Dermatofibroma\n"
            "• VASC — Vascular lesions\n\n"
            "These are generally harmless but should still be assessed "
            "if they change over time."
        )

    if "grad" in q or "cam" in q or "heatmap" in q or "explain" in q:
        return (
            "Grad-CAM (Gradient-weighted Class Activation Mapping) highlights "
            "which parts of an image contributed most to the model's "
            "prediction. In DermaVision, warmer colours (red, orange) indicate "
            "regions that pushed the model toward the predicted class, while "
            "cooler colours (blue) indicate regions that pushed against it.\n\n"
            "Important: Grad-CAM explains model behavior — it does not prove "
            "that a highlighted region is medically significant."
        )

    if "model" in q or "efficientnet" in q or "architecture" in q:
        return (
            "DermaVision uses EfficientNetB0 — a convolutional neural "
            "network pretrained on ImageNet and fine-tuned on skin-lesion "
            "images.\n\n"
            "Training used:\n"
            "• Balanced class weights\n"
            "• Focal loss for class imbalance\n"
            "• Input size 224 × 224 × 3\n"
            "• Output: 7-class softmax\n\n"
            "Explainability is provided by Grad-CAM."
        )

    if "accuracy" in q or "metric" in q or "performance" in q or "precision" in q:
        return (
            "The final evaluation is reported on the DermaVision test set "
            "and should be interpreted together with the project's "
            "evaluation metrics (accuracy, precision, recall, F1, and the "
            "confusion matrix). Please refer to the project report for the "
            "exact numbers."
        )

    if "report" in q or "pdf" in q:
        return (
            "After analyzing an image, click 'View Report' on the Result "
            "page, then 'Download Report (PDF)' to save a full report that "
            "includes the original image, Grad-CAM overlay, all 7 class "
            "probabilities, and the medical disclaimer."
        )

    if "history" in q or "patient" in q:
        return (
            "Patient History stores every registered patient and their "
            "examinations. Use the 'Patient History' tab in the top "
            "navigation to browse or search past scans."
        )

    if "how" in q and ("work" in q or "use" in q or "start" in q):
        return (
            "DermaVision workflow:\n\n"
            "1. Click 'New Patient' and enter patient details\n"
            "2. Upload a skin-lesion image\n"
            "3. Click 'Analyze Image'\n"
            "4. View the prediction and Grad-CAM heatmap\n"
            "5. Download a PDF report\n"
            "6. Every scan is saved to Patient History and the central Excel log"
        )

    if "disclaim" in q or "medical" in q or "diagnosis" in q:
        return (
            "DermaVision is an AI-assisted research prototype. It is NOT "
            "a medical device and does NOT provide a medical diagnosis. "
            "Always consult a qualified dermatologist for clinical "
            "decisions."
        )

    if "excel" in q or "log" in q or "download" in q:
        return (
            "Every scan from every laptop on the LAN is written to a central "
            "Excel file on the host machine. Click 'Download Scan Log (Excel)' "
            "in the footer to download the latest version."
        )

    return (
        "I can provide information about:\n\n"
        "• Any of the 7 skin-lesion classes (ask e.g. 'What is melanoma?', "
        "'Explain NV', 'Tell me about BCC')\n"
        "• Grad-CAM explainability\n"
        "• The EfficientNetB0 model and training\n"
        "• The DermaVision workflow\n"
        "• Reports, patient history, and the Excel scan log\n\n"
        "I cannot provide a medical diagnosis."
    )


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    return ChatResponse(answer=_chat_answer(payload.message))


# ================================================================
# PREDICT — verbose
# ================================================================

@app.post("/predict_verbose")
async def predict_verbose(image: UploadFile = File(...)):
    try:
        raw_bytes = await image.read()
        pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Could not open image: {e}")

    arr = preprocess_image(pil)
    predicted, conf, probs = predict(arr)

    gradcam_ok = True
    gradcam_err = None
    overlay_uri = None
    heatmap_uri = None
    try:
        overlay, heatmap = make_gradcam(arr, int(np.argmax(probs)), pil)
        overlay_uri = pil_to_data_uri(overlay, fmt="JPEG")
        heatmap_uri = heatmap_to_data_uri(heatmap, target_size=pil.size)
    except Exception as e:
        gradcam_ok = False
        gradcam_err = f"{type(e).__name__}: {e}"

    return {
        "prediction": predicted,
        "confidence": conf,
        "probabilities": {
            cn: float(probs[i]) for i, cn in enumerate(CLASS_NAMES)
        },
        "gradcam_ok": gradcam_ok,
        "gradcam_error": gradcam_err,
        "gradcam_image": overlay_uri,
        "gradcam_heatmap": heatmap_uri,
    }


# ================================================================
# PREDICT — main
# ================================================================

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(
    request: Request,
    image: UploadFile = File(...),
    patient_id: str = Form(""),
    name: str = Form(""),
    age: str = Form(""),
    sex: str = Form(""),
    phone: str = Form(""),
    email: str = Form(""),
    notes: str = Form(""),
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(400, "Uploaded file must be an image")

    try:
        raw_bytes = await image.read()
        pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Could not open image: {e}")

    patient = {
        "patient_id": patient_id or "N/A",
        "name": name or "N/A",
        "age": age or "N/A",
        "sex": sex or "N/A",
        "phone": phone,
        "email": email,
        "notes": notes,
    }

    image_array = preprocess_image(pil)
    predicted_class, confidence, probs = predict(image_array)
    predicted_index = int(np.argmax(probs))

    # ==========================================================
    # ✅ NEW: Validate the image BEFORE generating Grad-CAM/saving
    # ==========================================================
    is_valid, error_msg = _is_valid_lesion_image(pil, predicted_class, confidence, probs)
    if not is_valid:
        dprint(f"[REJECTED] {error_msg}")
        raise HTTPException(
            status_code=422,
            detail=error_msg
        )

    # Only proceed if valid
    try:
        overlay, heatmap = make_gradcam(image_array, predicted_index, pil)
        overlay_uri = pil_to_data_uri(overlay, fmt="JPEG")
        heatmap_uri = heatmap_to_data_uri(heatmap, target_size=pil.size)
    except Exception as e:
        dprint("\n========== GRAD-CAM ERROR ==========")
        dprint(repr(e))
        dprint("====================================\n")
        raise HTTPException(
            status_code=500,
            detail=f"Grad-CAM failed: {type(e).__name__}: {e}",
        )

    scan_id, _ = save_scan(patient, predicted_class, probs, pil, overlay)

    client_host = "LAN"
    try:
        if request and request.client and request.client.host:
            client_host = request.client.host
    except Exception:
        pass

    append_scan_to_excel(
        scan_id=scan_id,
        patient=patient,
        prediction=predicted_class,
        confidence=confidence,
        risk=CLASS_RISK[predicted_class],
        probs=probs,
        source_host=client_host,
    )

    return PredictResponse(
        success=True,
        patient=patient,
        prediction=predicted_class,
        prediction_label=CLASS_LABELS[predicted_class],
        confidence=confidence,
        risk=CLASS_RISK[predicted_class],
        probabilities={cn: float(probs[i]) for i, cn in enumerate(CLASS_NAMES)},
        original_image=pil_to_data_uri(pil, fmt="JPEG"),
        gradcam_image=overlay_uri,
        gradcam_heatmap=heatmap_uri,
        scan_id=scan_id,
    )


# ================================================================
# EXCEL DOWNLOAD
# ================================================================

@app.get("/excel")
def download_excel():
    """
    Return the current Excel log.
    If the main file is locked, fall back to the pending file (merged
    view is not possible while locked, so we return pending only).
    """
    _ensure_excel_workbook()

    # Try main first
    try:
        with open(EXCEL_PATH, "rb") as f:
            data = f.read()
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": 'attachment; filename="DermaVision_Scans.xlsx"'
            },
        )
    except PermissionError:
        pass
    except Exception:
        pass

    # Fall back to pending if present
    if os.path.exists(PENDING_EXCEL_PATH):
        try:
            with open(PENDING_EXCEL_PATH, "rb") as f:
                data = f.read()
            return Response(
                content=data,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={
                    "Content-Disposition":
                        'attachment; filename="DermaVision_Scans_pending.xlsx"'
                },
            )
        except Exception:
            pass

    raise HTTPException(
        423,
        "Excel file is currently open in Excel on the host laptop. "
        "Please close it and try again."
    )


# ================================================================
# REPORT — PDF
# ================================================================

@app.post("/report")
async def report_endpoint(payload: dict = Body(...)):
    if not REPORTLAB_AVAILABLE:
        raise HTTPException(500, "reportlab is not installed")

    patient = payload.get("patient", {})
    prediction = payload.get("prediction", "nv")
    confidence = float(payload.get("confidence", 0.0))
    risk = payload.get("risk", "low")
    probabilities = payload.get("probabilities", {})
    scan_id = payload.get("scan_id", "N/A")

    original_pil = _data_uri_to_pil(payload.get("original_image"))
    gradcam_pil = _data_uri_to_pil(payload.get("gradcam_image"))

    pdf_bytes = build_pdf(
        patient, prediction, confidence, risk,
        probabilities, original_pil, gradcam_pil, scan_id,
    )

    safe_pid = _safe(patient.get("patient_id", "patient"))
    filename = f"DermaVision_{safe_pid}_{scan_id}.pdf"

    try:
        with open(os.path.join(REPORT_DIR, filename), "wb") as f:
            f.write(pdf_bytes)
    except Exception as e:
        print("Report save failed:", e)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ================================================================
# ENTRY POINT
# ================================================================

def _get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn

    _ensure_excel_workbook()
    _merge_backup_excels()

    lan_ip = _get_lan_ip()
    print("=" * 65)
    print(" DermaVision API is starting")
    print("=" * 65)
    print(f" Local       : http://127.0.0.1:8000")
    print(f" LAN (share) : http://{lan_ip}:8000")
    print(f" Excel log   : {EXCEL_PATH}")
    print(f" Pending log : {PENDING_EXCEL_PATH}")
    print("=" * 65)
    print(" Frontend URLs:")
    print(f"   Local : http://127.0.0.1:5500")
    print(f"   LAN   : http://{lan_ip}:5500")
    print("=" * 65)

    uvicorn.run(app, host="0.0.0.0", port=8000)
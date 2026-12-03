import csv
import gc
import hashlib
import io
import re
import time
from pathlib import Path

import cv2
import easyocr
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"

MAX_IMAGE_SIZE = 1280
MAX_UPLOAD_MB = 10
YOLO_IMAGE_SIZE = 512
MAX_DETECTIONS = 5

# Limit CPU thread usage to reduce resource consumption.
torch.set_num_threads(1)
cv2.setNumThreads(1)

st.set_page_config(
    page_title="License Plate Recognition",
    page_icon="🚘",
    layout="wide",
)


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return YOLO(str(MODEL_PATH))


# --------------------------------------------------
# LOAD OCR MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_ocr_model():
    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False,
    )


# --------------------------------------------------
# IMAGE LOADING AND RESIZING
# --------------------------------------------------

def load_uploaded_image(uploaded_bytes):
    image = Image.open(io.BytesIO(uploaded_bytes))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    original_width, original_height = image.size

    image.thumbnail(
        (MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
        Image.Resampling.LANCZOS,
    )

    image_rgb = np.asarray(image).copy()

    return image_rgb, (original_width, original_height)


# --------------------------------------------------
# IMAGE PREPROCESSING FOR OCR
# --------------------------------------------------

def preprocess_plate(plate):
    if plate is None or plate.size == 0:
        return None

    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    # Enlarge small plates, while limiting maximum dimensions.
    scale = min(2.0, 600 / max(width, 1))

    if scale > 1:
        new_width = int(width * scale)
        new_height = int(height * scale)

        gray = cv2.resize(
            gray,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC,
        )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    return clahe.apply(gray)


# --------------------------------------------------
# OCR
# --------------------------------------------------

def read_plate(plate, reader):
    processed = preprocess_plate(plate)

    if processed is None:
        return "", None, 0.0

    ocr_results = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        batch_size=1,
        workers=0,
    )

    # Sort detected text from left to right.
    ocr_results = sorted(
        ocr_results,
        key=lambda item: min(point[0] for point in item[0]),
    )

    accepted = [
        (text, float(confidence))
        for _, text, confidence in ocr_results
        if confidence >= 0.20
    ]

    raw_text = "".join(text for text, _ in accepted)

    cleaned_text = re.sub(
        r"[^A-Za-z0-9]",
        "",
        raw_text,
    ).upper()

    if accepted:
        ocr_confidence = sum(
            confidence for _, confidence in accepted
        ) / len(accepted)
    else:
        ocr_confidence = 0.0

    return cleaned_text, processed, ocr_confidence


# --------------------------------------------------
# YOLO DETECTION
# --------------------------------------------------

def detect_plates(image_rgb, model, confidence):
    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR,
    )

    annotated = image_rgb.copy()
    detections = []

    results = model.predict(
        source=image_bgr,
        conf=confidence,
        imgsz=YOLO_IMAGE_SIZE,
        device="cpu",
        max_det=MAX_DETECTIONS,
        verbose=False,
        save=False,
    )

    height, width = image_bgr.shape[:2]

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().tolist(),
            )

            # Keep coordinates inside the image boundaries.
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = image_bgr[y1:y2, x1:x2].copy()

            if plate_crop.size == 0:
                continue

            detection_confidence = float(box.conf[0].item())
            class_id = int(box.cls[0].item())

            if isinstance(model.names, dict):
                class_name = model.names.get(
                    class_id,
                    "License plate",
                )
            else:
                class_name = model.names[class_id]

            detections.append(
                {
                    "crop": plate_crop,
                    "detection_confidence": detection_confidence,
                    "box": (x1, y1, x2, y2),
                    "class_name": class_name,
                }
            )

            # Draw green bounding box on the preview image.
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 200, 0),
                3,
            )

    del results
    del image_bgr
    gc.collect()

    return annotated, detections


# --------------------------------------------------
# COMPLETE DETECTION PIPELINE
# --------------------------------------------------

def run_detection(image_rgb, confidence):
    start_time = time.perf_counter()

    model = load_yolo_model()

    annotated, detections = detect_plates(
        image_rgb,
        model,
        confidence,
    )

    if detections:
        reader = load_ocr_model()

        for detection in detections:
            plate_text, processed, ocr_confidence = read_plate(
                detection["crop"],
                reader,
            )

            detection["text"] = plate_text
            detection["processed"] = processed
            detection["ocr_confidence"] = ocr_confidence

        # Add recognized text above each bounding box.
        for detection in detections:
            x1, y1, x2, y2 = detection["box"]

            label = detection["text"] or "Plate detected"

            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )

        del reader

    processing_time = time.perf_counter() - start_time
    gc.collect()

    return {
        "annotated": annotated,
        "detections": detections,
        "processing_time": processing_time,
    }


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

if "detection_result" not in st.session_state:
    st.session_state.detection_result = None

if "current_upload_id" not in st.session_state:
    st.session_state.current_upload_id = None

if "show_preview" not in st.session_state:
    st.session_state.show_preview = False


# --------------------------------------------------
# PROFESSIONAL PAGE HEADER
# --------------------------------------------------

st.title("🚘 License Plate Recognition System")

st.write(
    "Upload a vehicle image to detect license plates and extract "
    "registration characters using YOLO and EasyOCR."
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")

    confidence = st.slider(
        "YOLO detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    st.caption(
        "Lower confidence may detect more plates, but can also "
        "produce false detections."
    )

    st.divider()

    st.caption(f"Maximum image dimension: {MAX_IMAGE_SIZE}px")
    st.caption(f"Maximum upload size: {MAX_UPLOAD_MB} MB")
    st.caption(f"Maximum detections per image: {MAX_DETECTIONS}")


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a car image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    upload_id = hashlib.sha256(uploaded_bytes).hexdigest()

    # Clear old results when a different image is uploaded.
    if upload_id != st.session_state.current_upload_id:
        st.session_state.current_upload_id = upload_id
        st.session_state.detection_result = None
        st.session_state.show_preview = False

    if len(uploaded_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(
            f"Image is too large. Please upload an image smaller "
            f"than {MAX_UPLOAD_MB} MB."
        )
        st.session_state.detection_result = None

    else:
        try:
            image_rgb, original_size = load_uploaded_image(uploaded_bytes)

            st.caption(
                f"Original resolution: {original_size[0]} × {original_size[1]} "
                f" | Processing resolution: {image_rgb.shape[1]} × "
                f"{image_rgb.shape[0]}"
            )

            detect_clicked = st.button(
                "🚀 Detect License Plate",
                type="primary",
                use_container_width=True,
            )

            if detect_clicked:
                try:
                    with st.spinner(
                        "Loading models and detecting license plates..."
                    ):
                        result = run_detection(
                            image_rgb,
                            confidence,
                        )

                    st.session_state.detection_result = result
                    st.session_state.show_preview = False

                    if result["detections"]:
                        st.success("Detection completed successfully.")
                    else:
                        st.warning(
                            "No license plate detected. Try a clearer "
                            "image or lower the detection confidence."
                        )

                except Exception as error:
                    st.session_state.detection_result = None
                    st.session_state.show_preview = False
                    st.error(f"Detection failed: {error}")
                    st.info(
                        "Check that models/best.pt exists and that all "
                        "required dependencies are installed."
                    )

            # --------------------------------------------------
            # PROFESSIONAL DETECTION RESULTS DASHBOARD
            # --------------------------------------------------

            detection_result = st.session_state.detection_result

            if detection_result is not None:
                detections = detection_result["detections"]
                annotated = detection_result["annotated"]
                processing_time = detection_result["processing_time"]

                st.divider()
                st.markdown("## 📊 Detection Results")
                st.caption(
                    "AI-powered license plate detection and recognition summary."
                )

                if detections:
                    total_plates = len(detections)

                    avg_yolo_confidence = (
                        np.mean(
                            [
                                item["detection_confidence"]
                                for item in detections
                            ]
                        ) * 100
                    )

                    avg_ocr_confidence = (
                        np.mean(
                            [
                                item["ocr_confidence"]
                                for item in detections
                            ]
                        ) * 100
                    )

                    # Summary metric cards.
                    metric1, metric2, metric3, metric4 = st.columns(4)

                    with metric1:
                        st.metric(
                            "🚘 Plates Detected",
                            f"{total_plates:02d}",
                        )

                    with metric2:
                        st.metric(
                            "🎯 YOLO Confidence",
                            f"{avg_yolo_confidence:.1f}%",
                        )

                    with metric3:
                        st.metric(
                            "🔍 OCR Confidence",
                            f"{avg_ocr_confidence:.1f}%",
                        )

                    with metric4:
                        st.metric(
                            "⏱️ Processing Time",
                            f"{processing_time:.2f}s",
                        )

                    st.divider()

                    # Recognition details on the left.
                    # Image preview is on the right and appears only
                    # after the Preview button is clicked.
                    left, right = st.columns(
                        [1, 1.3],
                        gap="large",
                    )

                    with left:
                        st.markdown("### 🔎 Recognition Details")

                        for index, detection in enumerate(
                            detections,
                            start=1,
                        ):
                            with st.container(border=True):
                                st.markdown(f"#### 🚘 Plate {index}")

                                if detection["text"]:
                                    st.success(detection["text"])
                                else:
                                    st.warning(
                                        "Plate detected, but the number "
                                        "could not be recognized."
                                    )

                                yolo_score = (
                                    detection["detection_confidence"] * 100
                                )
                                ocr_score = (
                                    detection["ocr_confidence"] * 100
                                )

                                st.markdown("**YOLO Detection Confidence**")
                                st.progress(
                                    max(0, min(100, int(round(yolo_score))))
                                )
                                st.caption(f"{yolo_score:.2f}%")

                                st.markdown("**OCR Recognition Confidence**")
                                st.progress(
                                    max(0, min(100, int(round(ocr_score))))
                                )
                                st.caption(f"{ocr_score:.2f}%")

                                crop_rgb = cv2.cvtColor(
                                    detection["crop"],
                                    cv2.COLOR_BGR2RGB,
                                )

                                st.image(
                                    crop_rgb,
                                    caption="Cropped License Plate",
                                    use_container_width=True,
                                )

                                if detection["processed"] is not None:
                                    with st.expander(
                                        "View OCR Preprocessed Image"
                                    ):
                                        st.image(
                                            detection["processed"],
                                            caption="Enhanced image sent to EasyOCR",
                                            clamp=True,
                                            use_container_width=True,
                                        )

                                success, encoded = cv2.imencode(
                                    ".jpg",
                                    detection["crop"],
                                )

                                if success:
                                    st.download_button(
                                        "⬇️ Download Cropped Plate",
                                        data=encoded.tobytes(),
                                        file_name=f"license_plate_{index}.jpg",
                                        mime="image/jpeg",
                                        key=f"plate_download_{upload_id}_{index}",
                                    )

                    # Preview button and conditional annotated image.
                    with right:
                        st.markdown("### 🖼️ Vehicle Image Preview")

                        if st.button(
                            "🔍 Preview Detected Image"
                            if not st.session_state.show_preview
                            else "Hide Image Preview",
                            use_container_width=True,
                            key="toggle_vehicle_preview",
                        ):
                            st.session_state.show_preview = (
                                not st.session_state.show_preview
                            )

                        if st.session_state.show_preview:
                            st.image(
                                annotated,
                                caption=(
                                    "Green bounding boxes highlight detected "
                                    "license plates."
                                ),
                                use_container_width=True,
                            )
                        else:
                            st.info(
                                "The annotated vehicle image is hidden. "
                                "Click **Preview Detected Image** to view "
                                "the image with YOLO bounding boxes."
                            )

                    # --------------------------------------------------
                    # DOWNLOAD DETECTION REPORT
                    # --------------------------------------------------

                    st.divider()
                    st.markdown("### 📥 Export Detection Report")

                    csv_buffer = io.StringIO()
                    csv_writer = csv.writer(csv_buffer)

                    csv_writer.writerow(
                        [
                            "Plate Number",
                            "YOLO Confidence (%)",
                            "OCR Confidence (%)",
                        ]
                    )

                    for detection in detections:
                        csv_writer.writerow(
                            [
                                detection["text"] or "Not Recognized",
                                round(
                                    detection["detection_confidence"] * 100,
                                    2,
                                ),
                                round(
                                    detection["ocr_confidence"] * 100,
                                    2,
                                ),
                            ]
                        )

                    st.download_button(
                        label="📊 Download Detection Report (CSV)",
                        data=csv_buffer.getvalue().encode("utf-8-sig"),
                        file_name="license_plate_detection_report.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                    )

                else:
                    st.warning(
                        "No license plate detected. Try a clearer image "
                        "or lower the detection confidence, then run "
                        "detection again."
                    )

        except Exception as error:
            st.error(f"Unable to process uploaded image: {error}")
            st.info(
                "Please upload a valid JPG, JPEG, PNG, or WEBP image."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Note: OCR results may be incorrect for blurry, angled, or "
    "low-resolution plates. Verify the extracted registration number."
)
import streamlit as st
import cv2
import numpy as np
import re
import gc
import torch

from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO
import easyocr


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"

MAX_IMAGE_SIZE = 1280
MAX_UPLOAD_MB = 10
YOLO_IMAGE_SIZE = 512
MAX_DETECTIONS = 5

# Limit CPU thread usage to reduce resource consumption
torch.set_num_threads(1)
cv2.setNumThreads(1)

st.set_page_config(
    page_title="License Plate Recognition",
    page_icon="🚘",
    layout="wide"
)


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    return model


# --------------------------------------------------
# LOAD OCR MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_ocr_model():

    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )

    return reader


# --------------------------------------------------
# IMAGE LOADING AND RESIZING
# --------------------------------------------------

def load_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file)

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    original_width, original_height = image.size

    # Resize large images while maintaining aspect ratio
    image.thumbnail(
        (MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    image_rgb = np.asarray(image).copy()

    return image_rgb, (original_width, original_height)


# --------------------------------------------------
# IMAGE PREPROCESSING FOR OCR
# --------------------------------------------------

def preprocess_plate(plate):

    if plate is None or plate.size == 0:
        return None

    gray = cv2.cvtColor(
        plate,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape

    # Enlarge small plates, but limit maximum dimensions
    scale = min(2.0, 600 / max(width, 1))

    if scale > 1:

        new_width = int(width * scale)
        new_height = int(height * scale)

        gray = cv2.resize(
            gray,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC
        )

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    return enhanced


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
        workers=0
    )

    # Sort text from left to right
    ocr_results = sorted(
        ocr_results,
        key=lambda item: min(
            point[0] for point in item[0]
        )
    )

    accepted = [
        (text, float(confidence))
        for _, text, confidence in ocr_results
        if confidence >= 0.20
    ]

    raw_text = "".join(
        text for text, _ in accepted
    )

    cleaned_text = re.sub(
        r"[^A-Za-z0-9]",
        "",
        raw_text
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
        cv2.COLOR_RGB2BGR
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
        save=False
    )

    height, width = image_bgr.shape[:2]

    # Extract crops before releasing YOLO results
    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().tolist()
            )

            # Keep coordinates within image boundaries
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))

            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = image_bgr[
                y1:y2,
                x1:x2
            ].copy()

            if plate_crop.size == 0:
                continue

            detection_confidence = float(
                box.conf[0].item()
            )

            class_id = int(
                box.cls[0].item()
            )

            if isinstance(model.names, dict):
                class_name = model.names.get(
                    class_id,
                    "License plate"
                )
            else:
                class_name = model.names[class_id]

            detections.append({

                "crop": plate_crop,

                "detection_confidence":
                    detection_confidence,

                "box": (x1, y1, x2, y2),

                "class_name": class_name

            })

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 200, 0),
                3
            )

    # Release temporary YOLO results
    del results
    del image_bgr

    gc.collect()

    return annotated, detections


# --------------------------------------------------
# STREAMLIT INTERFACE
# --------------------------------------------------

st.title("🚘 License Plate Recognition System")

st.write(
    "Upload a car image to detect the license plate "
    "and extract its registration characters using YOLO and OCR."
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("Settings")

    confidence = st.slider(
        "YOLO detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    st.caption(
        "Lower confidence may detect more plates "
        "but can also produce false detections."
    )

    st.caption(
        f"Maximum image dimension: {MAX_IMAGE_SIZE}px"
    )

    st.caption(
        f"Maximum upload size: {MAX_UPLOAD_MB} MB"
    )


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a car image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:

        st.error(
            f"Image is too large. Please upload an image "
            f"smaller than {MAX_UPLOAD_MB} MB."
        )

    else:

        try:

            image_rgb, original_size = load_uploaded_image(
                uploaded_file
            )

            st.subheader("Uploaded Image")

            st.image(
                image_rgb,
                use_container_width=True
            )

            st.caption(
                f"Original resolution: "
                f"{original_size[0]} x {original_size[1]}"
            )

            st.caption(
                f"Processing resolution: "
                f"{image_rgb.shape[1]} x {image_rgb.shape[0]}"
            )

            # --------------------------------------------------
            # DETECTION BUTTON
            # --------------------------------------------------

            if st.button(
                "Detect License Plate",
                type="primary"
            ):

                with st.spinner(
                    "Loading YOLO model and detecting plates..."
                ):

                    model = load_yolo_model()

                    annotated, detections = detect_plates(
                        image_rgb,
                        model,
                        confidence
                    )

                st.subheader("Detection Results")

                if not detections:

                    st.warning(
                        "No license plate detected. "
                        "Try a clearer image or lower "
                        "the detection confidence."
                    )

                else:

                    # Load OCR only when plates are detected
                    with st.spinner(
                        "Loading OCR and reading license plates..."
                    ):

                        reader = load_ocr_model()

                        for detection in detections:

                            plate_text, processed, ocr_confidence = (
                                read_plate(
                                    detection["crop"],
                                    reader
                                )
                            )

                            detection["text"] = plate_text

                            detection["processed"] = processed

                            detection["ocr_confidence"] = (
                                ocr_confidence
                            )

                            del processed

                    # Release reader reference
                    # Cached model remains available for reuse
                    del reader

                    gc.collect()

                    # Draw recognized text
                    for detection in detections:

                        x1, y1, x2, y2 = detection["box"]

                        label = (
                            detection["text"]
                            if detection["text"]
                            else "Plate detected"
                        )

                        cv2.putText(
                            annotated,
                            label,
                            (x1, max(y1 - 10, 25)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 200, 0),
                            2,
                            cv2.LINE_AA
                        )

                    # --------------------------------------------------
                    # DISPLAY RESULTS
                    # --------------------------------------------------

                    left, right = st.columns(2)

                    with left:

                        st.markdown("**Detected Image**")

                        st.image(
                            annotated,
                            use_container_width=True
                        )

                    with right:

                        st.markdown(
                            "**Recognized Plate Numbers**"
                        )

                        for index, detection in enumerate(
                            detections,
                            start=1
                        ):

                            st.markdown(
                                f"### Plate {index}"
                            )

                            if detection["text"]:

                                st.success(
                                    detection["text"]
                                )

                            else:

                                st.warning(
                                    "Plate detected, but number "
                                    "could not be read confidently."
                                )

                            st.metric(
                                "YOLO Detection Confidence",
                                f"{detection['detection_confidence']:.1%}"
                            )

                            st.caption(
                                "OCR Confidence: "
                                f"{detection['ocr_confidence']:.1%}"
                            )

                            crop_rgb = cv2.cvtColor(
                                detection["crop"],
                                cv2.COLOR_BGR2RGB
                            )

                            st.image(
                                crop_rgb,
                                caption="Cropped License Plate",
                                use_container_width=True
                            )

                            if detection["processed"] is not None:

                                with st.expander(
                                    "View Preprocessed Plate"
                                ):

                                    st.image(
                                        detection["processed"],
                                        caption="Image sent to OCR",
                                        clamp=True,
                                        use_container_width=True
                                    )

                            # Download cropped plate
                            success, encoded = cv2.imencode(
                                ".jpg",
                                detection["crop"]
                            )

                            if success:

                                st.download_button(
                                    "Download Cropped Plate",
                                    data=encoded.tobytes(),
                                    file_name=(
                                        f"license_plate_{index}.jpg"
                                    ),
                                    mime="image/jpeg",
                                    key=f"download_{index}"
                                )

                    # Release temporary image references
                    del annotated
                    gc.collect()

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )

            st.info(
                "Check that models/best.pt exists "
                "and all dependencies are installed."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Note: OCR results may be incorrect for blurry, "
    "angled, or low-resolution plates. "
    "Verify the extracted number."
)

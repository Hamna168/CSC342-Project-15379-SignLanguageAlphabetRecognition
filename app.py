"""Streamlit Application for CSC-342(L) Final Term Project.

Student: Hamna Qayum (Registration ID: 15379)
Project: TL-06 - Sign Language Alphabet Recognition
Course: CSC-342(L) Artificial Neural Networks and Deep Learning
Instructor: Muhammad Salman

Loads the actual trained Keras model (defaulting to Fine-Tuned VGG16) to perform
real-time American Sign Language (ASL) alphabet classification on uploaded or
captured hand images. No predictions are ever hardcoded.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="ASL Alphabet Recognition | TL-06",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

CLASS_NAMES_DEFAULT = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space",
]

MODEL_OPTIONS = {
    "VGG16 Fine-Tuned (Recommended)": ("vgg16_fine_tuned.keras", "vgg16"),
    "VGG16 Feature Extraction (Frozen Base)": ("vgg16_feature_extraction.keras", "vgg16"),
    "Custom CNN (From Scratch)": ("custom_cnn.keras", "rescale"),
}

# Direct download URLs for large .keras files (>100 MB, hosted outside Git history).
# Upload models/vgg16_fine_tuned.keras to a GitHub Release asset and paste the URL below,
# OR set VGG16_FT_URL in Streamlit Community Cloud -> App Settings -> Secrets.
MODEL_DOWNLOAD_URLS = {
    "vgg16_fine_tuned.keras": "https://github.com/Hamna168/CSC342-Project-15379-SignLanguageAlphabetRecognition/releases/download/v1.0/vgg16_fine_tuned.keras",
    "vgg16_feature_extraction.keras": "",
    "custom_cnn.keras": "",
}

IMG_SIZE = (128, 128)


# Custom subtle styling
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1b365d 0%, #2c5282 100%);
            color: white;
            padding: 1.5rem 2rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 1rem;
            opacity: 0.92;
        }
        .prediction-card {
            background-color: #f0f4f8;
            border-left: 6px solid #1b365d;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-top: 0.5rem;
        }
        .predicted-letter {
            font-size: 3.2rem;
            font-weight: 800;
            color: #1b365d;
            line-height: 1.1;
            margin: 0.25rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_class_names() -> List[str]:
    class_file = MODELS_DIR / "class_names.json"
    if class_file.exists():
        try:
            with open(class_file, "r", encoding="utf-8") as f:
                names = json.load(f)
            if isinstance(names, list) and len(names) > 0:
                return names
        except Exception:
            pass
    return CLASS_NAMES_DEFAULT


def _get_model_url(model_filename: str) -> str:
    """Look up a remote download URL from Streamlit secrets or MODEL_DOWNLOAD_URLS."""
    secret_keys = {
        "vgg16_fine_tuned.keras": "VGG16_FT_URL",
        "vgg16_feature_extraction.keras": "VGG16_FE_URL",
        "custom_cnn.keras": "CUSTOM_CNN_URL",
    }
    key = secret_keys.get(model_filename)
    if key:
        try:
            if key in st.secrets and st.secrets[key]:
                return str(st.secrets[key]).strip()
        except Exception:
            pass
    return MODEL_DOWNLOAD_URLS.get(model_filename, "").strip()


def _ensure_model_file(model_filename: str) -> Optional[Path]:
    """Return local model path, downloading from remote URL if configured and missing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / model_filename
    if model_path.exists():
        return model_path

    url = _get_model_url(model_filename)
    if not url:
        return None

    tmp_path = model_path.with_suffix(".keras.tmp")
    with st.spinner(f"Downloading `{model_filename}` from remote host (first run only)..."):
        urllib.request.urlretrieve(url, str(tmp_path))
        tmp_path.replace(model_path)
    return model_path


def _build_vgg16_architecture(num_classes: int):
    """Reconstruct exact VGG16 transfer learning architecture for fallback weight loading."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base = tf.keras.applications.VGG16(
        weights=None,
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    inp = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inp, out, name="VGG16_Fine_Tuned")


def _build_custom_cnn_architecture(num_classes: int):
    """Reconstruct exact Custom CNN architecture for fallback weight loading."""
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.35)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inp, out, name="Custom_CNN")


@st.cache_resource(show_spinner="Loading trained deep learning model...")
def load_trained_model(model_filename: str):
    """Load a trained Keras model from models/ directory (or download if configured).

    Uses `compile=False` first to avoid optimizer deserialization errors across
    TF/Keras versions, and falls back to reconstructing the exact architecture and
    loading `model.weights.h5` directly from the `.keras` archive if needed.
    """
    import tempfile
    import zipfile
    import tensorflow as tf

    model_path = _ensure_model_file(model_filename)
    if model_path is None or not model_path.exists():
        return None

    # Primary: load without optimizer state (fastest & cleanest for inference)
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    except Exception:
        pass

    # Fallback: rebuild exact architecture and load raw HDF5 weights from inside .keras zip
    num_classes = len(load_class_names())
    if "vgg16" in model_filename.lower():
        model = _build_vgg16_architecture(num_classes)
    elif "custom_cnn" in model_filename.lower():
        model = _build_custom_cnn_architecture(num_classes)
    else:
        raise RuntimeError(f"Unsupported model file for fallback loader: {model_filename}")

    with zipfile.ZipFile(str(model_path), "r") as zf:
        with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
            tmp.write(zf.read("model.weights.h5"))
            tmp_weights_path = tmp.name

    try:
        model.load_weights(tmp_weights_path)
    finally:
        Path(tmp_weights_path).unlink(missing_ok=True)

    return model


def preprocess_image(image: Image.Image, mode: str) -> np.ndarray:
    """Convert PIL image to model-ready batch tensor."""
    rgb = image.convert("RGB")
    resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if mode == "rescale":
        arr = arr / 255.0
    elif mode == "vgg16":
        import tensorflow as tf
        arr = tf.keras.applications.vgg16.preprocess_input(arr.copy())
    else:
        raise ValueError(f"Unsupported preprocessing mode: {mode}")

    return np.expand_dims(arr, axis=0)


def predict_sign(model, image: Image.Image, mode: str, class_names: List[str]) -> Tuple[str, float, pd.DataFrame]:
    """Run inference and return top label, confidence, and probability table."""
    input_batch = preprocess_image(image, mode)
    probs = model.predict(input_batch, verbose=0)[0]

    if len(probs) != len(class_names):
        raise ValueError(
            f"Model outputs {len(probs)} classes, but {len(class_names)} class names were loaded."
        )

    top_idx = int(np.argmax(probs))
    top_label = class_names[top_idx]
    top_conf = float(probs[top_idx])

    df_probs = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": np.round(probs * 100.0, 2),
    }).sort_values(by="Probability (%)", ascending=False).reset_index(drop=True)

    return top_label, top_conf, df_probs


def get_available_models() -> List[str]:
    """Return display names of models that exist locally or have a configured download URL."""
    available = []
    for label, (filename, _) in MODEL_OPTIONS.items():
        if (MODELS_DIR / filename).exists() or bool(_get_model_url(filename)):
            available.append(label)
    return available


def render_header():
    st.markdown(
        """
        <div class="main-header">
            <h1>🤟 Sign Language Alphabet Recognition (ASL)</h1>
            <p>
                <strong>CSC-342(L) Final Term Project (TL-06)</strong> &nbsp;|&nbsp;
                Transfer Learning with VGG16 (Feature Extraction &amp; Fine-Tuning) vs Custom CNN &nbsp;|&nbsp;
                <strong>Hamna Qayum (ID: 15379)</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(available_models: List[str]) -> Optional[str]:
    with st.sidebar:
        st.header("Project Details")
        st.markdown(
            """
            - **Student:** Hamna Qayum
            - **Registration ID:** `15379`
            - **Project ID:** `TL-06`
            - **Course:** CSC-342(L) ANN & DL
            - **Instructor:** Muhammad Salman
            - **Institution:** CUSIT Peshawar
            """
        )

        st.divider()
        st.header("Model Selection")
        if available_models:
            selected = st.selectbox(
                "Choose Trained Model",
                options=available_models,
                index=0,
                help="Defaults to Fine-Tuned VGG16 when available.",
            )
            filename, mode = MODEL_OPTIONS[selected]
            st.caption(f"File: `models/{filename}`  \nPreprocessing: `{mode}`")
        else:
            selected = None
            st.warning("No trained `.keras` model files found in `models/`.")

        st.divider()
        st.header("Links")
        st.markdown(
            "- [ASL Alphabet Dataset (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)\n"
            "- [GitHub Repository](https://github.com/Hamna168/CSC342-Project-15379-SignLanguageAlphabetRecognition)"
        )

        return selected


def render_predict_tab(selected_model_label: Optional[str], class_names: List[str]):
    st.subheader("Predict ASL Alphabet Letter from Hand Image")
    st.write(
        "Upload a clear image of a hand signing an American Sign Language (ASL) letter "
        "(`A`–`Z`, `del`, `nothing`, or `space`), or capture one with your webcam."
    )

    if selected_model_label is None:
        st.error(
            "**Model weights not found in `models/`.**\n\n"
            "To enable live predictions:\n"
            "1. Train the models using `notebooks/model_training.ipynb` (recommended on Google Colab T4 GPU) "
            "or `python -m src.train_and_evaluate --data-dir dataset/asl_alphabet_train`.\n"
            "2. Place `vgg16_fine_tuned.keras` (and optionally `vgg16_feature_extraction.keras`, "
            "`custom_cnn.keras`, and `class_names.json`) into the `models/` folder.\n"
            "3. Refresh this app."
        )
        return

    filename, mode = MODEL_OPTIONS[selected_model_label]
    try:
        model = load_trained_model(filename)
    except Exception as exc:
        import traceback
        st.error(f"Failed to load model `{filename}`: {exc}")
        with st.expander("Technical error details"):
            st.code(traceback.format_exc())
        return

    if model is None:
        st.error(f"Model file `models/{filename}` could not be located.")
        return

    input_source = st.radio(
        "Choose input source:",
        ["Upload Image", "Use Camera"],
        horizontal=True,
    )

    image: Optional[Image.Image] = None
    if input_source == "Upload Image":
        uploaded = st.file_uploader(
            "Upload an ASL hand image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image.load()
            except (UnidentifiedImageError, OSError):
                st.error("Invalid or corrupted image file. Please upload a valid JPG/PNG/WEBP image.")
                return
    else:
        captured = st.camera_input("Capture hand sign")
        if captured is not None:
            try:
                image = Image.open(captured)
                image.load()
            except (UnidentifiedImageError, OSError):
                st.error("Could not decode the captured image. Please try again.")
                return

    if image is None:
        st.info("Waiting for a hand image input to run prediction.")
        return

    # Basic dimension check
    w, h = image.size
    if w < 32 or h < 32:
        st.warning(f"Uploaded image is very small ({w}x{h} px). Use a clearer image for better accuracy.")

    col_img, col_res = st.columns([1, 1.2], gap="large")
    with col_img:
        st.image(image, caption=f"Input Image ({w} × {h} px)", use_container_width=True)

    with col_res:
        try:
            with st.spinner("Running inference..."):
                pred_label, pred_conf, df_probs = predict_sign(model, image, mode, class_names)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="font-size:0.95rem;color:#4a5568;">Predicted ASL Class</div>
                <div class="predicted-letter">{pred_label}</div>
                <div style="font-size:1.05rem;color:#2d3748;">
                    Confidence: <strong>{pred_conf * 100:.2f}%</strong> &nbsp;|&nbsp;
                    Model: <code>{selected_model_label}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Top-5 Class Probabilities")
        top5 = df_probs.head(5).set_index("Class")
        st.bar_chart(top5["Probability (%)"])

        with st.expander("View Full Probability Distribution (29 Classes)"):
            st.dataframe(df_probs, use_container_width=True, hide_index=True)


def render_evaluation_tab():
    st.subheader("Three-Way Model Comparison & Evaluation Results")
    st.write(
        "Compares **(1) Custom CNN**, **(2) VGG16 Feature Extraction (frozen base)**, "
        "and **(3) VGG16 Fine-Tuned (top convolutional block unfrozen with low LR = 1e-5)** "
        "on the strictly held-out 15% test set."
    )

    csv_path = RESULTS_DIR / "model_comparison.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        st.markdown("#### Performance Comparison Table")
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Comparison metrics (`results/model_comparison.csv`) have not been generated yet. "
            "Run the training notebook or script to populate real evaluation results."
        )

    # Display generated plots if present
    comp_img = RESULTS_DIR / "model_comparison.png"
    if comp_img.exists():
        st.markdown("#### Three-Way Comparison Chart")
        st.image(str(comp_img), use_container_width=True)

    st.markdown("#### Training & Validation Curves")
    curve_cols = st.columns(3)
    curve_files = [
        ("Custom CNN", RESULTS_DIR / "custom_cnn_history.png"),
        ("VGG16 Feature Extraction", RESULTS_DIR / "vgg16_fe_history.png"),
        ("VGG16 Fine-Tuned", RESULTS_DIR / "vgg16_ft_history.png"),
    ]
    any_curve = False
    for col, (title, path) in zip(curve_cols, curve_files):
        with col:
            if path.exists():
                any_curve = True
                st.image(str(path), caption=title, use_container_width=True)
    if not any_curve:
        st.caption("Training/validation curves will appear here after running training.")

    st.markdown("#### Confusion Matrices (Test Set)")
    cm_cols = st.columns(3)
    cm_files = [
        ("Custom CNN", RESULTS_DIR / "custom_cnn_confusion_matrix.png"),
        ("VGG16 Feature Extraction", RESULTS_DIR / "vgg16_fe_confusion_matrix.png"),
        ("VGG16 Fine-Tuned", RESULTS_DIR / "vgg16_ft_confusion_matrix.png"),
    ]
    any_cm = False
    for col, (title, path) in zip(cm_cols, cm_files):
        with col:
            if path.exists():
                any_cm = True
                st.image(str(path), caption=title, use_container_width=True)
    if not any_cm:
        st.caption("Confusion matrices will appear here after running training.")


def render_about_tab(class_names: List[str]):
    st.subheader("Problem Overview, Dataset & Architecture")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            ### Problem Statement
            Communication barriers between deaf or hard-of-hearing individuals and people
            who do not know sign language affect education, healthcare, and daily life.
            Manual interpretation is not always available. This project uses deep learning
            and transfer learning to automatically classify **American Sign Language (ASL)
            alphabet hand images** into their corresponding letters/commands.

            ### Dataset Information
            - **Name:** ASL Alphabet Dataset (Kaggle)
            - **Source:** [grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
            - **Total Images:** 87,000 RGB images (3,000 per class)
            - **Classes (29):** `A`–`Z`, plus `del`, `nothing`, `space`
            - **Split:** Stratified **70% Train / 15% Validation / 15% Test**
            - **Image Resolution:** Resized to `128 × 128 × 3`
            """
        )

    with col2:
        st.markdown(
            """
            ### Model Architectures Compared
            1. **Custom CNN (Baseline from Scratch)**
               - 4 convolutional blocks (`32 → 64 → 128 → 256` filters) with Batch Normalization,
                 ReLU, MaxPooling, and Dropout
               - `GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.5) → Softmax(29)`
               - Optimizer: Adam (`lr=1e-3`)
            2. **VGG16 Feature Extraction (Frozen Base)**
               - Pretrained ImageNet VGG16 (`include_top=False`), **all conv layers frozen**
               - New classification head: `GAP → Dense(256, ReLU) → BatchNorm → Dropout(0.5) → Softmax(29)`
               - Optimizer: Adam (`lr=1e-3`)
            3. **VGG16 Fine-Tuning (Best Transfer Approach)**
               - Continues from best Feature Extraction weights
               - Unfreezes top convolutional block (**block5**, last 4 layers)
               - Recompiled with **low learning rate** (`Adam, lr=1e-5`) to adapt high-level features
                 without destroying pretrained low-level filters
            """
        )

    st.markdown("### Supported Classes")
    st.code(", ".join(class_names), language=None)

    sample_img = RESULTS_DIR / "sample_images.png"
    if sample_img.exists():
        st.markdown("### Sample Dataset Images")
        st.image(str(sample_img), use_container_width=True)


def main():
    render_header()
    class_names = load_class_names()
    available_models = get_available_models()
    selected_model = render_sidebar(available_models)

    tab_predict, tab_eval, tab_about = st.tabs(
        ["🔍 Live Prediction", "📊 Evaluation & Comparison", "ℹ️ About Project & Dataset"]
    )

    with tab_predict:
        render_predict_tab(selected_model, class_names)

    with tab_eval:
        render_evaluation_tab()

    with tab_about:
        render_about_tab(class_names)


if __name__ == "__main__":
    main()

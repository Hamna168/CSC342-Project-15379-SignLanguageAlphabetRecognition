# CSC-342(L) Final Term Project: Sign Language Alphabet Recognition (`TL-06`)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

## Student & Course Information
| Field | Details |
| :--- | :--- |
| **Student Name** | Hamna Qayum |
| **Registration Number** | 15379 |
| **Project ID** | TL-06 |
| **Project Title** | Sign Language Alphabet Recognition |
| **Course** | CSC-342(L): Artificial Neural Networks and Deep Learning |
| **Program** | BS Artificial Intelligence |
| **Instructor / Lab Engineer** | Muhammad Salman |
| **Institution** | City University of Science & Information Technology, Peshawar |
| **Presentation Date** | Wednesday, 30 December 2026 |
| **GitHub Repository** | [CSC342-Project-15379-SignLanguageAlphabetRecognition](https://github.com/Hamna168/CSC342-Project-15379-SignLanguageAlphabetRecognition) |
| **Live Streamlit App** | [csc342-project-15379-sign-language-alphabet-recognition.streamlit.app](https://csc342-project-15379-sign-language-alphabet-recognition.streamlit.app) |

---

## Project Description & Problem Statement
Communication barriers between deaf or hard-of-hearing individuals and people who do not understand sign language remain a significant real-world challenge in education, healthcare, and everyday interaction. Human interpreters are not always available.

This project develops an automated **American Sign Language (ASL) Alphabet Recognition** system using **Transfer Learning with VGG16** (both frozen feature extraction and fine-tuning with a low learning rate) and compares it directly against a **Custom CNN trained from scratch** across **loss, training time, accuracy, precision, recall, and F1-score**.

- **Input:** RGB hand gesture image (resized to `128 × 128 × 3`)
- **Output:** Predicted ASL class among **29 classes** (`A`–`Z`, `del`, `nothing`, `space`) with class confidence probabilities

---

## Dataset Source
- **Dataset:** ASL Alphabet (Kaggle)
- **URL:** https://www.kaggle.com/datasets/grassknoted/asl-alphabet
- **Size:** 87,000 RGB images (3,000 images per class, 29 classes)
- **Split (Stratified, zero data leakage):**
  - **Training:** 70% (60,900 images) — augmented with mild rotation, zoom, translation, and contrast jitter
  - **Validation:** 15% (13,050 images) — used for Early Stopping, ReduceLROnPlateau, and ModelCheckpoint
  - **Testing:** 15% (13,050 images) — strictly held out until final evaluation

See [`dataset/dataset_information.txt`](dataset/dataset_information.txt) for download instructions.

---

## Model Architectures (Three-Way Comparison)

1. **Custom CNN (Baseline from Scratch)**
   - 4 convolutional blocks (`32 → 64 → 128 → 256` filters) with `BatchNormalization`, `ReLU`, `MaxPooling2D`, and progressive `Dropout` (`0.20 → 0.35`)
   - Head: `GlobalAveragePooling2D → Dense(256, ReLU) → BatchNorm → Dropout(0.5) → Dense(29, Softmax)`
   - Optimizer: `Adam (lr=1e-3)` | Loss: `Categorical Crossentropy`
   - Preprocessing: Pixel scaling to `[0, 1]`

2. **VGG16 Feature Extraction (Frozen Pretrained Base)**
   - Backbone: `VGG16(weights='imagenet', include_top=False, input_shape=(128, 128, 3))`
   - All pretrained convolutional layers **frozen** (`base_model.trainable = False`)
   - Custom Head: `GlobalAveragePooling2D → Dense(256, ReLU) → BatchNorm → Dropout(0.5) → Dense(29, Softmax)`
   - Optimizer: `Adam (lr=1e-3)` | Loss: `Categorical Crossentropy`
   - Preprocessing: `tf.keras.applications.vgg16.preprocess_input`

3. **VGG16 Fine-Tuning (Unfrozen Top Block + Low Learning Rate)**
   - Continues from the trained Feature Extraction model
   - Unfreezes top convolutional block (`block5_conv1`, `block5_conv2`, `block5_conv3`, `block5_pool` — last 4 layers)
   - Recompiled with a **low learning rate**: `Adam (lr=1e-5)` to preserve low-level edge/texture features while adapting high-level features to ASL hand gestures

---

## Technologies Used
- **Language:** Python 3.11
- **Deep Learning:** TensorFlow / Keras
- **Data & Metrics:** NumPy, Pandas, scikit-learn, Pillow
- **Visualization:** Matplotlib, Seaborn
- **Web App & Deployment:** Streamlit, Streamlit Community Cloud
- **Version Control:** Git & GitHub
- **Reporting:** python-docx (Word report)

---

## Project Structure
```text
CSC342-Project-15379-SignLanguageAlphabetRecognition/
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── dataset/
│   └── dataset_information.txt         # Dataset source & download guide
├── notebooks/
│   └── model_training.ipynb            # Complete Colab/Jupyter training notebook
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, constants & hyperparameters
│   ├── data_loader.py                  # Stratified 70/15/15 split & tf.data pipelines
│   ├── models.py                       # Custom CNN, VGG16 FE & VGG16 FT builders
│   ├── train_and_evaluate.py           # End-to-end training & evaluation CLI
│   └── generate_report.py              # Builds the Word report (.docx) from real results
├── models/                             # Saved .keras models & class_names.json
├── results/                            # Curves, confusion matrices, CSV & JSON metrics
└── screenshots/                        # Streamlit application screenshots
```

---

## Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/Hamna168/CSC342-Project-15379-SignLanguageAlphabetRecognition.git
cd CSC342-Project-15379-SignLanguageAlphabetRecognition

# 2. Create and activate a virtual environment (Python 3.11 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Train the Models

### Option A: Google Colab (Recommended — Free T4 GPU)
1. Upload `notebooks/model_training.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select `Runtime → Change runtime type → T4 GPU`.
3. Run all cells — the notebook downloads the dataset automatically via `kagglehub` (no `kaggle.json` upload needed).
4. Download the generated `tl06_outputs.zip` and extract `models/` and `results/` into this repository.

### Option B: Local Training CLI
```bash
# Automatically downloads via kagglehub if not already present locally
python -m src.train_and_evaluate
# Or point to an existing local copy:
python -m src.train_and_evaluate --data-dir dataset/asl_alphabet_train
# Optional faster run with a subset per class:
python -m src.train_and_evaluate --max-per-class 1000
```

---

## How to Run the Streamlit App Locally
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Deploy on Streamlit Community Cloud
1. Push this complete repository (including trained `.keras` model or external download link if >100 MB, `app.py`, `requirements.txt`, `results/`, and `README.md`) to GitHub.
2. Visit [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select `Hamna168/CSC342-Project-15379-SignLanguageAlphabetRecognition`, branch `main`, and main file `app.py`.
4. Click **Deploy** and update the **Live Streamlit App** link at the top of this README.

---

## Evaluation Results (Three-Way Comparison)

Evaluated on the strictly held-out 15% test set (**13,050 images** across 29 balanced classes; `128 × 128 × 3` resolution; trained on Google Colab T4 GPU via `notebooks/model_training.ipynb`):

| Model | Test Loss | Accuracy | Precision | Recall | F1-Score | Training Time (s) | Epochs | Trainable Params | Total Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | `0.00071` | **99.985%** | 99.985% | 99.985% | 99.985% | 6,289.28 s | 20 | 656,381 | 658,301 |
| **VGG16 Feature Extraction** | `0.34378` | **88.567%** | 89.697% | 88.567% | 88.732% | 4,134.54 s | 12 | 139,293 | 14,854,493 |
| **VGG16 Fine-Tuned** | `0.00335` | **99.954%** | 99.954% | 99.954% | 99.954% | 3,421.86 s | 10 | 7,218,717 | 14,854,493 |

All generated curves, confusion matrices, and the three-way comparison chart are saved in [`results/`](results/).

---

## Screenshots
Place screenshots of your deployed Streamlit app in `screenshots/` and reference them here:
- `screenshots/application_home.png`
- `screenshots/application_prediction.png`
- `screenshots/application_comparison.png`

---

## Regenerating the Word Report
After training finishes and screenshots are added:
```bash
python -m src.generate_report
```
This builds `CSC342_TL06_15379_HamnaQayum_Report.docx` automatically with real metrics, comparison tables, embedded graphs, and screenshots.

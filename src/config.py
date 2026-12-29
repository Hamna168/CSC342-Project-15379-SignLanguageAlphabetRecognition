"""Shared configuration, paths, and hyperparameters for TL-06.

Course: CSC-342(L) Artificial Neural Networks and Deep Learning
Student: Hamna Qayum (Registration ID: 15379)
Project: TL-06 - Sign Language Alphabet Recognition
"""

from pathlib import Path

# Project metadata
STUDENT_NAME = "Hamna Qayum"
REGISTRATION_ID = "15379"
PROJECT_ID = "TL-06"
PROJECT_TITLE = "Sign Language Alphabet Recognition"
COURSE_CODE = "CSC-342(L)"
COURSE_TITLE = "Artificial Neural Networks and Deep Learning"
INSTRUCTOR_NAME = "Muhammad Salman"
INSTITUTION = "City University of Science & Information Technology, Peshawar"
DEPARTMENT = "Department of Computer Science"
PROGRAM = "BS Artificial Intelligence"
PRESENTATION_DATE = "Wednesday, 30 December 2026"

DATASET_NAME = "ASL Alphabet (Kaggle)"
DATASET_URL = "https://www.kaggle.com/datasets/grassknoted/asl-alphabet"
GITHUB_PROFILE = "https://github.com/Hamna168"
GITHUB_REPO_NAME = "CSC342-Project-15379-SignLanguageAlphabetRecognition"
GITHUB_REPO_URL = f"{GITHUB_PROFILE}/{GITHUB_REPO_NAME}"

# Directory structure
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

# 29 ASL Alphabet classes (alphabetical order matches directory traversal)
CLASS_NAMES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space",
]
NUM_CLASSES = len(CLASS_NAMES)

# Image and training hyperparameters
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

BATCH_SIZE = 32
SEED = 42

# Dataset split ratios (strictly 70 / 15 / 15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Default subset cap per class (set to None to use all 3,000 images/class = 87,000 total)
# Useful for faster prototyping on CPU or limited GPU time.
MAX_IMAGES_PER_CLASS = None

# Training epochs and learning rates
CUSTOM_CNN_EPOCHS = 20
CUSTOM_CNN_LR = 1e-3

VGG16_FE_EPOCHS = 12
VGG16_FE_LR = 1e-3

VGG16_FT_EPOCHS = 10
VGG16_FT_LR = 1e-5          # Low learning rate for fine-tuning pretrained layers
VGG16_UNFREEZE_LAYERS = 4   # Unfreeze top conv block (block5_conv1..block5_pool)

# Model artifact paths
CUSTOM_CNN_PATH = MODELS_DIR / "custom_cnn.keras"
VGG16_FE_PATH = MODELS_DIR / "vgg16_feature_extraction.keras"
VGG16_FT_PATH = MODELS_DIR / "vgg16_fine_tuned.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# Evaluation output paths
METRICS_JSON_PATH = RESULTS_DIR / "metrics_summary.json"
COMPARISON_CSV_PATH = RESULTS_DIR / "model_comparison.csv"

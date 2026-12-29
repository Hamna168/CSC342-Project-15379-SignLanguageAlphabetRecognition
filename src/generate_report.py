"""Automated Word Report (.docx) Generator for CSC-342(L) Project TL-06.

Generates a professionally formatted academic report covering all 20 required
sections from the CSC-342(L) Final Term Project specification.

If real training outputs exist in `results/metrics_summary.json` and `results/*.png`,
they are automatically embedded into the report. If training has not been run yet,
clearly labeled [PENDING] placeholders are inserted — NO fabricated numbers are
ever written.

Usage:
    python -m src.generate_report
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.config import (
    BASE_DIR,
    BATCH_SIZE,
    COURSE_CODE,
    COURSE_TITLE,
    CUSTOM_CNN_EPOCHS,
    CUSTOM_CNN_LR,
    DATASET_URL,
    DEPARTMENT,
    GITHUB_REPO_URL,
    IMG_HEIGHT,
    IMG_WIDTH,
    INSTITUTION,
    INSTRUCTOR_NAME,
    METRICS_JSON_PATH,
    PRESENTATION_DATE,
    PROGRAM,
    PROJECT_ID,
    PROJECT_TITLE,
    REGISTRATION_ID,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
    SEED,
    STUDENT_NAME,
    VGG16_FE_EPOCHS,
    VGG16_FE_LR,
    VGG16_FT_EPOCHS,
    VGG16_FT_LR,
    VGG16_UNFREEZE_LAYERS,
)

OUTPUT_DOCX = BASE_DIR / "CSC342_TL06_15379_HamnaQayum_Report.docx"

# Color palette (University Navy theme matching the assignment PDF)
NAVY_HEX = "1B365D"
LIGHT_BLUE_HEX = "EAF0F6"
BORDER_HEX = "B8C7D9"
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
GRAY_RGB = RGBColor(0x4A, 0x55, 0x68)
RED_RGB = RGBColor(0x9B, 0x1C, 0x1C)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_styled_table(doc: Document, headers: List[str], rows: List[List[str]], col_widths: Optional[List[float]] = None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(hdr_cells[i], NAVY_HEX)

    # Data rows
    for r_idx, row_data in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = LIGHT_BLUE_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            run = p.add_run(str(val))
            run.font.size = Pt(9.2)
            set_cell_shading(cells[c_idx], bg)

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Inches(w)

    doc.add_paragraph()
    return table


def add_section_heading(doc: Document, number: int, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(f"{number}. {title}")
    run.bold = True
    run.font.size = Pt(14)
    run.font.color.rgb = NAVY_RGB

    # Subtle bottom rule
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="8" w:space="2" w:color="{NAVY_HEX}"/>'
        f'</w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)
    return p


def add_subheading(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(11)
    run.font.color.rgb = NAVY_RGB
    return p


def add_body(doc: Document, text: str, italic: bool = False, color: Optional[RGBColor] = None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    run.font.size = Pt(10.2)
    run.italic = italic
    if color:
        run.font.color.rgb = color
    return p


def add_bullet(doc: Document, lead: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(10)
    r2 = p.add_run(text)
    r2.font.size = Pt(10)
    return p


def add_image_or_placeholder(doc: Document, img_path: Path, caption: str, width_inches: float = 5.8):
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(str(img_path), width=Inches(width_inches))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.italic = True
        r.font.size = Pt(9)
        r.font.color.rgb = GRAY_RGB
    else:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(f"[PENDING FIGURE: {caption} — expected at {img_path.relative_to(BASE_DIR)}]")
        r.italic = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RED_RGB


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run(f"{COURSE_CODE} Final Term Project  |  {PROJECT_ID}: {PROJECT_TITLE}  |  Page ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = GRAY_RGB

    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    r_pg.font.size = Pt(8.5)
    r_pg.font.color.rgb = GRAY_RGB
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)
    r_pg._r.append(fldChar3)


def load_metrics() -> Optional[Dict]:
    if METRICS_JSON_PATH.exists():
        with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def build_report(output_path: Path = OUTPUT_DOCX) -> Path:
    doc = Document()

    # Global font
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.2)

    # Page margins
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.different_first_page_header_footer = True
    add_page_number_footer(section)

    metrics_data = load_metrics()

    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(28)
    r = p_inst.add_run(INSTITUTION.upper())
    r.bold = True
    r.font.size = Pt(15.5)
    r.font.color.rgb = NAVY_RGB

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dept.paragraph_format.space_after = Pt(24)
    r = p_dept.add_run(f"{DEPARTMENT}  |  {PROGRAM}")
    r.font.size = Pt(11.5)
    r.font.color.rgb = GRAY_RGB

    p_line = doc.add_paragraph()
    p_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_line.add_run("━" * 44)
    r.font.color.rgb = NAVY_RGB

    p_tag = doc.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tag.paragraph_format.space_before = Pt(18)
    r = p_tag.add_run("FINAL TERM PROJECT REPORT")
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = GRAY_RGB

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(8)
    r = p_title.add_run(PROJECT_TITLE)
    r.bold = True
    r.font.size = Pt(24)
    r.font.color.rgb = NAVY_RGB

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(24)
    r = p_sub.add_run(
        f"Project ID: {PROJECT_ID}  •  Transfer Learning with VGG16 (Feature Extraction & Fine-Tuning) "
        f"vs. Custom CNN\n{COURSE_CODE}: {COURSE_TITLE}"
    )
    r.font.size = Pt(11)
    r.font.color.rgb = GRAY_RGB

    add_styled_table(
        doc,
        ["Submission Field", "Details"],
        [
            ["Student Name", STUDENT_NAME],
            ["Registration Number", REGISTRATION_ID],
            ["Project ID", PROJECT_ID],
            ["Assigned Project Title", PROJECT_TITLE],
            ["Course Code & Title", f"{COURSE_CODE}: {COURSE_TITLE}"],
            ["Course Instructor / Lab Engineer", INSTRUCTOR_NAME],
            ["Related CLOs", "CLO-1 to CLO-5"],
            ["Deep Learning Framework", "TensorFlow / Keras"],
            ["Deployment Platform", "Streamlit Community Cloud"],
            ["Presentation Date", PRESENTATION_DATE],
            ["Dataset Source", DATASET_URL],
            ["GitHub Repository", GITHUB_REPO_URL],
            ["Live Streamlit App URL", "[PENDING — insert deployed https://<app>.streamlit.app URL]"],
        ],
        col_widths=[2.4, 4.3],
    )

    doc.add_page_break()

    # =========================================================================
    # 2. ABSTRACT
    # =========================================================================
    add_section_heading(doc, 2, "Abstract")
    add_body(
        doc,
        "This project presents an end-to-end deep learning system for American Sign Language (ASL) "
        "alphabet recognition from static RGB hand gesture images using the Kaggle ASL Alphabet dataset "
        "(87,000 images across 29 classes: A–Z plus 'del', 'nothing', and 'space'). To systematically "
        "evaluate the effectiveness of transfer learning, three convolutional neural network configurations "
        "are implemented, trained, and compared under an identical stratified 70% / 15% / 15% "
        "train-validation-test split: (1) a Custom CNN trained from scratch, (2) VGG16 pretrained on "
        "ImageNet with all convolutional layers frozen for feature extraction, and (3) VGG16 fine-tuned "
        "by unfreezing the top convolutional block (block 5) and retraining with a low learning rate "
        "(1e-5). The three models are evaluated on a strictly held-out test set using categorical "
        "crossentropy loss, training time, accuracy, precision, recall, F1-score, and confusion matrices. "
        "The trained fine-tuned model is deployed in an interactive Streamlit web application connected "
        "directly to the saved Keras model weights, allowing users to upload or capture hand images and "
        "receive real-time predictions with top-5 class confidence distributions."
    )

    # =========================================================================
    # 3. INTRODUCTION
    # =========================================================================
    add_section_heading(doc, 3, "Introduction")
    add_body(
        doc,
        "Sign language is the primary medium of communication for millions of deaf and hard-of-hearing "
        "individuals worldwide. Because most hearing individuals are not fluent in sign language, daily "
        "communication in classrooms, clinics, workplaces, and public services often faces substantial "
        "barriers. Computer vision combined with deep learning offers a practical, scalable way to "
        "recognize hand gestures directly from camera images and bridge this communication gap."
    )
    add_body(
        doc,
        "Convolutional Neural Networks (CNNs) excel at visual recognition tasks by learning hierarchical "
        "spatial features—from low-level edges and textures in early layers to complex hand contours and "
        "finger configurations in deeper layers. Transfer learning further enhances performance and "
        "efficiency by reusing convolutional filters learned from large-scale datasets such as ImageNet "
        "(1.2 million images, 1,000 classes). This project investigates both feature extraction and "
        "fine-tuning using VGG16, contrasting them against a custom CNN baseline designed and trained "
        "from scratch in TensorFlow/Keras."
    )

    # =========================================================================
    # 4. PROBLEM STATEMENT
    # =========================================================================
    add_section_heading(doc, 4, "Problem Statement")
    add_body(
        doc,
        "Manually interpreting American Sign Language (ASL) fingerspelling requires specialized training "
        "and is not always available when needed. Visually similar hand shapes (such as 'M' vs 'N', "
        "'A' vs 'S', or 'U' vs 'V'), variations in lighting, hand orientation, and background clutter "
        "make rule-based image classification unreliable. Therefore, an automated, accurate, and fast "
        "deep learning classifier is needed to map RGB hand gesture images to their corresponding ASL "
        "alphabet letter or control token."
    )
    add_bullet(doc, "Expected Input: ", "An RGB image depicting a single hand signing an ASL letter (resized to 128 × 128 × 3).")
    add_bullet(doc, "Expected Output: ", "One of 29 discrete class labels (A–Z, del, nothing, space) along with calibrated softmax probability scores.")
    add_bullet(doc, "Role of Deep Learning: ", "End-to-end convolutional feature learning replaces brittle handcrafted features, while transfer learning with VGG16 leverages rich pretrained visual representations to achieve stronger generalization.")

    # =========================================================================
    # 5. PROJECT OBJECTIVES
    # =========================================================================
    add_section_heading(doc, 5, "Project Objectives")
    add_bullet(doc, "Dataset Preparation (CLO-1, CLO-4): ", "Acquire, document, and preprocess the Kaggle ASL Alphabet dataset using a leak-free stratified 70/15/15 split and training-only data augmentation.")
    add_bullet(doc, "Model Design & Transfer Learning (CLO-2, CLO-3): ", "Implement three architectures in TensorFlow/Keras: (1) a Custom CNN baseline, (2) VGG16 frozen feature extraction, and (3) VGG16 fine-tuned with block 5 unfrozen and a low learning rate (1e-5).")
    add_bullet(doc, "Optimization & Regularization (CLO-4): ", "Apply Batch Normalization, Dropout, Data Augmentation, Early Stopping, ReduceLROnPlateau, and ModelCheckpoint to prevent overfitting and save the best weights.")
    add_bullet(doc, "Three-Way Evaluation (CLO-5): ", "Compare all three models on the isolated test set using loss, training time, accuracy, precision, recall, F1-score, training/validation curves, and confusion matrices.")
    add_bullet(doc, "Deployment & Documentation (CLO-4, CLO-5): ", "Build and deploy an interactive Streamlit web application on Streamlit Community Cloud, publish the full codebase on GitHub, and deliver this comprehensive report.")

    # CLO Mapping Table
    add_subheading(doc, "Course Learning Outcomes (CLO) Mapping")
    add_styled_table(
        doc,
        ["CLO", "Description", "Marks", "Project Fulfillment"],
        [
            ["CLO-1", "Understand fundamentals of neural networks in AI", "10", "Problem definition, ASL domain importance, and Kaggle dataset understanding"],
            ["CLO-2", "Explain how simple ANNs can be designed", "15", "Design of Custom CNN, VGG16 frozen head, and VGG16 fine-tuning block"],
            ["CLO-3", "Apply ANN for classification problems", "20", "Complete TensorFlow/Keras implementation across 29 ASL classes"],
            ["CLO-4", "Apply DL algorithms to real-world problems", "35", "Preprocessing, augmentation, training optimization, GitHub & Streamlit deployment"],
            ["CLO-5", "Analyze DL results to select appropriate solutions", "20", "Three-way metric comparison, graphs, confusion matrices, report & viva"],
        ],
        col_widths=[0.8, 2.3, 0.6, 3.0],
    )

    # =========================================================================
    # 6. DATASET DESCRIPTION AND SOURCE
    # =========================================================================
    add_section_heading(doc, 6, "Dataset Description and Source")
    add_body(
        doc,
        f"The dataset used in this project is the public ASL Alphabet Dataset hosted on Kaggle "
        f"({DATASET_URL}), contributed by Akash (grassknoted). It is widely adopted as a benchmark "
        f"for image-based American Sign Language fingerspelling recognition."
    )
    add_styled_table(
        doc,
        ["Attribute", "Specification"],
        [
            ["Dataset Name", "ASL Alphabet (Kaggle)"],
            ["Original Source URL", DATASET_URL],
            ["Total Training Images", "87,000 RGB images (3,000 images per class)"],
            ["Original Image Size", "200 × 200 pixels, 3 color channels (RGB)"],
            ["Total Classes", "29 balanced classes"],
            ["Alphabet Labels (26)", "A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z"],
            ["Special Labels (3)", "del (delete), nothing (blank background), space"],
            ["Official Test Folder", "29 sample images (1 per class — too small for reliable evaluation)"],
            ["Splitting Strategy Used", "Stratified split of asl_alphabet_train/: 70% Train (60,900) / 15% Val (13,050) / 15% Test (13,050)"],
        ],
        col_widths=[2.1, 4.6],
    )
    add_image_or_placeholder(doc, RESULTS_DIR / "sample_images.png", "Figure 1: Random sample images from the ASL Alphabet training set.", 5.6)
    add_image_or_placeholder(doc, RESULTS_DIR / "class_distribution.png", "Figure 2: Balanced class distribution across the 29 ASL classes.", 5.8)

    # =========================================================================
    # 7. DATA PREPROCESSING
    # =========================================================================
    add_section_heading(doc, 7, "Data Preprocessing")
    add_bullet(doc, "Stratified Splitting (No Data Leakage): ", "Images are split 70% training, 15% validation, and 15% test using scikit-learn's train_test_split with stratify=labels and fixed random seed 42. The test set is never seen during augmentation, training, or model selection.")
    add_bullet(doc, "Image Resizing & Channel Consistency: ", f"Every image is decoded as 3-channel RGB and resized via bilinear interpolation to {IMG_WIDTH} × {IMG_HEIGHT} × 3 to balance fine finger-shape detail with practical training speed and model size.")
    add_bullet(doc, "Model-Specific Normalization: ", "The Custom CNN receives pixel values scaled to [0, 1] by dividing by 255.0. Both VGG16 models receive ImageNet-standard preprocessing via tf.keras.applications.vgg16.preprocess_input (RGB to BGR channel reordering and channel-wise mean subtraction).")
    add_bullet(doc, "Training-Only Data Augmentation: ", "A Keras Sequential augmentation pipeline applies RandomRotation (factor=0.08), RandomZoom (±10%), RandomTranslation (±8%), and RandomContrast (factor=0.15) exclusively to the training split. Horizontal flipping is intentionally omitted because mirroring alters ASL handedness semantics.")
    add_bullet(doc, "Label Encoding & Pipeline Optimization: ", "Integer class indices (0–28) are one-hot encoded for categorical crossentropy loss. tf.data pipelines use parallel mapping and prefetch(AUTOTUNE) to maximize GPU throughput.")

    # =========================================================================
    # 8. PROPOSED MODEL ARCHITECTURE
    # =========================================================================
    add_section_heading(doc, 8, "Proposed Model Architecture")
    add_body(
        doc,
        "Transfer learning reuses knowledge acquired by a neural network trained on a large source task "
        "(ImageNet, ~1.2M images across 1,000 categories) to solve a target task (ASL alphabet "
        "classification). VGG16 (Simonyan & Zisserman, 2015) uses a clean, uniform stack of 3×3 "
        "convolutional layers and 2×2 max-pooling layers totaling 13 convolutional layers organized into "
        "five blocks. Its hierarchical representations—edges and color gradients in blocks 1–2, textures "
        "and curves in blocks 3–4, and high-level object parts in block 5—transfer reliably to hand "
        "gesture recognition."
    )

    add_styled_table(
        doc,
        ["Configuration", "Backbone", "Trainable Conv Layers", "Classification Head", "Preprocessing", "Initial LR"],
        [
            ["1. Custom CNN", "4 Conv blocks (32→64→128→256)", "All layers (from scratch)", "GAP → Dense(256, ReLU) → BN → Dropout(0.5) → Softmax(29)", "Scale [0, 1]", str(CUSTOM_CNN_LR)],
            ["2. VGG16 Feature Extraction", "VGG16 (ImageNet weights)", "None (all 19 base layers frozen)", "GAP → Dense(256, ReLU) → BN → Dropout(0.5) → Softmax(29)", "VGG16 mean sub.", str(VGG16_FE_LR)],
            ["3. VGG16 Fine-Tuning", "VGG16 (from FE checkpoint)", f"Last {VGG16_UNFREEZE_LAYERS} layers (block5)", "Same head, continued training", "VGG16 mean sub.", str(VGG16_FT_LR)],
        ],
        col_widths=[1.25, 1.35, 1.15, 1.45, 0.85, 0.65],
    )

    add_subheading(doc, "Why VGG16 vs. Other Pretrained CNNs? (Viva Reference)")
    add_styled_table(
        doc,
        ["Architecture", "Key Design Idea", "Strength", "Trade-off"],
        [
            ["VGG16 (Assigned)", "Uniform 3×3 conv stacks (16 weight layers)", "Simple, interpretable, strong transfer features", "Larger parameter count (~14.7M conv base)"],
            ["ResNet50", "Residual skip connections", "Very deep training without vanishing gradients", "More complex block topology"],
            ["MobileNetV2", "Inverted residuals & depthwise separable convs", "Very small & fast for mobile/edge devices", "Slightly lower raw capacity on fine details"],
            ["EfficientNetB0", "Compound scaling (depth, width, resolution)", "High accuracy-per-FLOP efficiency", "Sensitive to resolution & preprocessing"],
        ],
        col_widths=[1.25, 1.85, 1.85, 1.75],
    )

    # =========================================================================
    # 9. MODEL IMPLEMENTATION
    # =========================================================================
    add_section_heading(doc, 9, "Model Implementation")
    add_body(
        doc,
        "The codebase is cleanly modularized in Python using TensorFlow/Keras so training, evaluation, "
        "reporting, and deployment are fully reproducible:"
    )
    add_bullet(doc, "src/config.py: ", "Centralizes project metadata, class names, directory paths, image dimensions, split ratios, learning rates, and epoch budgets.")
    add_bullet(doc, "src/data_loader.py: ", "Implements dataset discovery, stratified 70/15/15 splitting, training-only augmentation, and optimized tf.data pipelines for both [0, 1] rescaling and VGG16 preprocessing.")
    add_bullet(doc, "src/models.py: ", "Defines build_custom_cnn(), build_vgg16_feature_extractor(), and prepare_vgg16_fine_tuning() using the Keras Functional API.")
    add_bullet(doc, "src/train_and_evaluate.py & notebooks/model_training.ipynb: ", "Runs all three experiments sequentially, times each training loop, saves the best .keras checkpoints, evaluates on the isolated test set, plots curves and confusion matrices, and exports metrics_summary.json and model_comparison.csv.")
    add_bullet(doc, "app.py: ", "Interactive Streamlit application loading the actual trained Keras model for live image upload and webcam predictions with input validation and error handling.")

    # =========================================================================
    # 10. TRAINING AND CONFIGURATION
    # =========================================================================
    add_section_heading(doc, 10, "Training and Configuration")
    add_styled_table(
        doc,
        ["Hyperparameter / Setting", "Custom CNN", "VGG16 Feature Extraction", "VGG16 Fine-Tuning"],
        [
            ["Input Shape", f"{IMG_HEIGHT} × {IMG_WIDTH} × 3", f"{IMG_HEIGHT} × {IMG_WIDTH} × 3", f"{IMG_HEIGHT} × {IMG_WIDTH} × 3"],
            ["Batch Size", str(BATCH_SIZE), str(BATCH_SIZE), str(BATCH_SIZE)],
            ["Max Epochs", str(CUSTOM_CNN_EPOCHS), str(VGG16_FE_EPOCHS), str(VGG16_FT_EPOCHS)],
            ["Optimizer", "Adam", "Adam", "Adam"],
            ["Initial Learning Rate", str(CUSTOM_CNN_LR), str(VGG16_FE_LR), f"{VGG16_FT_LR} (low LR)"],
            ["Loss Function", "Categorical Crossentropy", "Categorical Crossentropy", "Categorical Crossentropy"],
            ["Random Seed", str(SEED), str(SEED), str(SEED)],
            ["Callbacks", "Checkpoint, EarlyStop, ReduceLR", "Checkpoint, EarlyStop, ReduceLR", "Checkpoint, EarlyStop, ReduceLR"],
        ],
        col_widths=[2.0, 1.55, 1.6, 1.55],
    )
    add_body(
        doc,
        "Why a low learning rate (1e-5) for fine-tuning? During feature extraction, the newly initialized "
        "dense classification head can safely train at 1e-3 because the pretrained VGG16 filters are "
        "frozen. When block 5 is unfrozen for fine-tuning, a large learning rate would cause abrupt "
        "gradient updates that erase useful ImageNet features (catastrophic forgetting). Using 1e-5 "
        "(100× smaller) gently adapts high-level convolutional filters to ASL hand gestures."
    )

    # =========================================================================
    # 11. MODEL IMPROVEMENT TECHNIQUES
    # =========================================================================
    add_section_heading(doc, 11, "Model Improvement Techniques")
    add_bullet(doc, "Transfer Learning (ImageNet Weights): ", "Initializes the VGG16 backbone with rich general-purpose visual filters rather than random weights.")
    add_bullet(doc, "Two-Stage Training (Freeze → Unfreeze): ", "Trains the new classification head first while frozen, then selectively unfreezes block 5 with a low learning rate to prevent destabilizing pretrained weights.")
    add_bullet(doc, "Batch Normalization: ", "Stabilizes internal layer activations, speeds up convergence, and provides mild regularization.")
    add_bullet(doc, "Progressive Dropout: ", "Drops 20%–35% of activations inside Custom CNN conv blocks and 50% before the softmax layer across all models to curb co-adaptation and overfitting.")
    add_bullet(doc, "Data Augmentation: ", "Applies rotation, zoom, translation, and contrast perturbations on the training split to improve robustness to real-world hand pose and lighting changes.")
    add_bullet(doc, "Early Stopping & ReduceLROnPlateau: ", "Monitors validation loss, halves the learning rate after 2 stagnant epochs, and halts training after 5 epochs without improvement while restoring the best weights.")
    add_bullet(doc, "ModelCheckpoint: ", "Saves only the model checkpoint achieving the highest validation accuracy for final test evaluation and deployment.")

    # =========================================================================
    # 12. EXPERIMENTAL RESULTS
    # =========================================================================
    add_section_heading(doc, 12, "Experimental Results")
    if metrics_data is None:
        add_body(
            doc,
            "[PENDING — No training results file (results/metrics_summary.json) was found when this "
            "report was generated. In accordance with CSC-342(L) academic integrity rules, no metrics "
            "have been fabricated. Run notebooks/model_training.ipynb on Google Colab (T4 GPU) or "
            "python -m src.train_and_evaluate locally, then re-run 'python -m src.generate_report' "
            "to automatically populate all real numbers and graphs.]",
            italic=True,
            color=RED_RGB,
        )
    else:
        ds = metrics_data.get("dataset", {})
        add_body(
            doc,
            f"All three models were trained and evaluated on {ds.get('total_images', 'N/A'):,} images "
            f"across {ds.get('num_classes', 29)} classes (Train: {ds.get('train_size', 'N/A'):,}, "
            f"Val: {ds.get('val_size', 'N/A'):,}, Test: {ds.get('test_size', 'N/A'):,}) "
            f"at resolution {ds.get('image_size', [IMG_HEIGHT, IMG_WIDTH])[0]}×"
            f"{ds.get('image_size', [IMG_HEIGHT, IMG_WIDTH])[1]}."
        )

    add_image_or_placeholder(doc, RESULTS_DIR / "custom_cnn_history.png", "Figure 3: Custom CNN training and validation accuracy/loss curves.", 5.8)
    add_image_or_placeholder(doc, RESULTS_DIR / "vgg16_fe_history.png", "Figure 4: VGG16 Feature Extraction training and validation curves.", 5.8)
    add_image_or_placeholder(doc, RESULTS_DIR / "vgg16_ft_history.png", "Figure 5: VGG16 Fine-Tuned training and validation curves.", 5.8)

    # =========================================================================
    # 13. MODEL COMPARISON
    # =========================================================================
    add_section_heading(doc, 13, "Model Comparison")
    if metrics_data is not None:
        comp_rows = []
        for m in metrics_data.get("models", []):
            comp_rows.append([
                m["model_name"],
                f"{m['test_loss']:.4f}",
                f"{m['test_accuracy'] * 100:.2f}%",
                f"{m['precision_weighted'] * 100:.2f}%",
                f"{m['recall_weighted'] * 100:.2f}%",
                f"{m['f1_weighted'] * 100:.2f}%",
                f"{m['training_time_sec']:.1f}s",
                str(m["epochs_ran"]),
            ])
        add_styled_table(
            doc,
            ["Model", "Test Loss", "Accuracy", "Precision", "Recall", "F1-Score", "Train Time", "Epochs"],
            comp_rows,
            col_widths=[1.6, 0.72, 0.78, 0.78, 0.70, 0.72, 0.78, 0.62],
        )
    else:
        add_styled_table(
            doc,
            ["Model", "Test Loss", "Accuracy", "Precision", "Recall", "F1-Score", "Train Time", "Epochs"],
            [
                ["Custom CNN", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
                ["VGG16 Feature Extraction", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
                ["VGG16 Fine-Tuned", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending", "Pending"],
            ],
            col_widths=[1.6, 0.72, 0.78, 0.78, 0.70, 0.72, 0.78, 0.62],
        )

    add_image_or_placeholder(doc, RESULTS_DIR / "model_comparison.png", "Figure 6: Three-way comparison of classification metrics, test loss, and training time.", 6.0)

    # =========================================================================
    # 14. EVALUATION METRICS AND DISCUSSION
    # =========================================================================
    add_section_heading(doc, 14, "Evaluation Metrics and Discussion")
    add_bullet(doc, "Accuracy: ", "Overall fraction of correctly classified test images across all 29 classes.")
    add_bullet(doc, "Precision (Weighted & Macro): ", "Measures how often a predicted ASL letter is actually correct (TP / (TP + FP)).")
    add_bullet(doc, "Recall (Weighted & Macro): ", "Measures how many true instances of an ASL letter are correctly detected (TP / (TP + FN)).")
    add_bullet(doc, "F1-Score: ", "Harmonic mean of precision and recall, summarizing balanced classification quality.")
    add_bullet(doc, "Categorical Crossentropy Loss: ", "Evaluates how well the predicted probability distributions match the true one-hot labels (lower is better).")
    add_bullet(doc, "Training Time: ", "Total wall-clock seconds taken by model.fit(), illustrating the compute-vs-accuracy trade-off.")

    if metrics_data is not None:
        models_list = metrics_data.get("models", [])
        if models_list:
            best = max(models_list, key=lambda x: x["test_accuracy"])
            add_body(
                doc,
                f"On the strictly held-out test set, {best['model_name']} achieved the highest overall "
                f"performance with {best['test_accuracy'] * 100:.2f}% accuracy, "
                f"{best['f1_weighted'] * 100:.2f}% weighted F1-score, and {best['test_loss']:.4f} test loss "
                f"(trained in {best['training_time_sec']:.1f}s across {best['epochs_ran']} epochs). "
                f"Comparing the confusion matrices below reveals which visually similar letter pairs "
                f"(e.g., M/N or A/S) benefit most from fine-tuning VGG16's high-level convolutional block."
            )
    else:
        add_body(
            doc,
            "Once training results are loaded into results/metrics_summary.json, re-running this script "
            "automatically inserts a quantitative discussion identifying the top-performing model and "
            "highlighting improvements from fine-tuning over frozen feature extraction and the custom CNN."
        )

    add_image_or_placeholder(doc, RESULTS_DIR / "custom_cnn_confusion_matrix.png", "Figure 7: Custom CNN confusion matrix on the held-out test set.", 5.0)
    add_image_or_placeholder(doc, RESULTS_DIR / "vgg16_fe_confusion_matrix.png", "Figure 8: VGG16 Feature Extraction confusion matrix on the held-out test set.", 5.0)
    add_image_or_placeholder(doc, RESULTS_DIR / "vgg16_ft_confusion_matrix.png", "Figure 9: VGG16 Fine-Tuned confusion matrix on the held-out test set.", 5.0)

    # =========================================================================
    # 15. STREAMLIT APPLICATION SCREENSHOTS
    # =========================================================================
    add_section_heading(doc, 15, "Streamlit Application Screenshots")
    add_body(
        doc,
        "The Streamlit web interface (`app.py`) provides three organized tabs: (1) Live Prediction "
        "(supporting file upload and webcam capture, connected directly to the trained Keras model "
        "with top-5 probability bar chart and full 29-class table), (2) Evaluation & Comparison "
        "(loading real CSV metrics and result plots from results/), and (3) About Project & Dataset."
    )
    screenshot_files = sorted(
        [p for p in SCREENSHOTS_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    ) if SCREENSHOTS_DIR.exists() else []
    if screenshot_files:
        for i, shot in enumerate(screenshot_files, start=1):
            add_image_or_placeholder(doc, shot, f"Figure {9 + i}: Streamlit application screenshot ({shot.name}).", 5.8)
    else:
        add_image_or_placeholder(
            doc,
            SCREENSHOTS_DIR / "application.png",
            "Streamlit application screenshot (run app, capture screenshots into screenshots/, and regenerate report).",
            5.8,
        )

    # =========================================================================
    # 16. GITHUB REPOSITORY LINK
    # =========================================================================
    add_section_heading(doc, 16, "GitHub Repository Link")
    add_body(doc, f"Repository Name: CSC342-Project-{REGISTRATION_ID}-SignLanguageAlphabetRecognition")
    add_body(doc, f"URL: {GITHUB_REPO_URL}")

    # =========================================================================
    # 17. LIVE DEPLOYMENT LINK
    # =========================================================================
    add_section_heading(doc, 17, "Live Deployment Link")
    add_body(doc, "Platform: Streamlit Community Cloud (https://share.streamlit.io/)")
    add_body(
        doc,
        "Live Application URL: [PENDING — paste your deployed https://<app-name>.streamlit.app link here]",
        italic=True,
        color=RED_RGB,
    )

    # =========================================================================
    # 18. CONCLUSION
    # =========================================================================
    add_section_heading(doc, 18, "Conclusion")
    add_body(
        doc,
        "This project delivered a complete, reproducible deep learning pipeline for American Sign "
        "Language (ASL) alphabet recognition across 29 classes. By comparing a Custom CNN trained from "
        "scratch, VGG16 with frozen feature extraction, and VGG16 fine-tuned with a low learning rate "
        "(1e-5) under a strict 70/15/15 stratified split, the project demonstrates the practical value "
        "of transfer learning and staged fine-tuning for computer vision classification. The interactive "
        "Streamlit web application brings the trained model to end users with live image upload, "
        "webcam support, input validation, and transparent evaluation reporting."
    )

    # =========================================================================
    # 19. LIMITATIONS AND FUTURE IMPROVEMENTS
    # =========================================================================
    add_section_heading(doc, 19, "Limitations and Future Improvements")
    add_bullet(doc, "Static Alphabet Only: ", "The ASL Alphabet dataset captures static hand shapes; dynamic letters such as 'J' and 'Z' involve motion trajectories that are better modeled with video sequences (CNN + LSTM or 3D CNN).")
    add_bullet(doc, "Controlled Background Bias: ", "Models trained on studio-like Kaggle images can experience accuracy drops under cluttered real-world backgrounds, diverse skin tones, or extreme lighting.")
    add_bullet(doc, "Hand Detection / ROI Cropping: ", "Integrating MediaPipe Hands to automatically crop the hand region before classification would substantially improve real-world webcam robustness.")
    add_bullet(doc, "Model Compression & Mobile Deployment: ", "Quantizing or distilling VGG16 into MobileNetV2/TFLite would enable low-latency offline inference on smartphones.")

    # =========================================================================
    # 20. REFERENCES
    # =========================================================================
    add_section_heading(doc, 20, "References")
    refs = [
        "1. Akash (grassknoted). (2018). ASL Alphabet Dataset. Kaggle. https://www.kaggle.com/datasets/grassknoted/asl-alphabet",
        "2. Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. International Conference on Learning Representations (ICLR).",
        "3. Deng, J., Dong, W., Socher, R., Li, L. J., Li, K., & Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).",
        "4. Abadi, M., et al. (2016). TensorFlow: A System for Large-Scale Machine Learning. USENIX Symposium on Operating Systems Design and Implementation (OSDI). https://www.tensorflow.org/",
        "5. Chollet, F., et al. (2015). Keras Documentation. https://keras.io/",
        "6. Streamlit Inc. (2024). Streamlit Documentation. https://docs.streamlit.io/",
        "7. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research (JMLR), 12, 2825–2830.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(ref)
        r.font.size = Pt(9.5)

    doc.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_report()
    print(f"Report generated successfully: {out}")

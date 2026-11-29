# BUSI Breast Ultrasound Dataset Exploration & Segmentation Pipeline Prep

Exploratory data analysis (EDA) and preprocessing pipeline for the **Breast Ultrasound Images (BUSI)** dataset, preparing ground-truth lesion masks and class-imbalance metrics for PyTorch deep learning segmentation models.

## Dataset Summary & Key Findings
- **Directory & Annotation Audit:** Parsed `1,578` total files across three diagnostic categories (`benign`, `malignant`, `normal`), separating `780` raw ultrasound scans from `665` ground-truth lesion masks (`454` benign, `211` malignant) and `133` blank reference masks for normal scans (`798` mask files total):
  - **Benign:** `437` ultrasound images / `454` lesion segmentation masks (`891` files total; includes multi-lesion scans with multiple masks per image).
  - **Malignant:** `210` ultrasound images / `211` lesion segmentation masks (`421` files total).
  - **Normal:** `133` ultrasound images / `133` blank reference masks (`266` files total).
- **Class Imbalance Analysis:** Quantified a `3.3:1` benign-to-normal ratio (`437` vs. `133` scans) and `2.1:1` benign-to-malignant ratio (`437` vs. `210` scans) to inform weighted loss functions and stratified splitting in downstream PyTorch training.
- **Visual Verification:** Built side-by-side ultrasound and binary mask visualization utilities to verify lesion boundary alignment and annotation quality across pathological classes.

## Repository Structure
- `busi_dataset_exploration.ipynb`: Exploratory data analysis, multi-mask file separation, class distribution counts, and side-by-side ultrasound/mask visualizations.
- `requirements.txt`: Python dependencies required to run the notebook.

## How to Run
1. Clone the repository and install dependencies:
   ```bash
   git clone [https://github.com/seraanil02-byte/busi-breast-ultrasound-eda](https://github.com/seraanil02-byte/busi-breast-ultrasound-eda)
   cd busi-breast-ultrasound-eda
   pip install -r requirements.txt

# Pneumonia Challenge

RSNA Pneumonia Detection Challenge using patent-free feature extractors.

## Overview

Classifies chest X-rays for pneumonia using handcrafted, patent-free image features (no pretrained deep models) and classical ML models accelerated with RAPIDS `cuml` and XGBoost.

## Repository Structure

```
├── notebooks/          # Experiments and analysis
├── results/tables/     # Evaluation results
├── src/                # Feature extraction, training, evaluation
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```
## Requirements

pip install -r requirements.txt

`cuml` and `cupy` are CUDA-version-specific. If pip fails, install via conda with the RAPIDS channel:

conda install -c rapidsai -c conda-forge -c nvidia cuml cupy cudatoolkit=<your-cuda-version>

## Data Setup

Download the RSNA Pneumonia Detection Challenge dataset from Kaggle and place it in a local `data/` directory (not tracked in the repo).

## Pipeline

1. **Feature extraction** — HOG, LBP, ORB, BRISK, CLAHE, and related descriptors (`src/patentFreeFeatures.py`).
2. **Preprocessing** — normalization, PCA, train/test split.
3. **Training** — `cuml` RandomForest, SVC, SVR, and XGBoost.
4. **Evaluation** — F1, recall, precision, ROC-AUC, average precision, MSE, MAE.

## Usage

Run the training/evaluation scripts in `src/`, or use the notebooks in `notebooks/` for step-by-step runs. Adjust paths to the dataset in the config or script arguments.

## Results

Evaluation tables are in `results/tables/`.

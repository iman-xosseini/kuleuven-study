# Injection-Moulding Supervised ML Experiments

## Overview

This project analyzes the injection-moulding dataset using three modelling approaches for supervised machine learning:

1. **Option 1 — Tabular Supervised ML**: Uses scalar features only, or converts array-like features into scalar summaries.
2. **Option 2 — Raw Sequence Models**: Uses raw array-like process signals as multivariate time-series input with deep learning.
3. **Option 3 — ROCKET / MiniROCKET**: Automatically transforms raw time-series curves into tabular representations.

## Project Structure

```
├── dataset/                      # Contains data files
│   ├── fk2gn-x8e76/
│   └── k0v7s-jf859/
├── notebook/                     # Jupyter notebooks
│   ├── experiment/
│   │   └── 01_05-05-2026_EDA_ML.ipynb      # Main experimental notebook
│   └── test/                     # Additional analysis notebooks
├── utils/                        # Utility modules
├── README.md                     # This file
├── pyproject.toml               # Python project configuration
└── requirements.txt             # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager

### Setup

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

Alternatively, using conda:

```bash
conda create -n injection-ml python=3.10
conda activate injection-ml
pip install -r requirements.txt
```

## Dependencies

The project uses the following key Python packages:

- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib
- **Machine Learning**: scikit-learn
- **Deep Learning**: torch (PyTorch)
- **Gradient Boosting**: lightgbm, xgboost, catboost
- **Time Series**: scikit-time (for ROCKET transformers)
- **Jupyter**: jupyter, ipython

See [requirements.txt](requirements.txt) for the complete list of dependencies.

## Key Features

### Data Handling
- Automatic detection of data source prefixes (DXP, DOS, DRY, CV, LBL, MET, etc.)
- Intelligent separation of scalar, target, and array-like features
- Metadata-aware processing with cycle IDs, timestamps, materials, and experiment numbers

### Model Training
- Support for multiple regression and classification models
- Leakage-aware train/test splitting strategies:
  - Random splitting
  - Chronological splitting (respects temporal order)
  - Group-based splitting
  - Group-chronological splitting
- Automatic task inference (regression vs. classification)

### Target Variables
- **Regression Target**: `CV_Warpage`
- **Classification Target**: `LBL_NOK` (binary)

## Notebooks

### Main Notebook: `01_05-05-2026_EDA_ML.ipynb`
The primary experimental notebook implementing all three modelling options with comprehensive evaluation metrics and comparison.

### Test Notebooks
Located in the `notebook/test/` directory:
- Exploratory data analysis (EDA)
- Hypothesis testing
- XAI (Explainable AI) experiments with VARLiNGAM
- Mini studies and validation runs

## Usage

1. Ensure the dataset is available at `dataset/k0v7s-jf859/dataset_V2.parquet`
2. Open the main notebook in Jupyter:
   ```bash
   jupyter notebook notebook/experiment/01_05-05-2026_EDA_ML.ipynb
   ```
3. Run cells sequentially to execute the analysis

## Notes

- The dataset combines multiple data sources in a single wide dataframe
- Chronological and group-chronological splits are important as samples represent production cycles ordered in time
- Permutation importance can be used to inspect fitted tabular models
- The project supports both scalar and time-series based feature engineering

## Author & Attribution

Collaboration with KU Leuven

## License

See project documentation for licensing details.


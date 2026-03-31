# ECG Arrhythmia Classification with Signal Processing and Machine Learning

## Overview

This project implements a complete machine learning pipeline for **ECG heartbeat classification** using the **MIT-BIH Arrhythmia Database**. The goal is to distinguish between clinically relevant heartbeat categories by combining **signal processing**, **handcrafted feature extraction**, and **supervised machine learning**.

The project was developed as part of a university course in **Statistical Classification of Signals**, with an emphasis on the full workflow: signal analysis, heartbeat segmentation, feature engineering, class mapping, model training, evaluation, and interpretation of results.

## Problem Statement

Electrocardiogram (ECG) signals contain important information about cardiac activity and can be used to detect abnormal heart rhythms. In this project, individual heartbeats are extracted from ECG recordings and classified into three groups:

- **Normal beats**
- **Supraventricular arrhythmia beats**
- **Ventricular arrhythmia beats**

The objective is to build an interpretable and reproducible classification pipeline based on manually extracted features from ECG signals.

## Dataset

The project uses the **MIT-BIH Arrhythmia Database**, a standard benchmark dataset for heartbeat classification research.

### Dataset characteristics
- **Source:** MIT-BIH Arrhythmia Database
- **Sampling frequency:** 360 Hz
- **Signal type:** ECG recordings with beat annotations
- **Task:** Multiclass heartbeat classification

### Class mapping

Annotated beats were grouped into the following classes:

- **Normal:** `N`, `L`, `R`
- **Supraventricular:** `A`, `S`, `J`
- **Ventricular:** `V`, `E`

This mapping allows the problem to be formulated as a **3-class classification task**.

## Methodology

The full pipeline consists of several stages:

### 1. ECG loading and annotation parsing
ECG records and expert annotations are loaded from the MIT-BIH database. Beat labels and R-peak locations are extracted for further segmentation and analysis.

### 2. Heartbeat segmentation
Individual heartbeats are segmented around detected R-peaks using a fixed window:
- **200 ms before the R-peak**
- **400 ms after the R-peak**

Only beats with valid full windows inside the recording are retained.

### 3. Preprocessing
The preprocessing stage includes:
- heartbeat extraction
- label mapping to target classes
- filtering of unsupported labels
- preparation of training-ready samples

### 4. Feature extraction
A diverse set of handcrafted features is extracted from each heartbeat.

#### Time-domain features
Examples include:
- mean
- standard deviation
- minimum / maximum
- RMS
- energy
- skewness
- kurtosis

#### RR-interval features
To improve discrimination between heartbeat types, RR-related features are also included:
- previous RR interval
- next RR interval
- RR ratio

#### Frequency-domain features
Frequency-based descriptors are computed from the ECG beat spectrum, including:
- total spectral energy
- dominant frequency
- spectral centroid
- spectral bandwidth
- band energy features

#### Wavelet-based features
Wavelet analysis is used to capture time-frequency behavior of ECG beats. Wavelet-domain features are extracted from multilevel decompositions and used as part of the final feature set.

### 5. Feature analysis and visualization
To better understand class separability, the project includes visual analysis of the extracted features using:
- **PCA**
- **LDA**
- class-specific signal examples
- ECG visualizations
- confusion matrix analysis

These visualizations help assess how well different heartbeat groups can be separated in feature space.

### 6. Machine learning classification
The extracted features are used to train and evaluate machine learning classifiers for multiclass heartbeat recognition.

The focus of the project is not only on performance, but also on understanding:
- which classes are easier or harder to separate,
- how handcrafted features behave,
- and how well classical ML methods perform on biomedical signals.

## Results

The final pipeline achieved approximately:

- **94% overall classification accuracy**

### Key observations
- The strongest performance was achieved on **ventricular arrhythmia beats**
- The most difficult distinction was between **normal** and **supraventricular** beats
- RR-based and wavelet-based features improved the representation of heartbeat dynamics
- Feature-space visualizations confirmed that ventricular beats were generally more separable than the other two classes

The project also includes visual outputs such as:
- representative ECG heartbeat examples
- PCA/LDA projections
- confusion matrix

## Repository Structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── processed/
├── results/
│   ├── figures/
│   └── metrics/
└── src/
    ├── analysis/
    ├── data/
    ├── features/
    ├── ml/
    ├── pipeline/
    └── preprocessing/
```

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the project

```bash
python main.py
```

## Included Data

This repository includes **preprocessed data** in:

```text
data/processed/
```

The processed files are provided so that the project can be run more easily and reproduced without repeating the entire raw-data preparation pipeline.

## Notes on Raw Data

The original raw MIT-BIH ECG files are **not included** in this repository.

If needed, the raw dataset can be obtained from the official MIT-BIH Arrhythmia Database source, while this repository focuses on the processed pipeline and reproducible classification workflow.

## Main Contributions

This project demonstrates:

- end-to-end ECG heartbeat classification
- segmentation of ECG beats around annotated R-peaks
- handcrafted feature engineering from multiple domains
- use of RR, spectral, and wavelet features for biomedical signal analysis
- multiclass classification of normal and arrhythmic beats
- feature-space interpretation using PCA and LDA
- reproducible organization of a signal-processing + machine-learning pipeline

## Future Work

Possible future extensions include:

- deep learning approaches for heartbeat classification
- improved treatment of class imbalance
- comparison of multiple classifiers under the same evaluation setup
- additional feature selection and ablation analysis
- comparison with published literature baselines

## Author

**Savo Stanojević**  
Master’s Student in Electrical Engineering – Signals and Systems  
University of Belgrade – School of Electrical Engineering

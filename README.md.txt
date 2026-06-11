# Diabetic Retinopathy Detection System

A Flask web application for screening diabetic retinopathy using deep learning (EfficientNetB3).

## Features
- Patient registration and management
- Retinal image upload and classification (5 DR grades)
- Grad-CAM heatmap visualization
- SQLite patient database

## Setup

1. Create and activate conda environment:

conda create -n fyp_dr python=3.10
conda activate fyp_dr
pip install -r requirements.txt

2. Place your trained weights file `phase1_best_weights.h5` in the project root.

3. Run the app:

python app.py

## Notes
- Model weights are not included in this repository (too large).
- Patient data and uploaded images are excluded for privacy.
# Deep-Style Intelligent Advertisement System

**An end-to-end AI pipeline that generates, scores, and ranks personalised product advertisements by combining Generative Adversarial Networks, Computer Vision quality scoring, Natural Language Processing, and Reinforcement Learning.**

Built as a Semester 6 Project-Based Learning (PBL-2) deliverable at Symbiosis Institute of Technology, Pune. This repository contains my individual contribution: the unified Streamlit application, the RL bandit module, and the end-to-end pipeline integration.

Complete Demonstration: https://www.youtube.com/watch?v=W710OEIbf4g

---

## Overview

Deep-Style is a Streamlit web application that produces advertisement variants for e-commerce products, ranks them against a learnable click-through-rate proxy reward, and lets a Reinforcement Learning bandit adapt to user feedback in real time. The system integrates four distinct AI capabilities:

- GAN: StyleGAN2-ADA generates diverse background scenes for product photography.
- Computer Vision: A NIMA (Neural Image Assessment) model scores each generated ad on aesthetic quality, sharpness, and exposure.
- NLP: Sentence-BERT ranks candidate ad copy against a target user profile (minimal, luxury, vibrant).
- Reinforcement Learning: A contextual multi-armed bandit (epsilon-greedy or UCB) selects which style-theme-position action to try, and updates its policy based on user selections.

The application takes a single product image and returns 1 to 8 ranked ad variants, each with its own scored image, generated ad copy, and full breakdown of the reward calculation.

---

## Key Features

- Multi-modal AI pipeline integrating GAN, CV, NLP, and RL in a single production-style application
- Streamlit web interface with three product-selection modes: random from catalogue, filtered dropdown, or user upload
- Three user profiles (minimal / luxury / vibrant) that influence both ad style selection and copy ranking
- Live-learning bandit that updates its action-value estimates from thumbs-up feedback within the session
- Full scoring breakdown displayed for the top-ranked ad, including CV subscores (aesthetic, blur, exposure), NLP subscores (relevance, profile match), and the final fused reward


---

## Technology Stack

| Layer | Technologies |
|-------|--------------|
| Web Framework | Streamlit |
| Deep Learning | PyTorch, torchvision |
| Generative Modelling | StyleGAN2-ADA (NVIDIA) |
| CV Scoring | NIMA (Neural Image Assessment) |
| NLP | sentence-transformers, transformers |
| Background Removal | rembg |
| Image Processing | Pillow, OpenCV, scikit-image |
| Reinforcement Learning | epsilon-greedy and UCB bandit |
| Data | pandas, numpy |

---

## Installation

1. Clone the repository and enter it.
2. Create a virtual environment (Python 3.10+) and activate it.
3. Install dependencies: pip install -r requirements.txt
4. Download heavy assets from the Google Drive link below and place them at the paths in core/config.py
5. Clone StyleGAN2-ADA: git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git

---

## Usage

Launch the app from the project root: streamlit run app.py

The app opens at http://localhost:8501. From the sidebar: choose a user profile, set number of variants (1-8), pick a bandit algorithm, select a product, and click Generate Ad Variants. The best variant is shown with a full score breakdown. Clicking Select records feedback that updates the bandit.

---

## Notebook Guide

The notebooks/ folder contains the development notebooks for each component: 01_data_setup (dataset cleaning), 02_stylegan_backgrounds (GAN background generation), 03_compositor (background removal + compositing), 04_cv_scoring (NIMA quality scoring), 05_nlp_module (SBERT copy ranking), 06_rl_bandit (epsilon-greedy vs UCB), 07_full_pipeline (end-to-end integration), 07A_interactive_compositor, 07B_revised, 08_ad_template_engine, and PBL2_PureGAN_AdGenerator (GAN-only baseline).

---

## Heavy Assets (Google Drive)

Trained checkpoints, background caches, product dataset, and sample outputs are hosted on Google Drive: https://drive.google.com/drive/folders/1D_yK0MPkrQlFyl_lvqpDMzr_rXWpVuux 

---

## Team and Contributions

Developed as PBL-2 Group 17 under the guidance of Dr. Hema Karande and Dr. Priyanka Deshmukh at Symbiosis Institute of Technology, Pune.

- Miraat Gupta (this repository): end-to-end pipeline architecture and integration, Streamlit application, RL bandit module, CV scoring integration, data setup, compositor, StyleGAN2-ADA backgrounds, and the unified frontend. Authored notebooks 01, 02, 03, 04, 06, 07, 07A, 07B, and 08.
- Shreyansh Pandey and Aryan Waingankar: contributed a Stable Diffusion LoRA fine-tuning experiment (maintained separately, not in this repository).

This repository contains only the code authored by Miraat Gupta.

---

## Author

Miraat Gupta
B.Tech AIML, Semester 6, PRN 23070126073, Division A3
Symbiosis Institute of Technology, Pune
GitHub: https://github.com/gmiraat-lgtm

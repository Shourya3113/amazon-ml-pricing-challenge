# Amazon ML Challenge 2025 - Smart Product Pricing 🏷️📊

My machine learning solution built for the **Amazon ML Challenge 2025** (Smart Product Pricing Challenge). The goal of this challenge is to build a robust regressor that analyzes catalog content (titles, product descriptions, pack quantities) and product images to predict the optimal price.

## 📈 Challenge Overview
- **Dataset:** 75K training products (with prices) and 75K test products.
- **Target Metric:** Symmetric Mean Absolute Percentage Error (SMAPE).
- **Constraints:** Final models must be open-source (MIT/Apache 2.0) and under 8 Billion parameters.
- **Strict Rules:** No external price lookups or web scraping allowed.

## ⚙️ Methodology & Architecture
- **Text Analysis:** Pre-processes catalog content using TF-IDF vectorization and embeddings, feeding into LightGBM and BERT-based regressor baselines.
- **Image Features:** Integrates image embeddings from product links for multimodal learning.
- **Ensemble Modeling:** Combines text and image signals to produce final pricing predictions.

## 📁 Repository Structure
- `baseline/`: Baseline prediction implementations (median, TF-IDF + LightGBM, BERT).
- `notebooks/`: Exploratory Data Analysis (EDA) and model prototyping.
- `src/`: Core utility scripts for image downloading and evaluation.
- `requirements.txt`: Python package dependencies.

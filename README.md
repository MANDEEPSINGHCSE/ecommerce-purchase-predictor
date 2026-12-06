# E-Commerce Purchase Prediction — Streamlit Deployment

This folder contains everything needed to run locally or deploy your trained E-Commerce Purchase Prediction model for free on **Streamlit Community Cloud**.

## Files Included
- `app.py` — Interactive Streamlit web app (Single Session Predictor, Batch CSV Predictor, Model Comparison tab).
- `train_model.py` — Reproducible training script that cleans the data, compares 4 models, and saves `ecommerce_model.joblib`.
- `ecommerce_model.joblib` — Pre-trained Gradient Boosting pipeline (ROC-AUC: 0.9369, Accuracy: 90.25%).
- `model_metrics.json` — Evaluation metrics for Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.
- `online_shoppers_intention.csv` — Cleaned dataset (12,205 sessions, 18 columns) used as a fallback if scikit-learn versions differ in the cloud.
- `requirements.txt` — Python dependencies for Streamlit Community Cloud.

---

## Option A: Deploy Free on Streamlit Community Cloud (Recommended)
1. Create a new public repository on **GitHub** (e.g., `ecommerce-purchase-predictor`).
2. Upload **all 6 files** from this folder into the root of that GitHub repository.
3. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
4. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
5. Click **Deploy!** — in 1–2 minutes you will have a live public URL to share for your project presentation.

---

## Option B: Run Locally on Your Laptop
```bash
pip install -r requirements.txt
streamlit run app.py
```

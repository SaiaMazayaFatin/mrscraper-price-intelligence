# MrScraper Price Intelligence: Outage Price Reconstruction

## 📌 Project Overview

At MrScraper, e-commerce platforms can sometimes become temporarily inaccessible due to anti-scraping countermeasures or network downtime. When this happens, real-time pricing visibility is lost.

This project aims to build a robust price prediction pipeline that reconstructs the prices of thousands of products on the day of an outage. The solution leverages a historical training dataset of 306,226 rows and calibrates predictions using a manually collected "anchor set" of 100 product prices on the prediction day.

## 📂 Repository Structure

```text
├── data/
│   ├── raw/                 # Raw datasets (train.csv, test.csv)
│   └── processed/           # Final submission files and intermediate data
├── models_saved/            # Pickled models and preprocessor objects
├── src/                     # Core pipeline modules
│   ├── config.py            # Global paths, features, and hyperparameters
│   ├── data/                # Data loading and time-based sorting
│   ├── features/            # Feature engineering and preprocessing
│   ├── models/              # Tier 1, Tier 2, and Anchor Calibration logic
│   └── evaluation/          # Calculation of MAE, RMSE, MAPE
├── notebooks/               # Jupyter notebooks for EDA and initial experiments
├── main.py                  # Main execution script
├── requirements.txt         # Environment dependencies
└── README.md                # Project documentation

```

## 🚀 How to Run the Pipeline

The entire end-to-end pipeline (Data Loading -> Feature Engineering -> Training -> Calibration -> Submission Generation) is fully automated.

1. **Clone the repository and navigate to the root directory:**
```bash
git clone https://github.com/SaiaMazayaFatin/mrscraper-price-intelligence
cd mrscraper-price-intelligence
```

2. **Create a virtual environment and install dependencies:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. **Place the raw data:**
Ensure `train.csv` and `test.csv` (the full test file containing the anchor set) are placed inside the `data/raw/` 
folder.

4. **Execute the pipeline:**
```bash
python main.py
```

The final reconstructed prices will be saved in `data/processed/submission_tier1_global.csv`.

## 🧠 Methodology & Modelling Approaches

As required, this project explores and compares two modelling approaches:

### Approach 1: Global Marketplace Model (Tier 1)

A single Random Forest Regression model trained on all historical data, acting as a marketplace-wide price predictor.

* **Why Random Forest?** It provides robustness against outliers and handles the non-linear relationships of categorical IDs (shop, item, model) efficiently without extensive hyperparameter tuning.

* **Anchor Set Utilisation:** The 100 anchor samples are treated as a critical signal to detect systematic day-level price shifts. We implemented a **Global Bias Correction**. The model makes an uncalibrated prediction on the 100 anchors, calculates the mean difference (bias) against the actual anchor prices, and applies this correction to the rest of the target predictions.

### Approach 2: Shop / Product Level Model (Tier 2)

This approach trains models conditioned on `shopId` to capture entity-specific pricing patterns. We implemented a **Hybrid Architecture**:

* **Local Models:** For shops with a minimum of 100 historical observations, a dedicated LightGBM model is trained.
* **Global Fallback:** For shops with sparse history (Cold Start), the system automatically falls back to the Global Tier 1 model's predictions.

### Feature Engineering

* **Target Variable Transformation:** E-commerce prices are heavily right-skewed with extreme outliers. To handle this, the target variable `price` was transformed using `np.log1p()` before training, and predictions were reverted using `np.expm1()`.
* **Temporal Signals:** Extracted `hour`, `day_of_week`, and an `is_weekend` flag from the `capturedAt` timestamp. The original timestamp is then dropped to prevent data leakage.
* **Derived Metrics:** Created a `discount_depth` feature by calculating the ratio between `priceBeforeDiscount` and `item_price_min` to capture promotional intensity.
* **Smart Imputation:** * Numerical missing values were imputed using the `median` to ensure robustness against extreme price/follower outliers.
  * Categorical missing values (e.g., `brand`) were imputed with a constant `"Unknown"` rather than the most frequent value, preventing data pollution (e.g., incorrectly assigning a generic no-brand item as "Apple").
* **Feature Pruning:** Removed redundant features and zero-variance columns (e.g., `is_preferred_plus_seller`, `stock`, `normal_stock`) to reduce dimensionality and memory usage.
* **Encoding & Scaling:** `shopId`, `itemId`, and other categorical identifiers were processed using Ordinal Encoding to be compatible with tree-based algorithms. Numerical features were standardized using `StandardScaler`.

## 📊 Analysis & Findings

### Validation Strategy

To simulate the outage scenario, we utilized a Time-Based Split (`shuffle=False`), ensuring the model evaluates on future data based purely on past patterns, preventing temporal leakage.

### Performance Comparison

We evaluated both approaches using appropriate regression metrics:

* **Tier 1 (Global Model):** MAE ~Rp 1,443,577
* **Tier 2 (Hybrid Entity Model):** MAE ~Rp 2,643,485

### Key Insights

1. **Global vs Local Dominance:** While the Shop-Level model (Tier 2) conceptually captures personalized pricing logic, our validation showed that **Approach 1 (Global Model) significantly outperformed Approach 2**.

2. **The "Cross-Learning" Advantage:** The Global model thrives on cross-learning. It can accurately predict the price of a specific item in a small shop because it has seen the pricing patterns of similar items across the broader marketplace.

3. **Data Sparsity Limit:** Even with a threshold of 100 samples, local LightGBM models suffered from data sparsity, struggling to capture complex temporal trends compared to the global model viewing 300,000+ rows.

4. **Anchor Calibration Impact:** On the validation day, the 100 anchor samples revealed a global bias of approximately -Rp 195,000. Applying this calibration significantly improved predictions, proving that the anchor set effectively captures unobserved daily market shifts (e.g., platform-wide promotions).

**Production Recommendation:** For a real-world production outage scenario, the **Tier 1 Global Model with Global Bias Calibration** is the recommended deployment strategy. It is computationally more efficient, vastly more accurate in handling cold-start entities, and highly resilient.


### Trade-offs & Honest Limitations

While the Global Model with Bias Calibration performs well, it is important to acknowledge the trade-offs and limitations of this approach in a real-world setting:

1. **The Uniform Bias Assumption:** Our anchor calibration applies a *Global Bias Correction* (e.g., shifting all predictions by -Rp 195,000). The limitation here is the assumption that price drops/increases are uniform across the entire platform. In reality, a promotional event might heavily discount Electronics but leave Clothing untouched. A future improvement would be implementing a *Category-Level Bias Correction* if the anchor set size permits.
2. **Cold Start for Entirely New Products:** The model relies heavily on `shopId` and `itemId` historical patterns. If a completely new shop or item appears precisely on the outage day, the Ordinal Encoder will treat it as an unseen category (`-1`), reducing the model's accuracy for that specific item.
3. **Interpretability vs. Performance Trade-off:** We chose Random Forest for its robustness and minimal need for hyperparameter tuning compared to deep learning. However, it remains an ensemble "black box". Due to time constraints, feature importance (e.g., SHAP values) was not fully integrated into the automated pipeline, which limits business explainability.
4. **Local Model Data Sparsity:** We attempted Approach 2 (Entity-Level LightGBM) to capture personalized pricing logic. The trade-off was that setting `MIN_SAMPLES = 100` still resulted in data sparsity issues for the local models, causing them to underperform the global model's cross-learning capabilities.
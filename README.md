# Ames Housing Price Prediction

This project implements an advanced machine learning pipeline to predict housing prices in Ames, Iowa. It utilizes a robust data preprocessing strategy, extensive feature engineering, and an ensemble of state-of-the-art regression models to achieve high prediction accuracy.

## Project Overview

The goal is to predict the final sale price of homes based on 79 explanatory variables describing (almost) every aspect of residential homes in Ames, Iowa.

### Key Features

* **Advanced Data Imputation**: Uses `IterativeImputer` to intelligently fill missing values based on correlations with other features (e.g., `Lot Frontage` is imputed using neighborhood and area).
* **Feature Engineering**:
  * Creation of domain-specific features such as `TotalSF` (Total Square Footage), `HouseAge`, `RemodAge`, and `TotalBath`.
  * Transformation of skewed target variable (`SalePrice`) using `log1p`.
  * Encoding of ordinal quality variables (e.g., `ExterQual`, `KitchenQual`) into numerical scales.
* **Outlier Removal**: systematically identifies and removes outliers (e.g., properties with extreme `GrLivArea` > 4000 sqft) to improve model stability.
* **Ensemble Modeling**: Combines predictions from multiple models using a weighted blending strategy to minimize variance and overfitting.

## Project Structure

```text
Ames_Housing_Dataset_analysis/
├── data/
│   ├── AmesHousing.csv          # Raw dataset
│   └── AmesHousing_Preprocessed.csv # Generated processed data
├── notebooks/
│   └── exploratory_analysis.ipynb # EDA (Missing values, Correlations, Distributions)
├── src/
│   ├── preprocessing_pipeline.py # Data cleaning, imputation, and feature engineering
│   └── modeling.py               # Model training, evaluation, and ensembling
└── README.md
```

## Modeling Approach

The solution employs a set of diverse regression models:

1. **Linear Models**: LassoCV and RidgeCV (to capture linear relationships and handle multicollinearity).
2. **Gradient Boosting**: GradientBoostingRegressor, XGBRegressor, and LightGBM (to capture complex non-linear patterns).

### Ensemble Strategy

The final prediction is a weighted average of the top-performing models, designed to balance bias and variance:

* **50%** Gradient Boosting Regressor (Best single model)
* **20%** LightGBM
* **15%** XGBoost
* **15%** Ridge Regression

This blend was chosen because GBR showed the strongest individual performance (breaking the 0.12 RMSE barrier), while LightGBM and Ridge provide diversity to regularize the predictions.

## Performance

* **Evaluation Metric**: Root Mean Squared Error (RMSE) on the Log-transformed SalePrice.
* **Target Performance**: The ensemble model achieves an RMSE of approximately **0.11 - 0.12** on the test set.

## Installation & Usage

### Prerequisites

Ensure you have the following Python packages installed:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn
```

### Running the Pipeline

To run the complete pipeline (preprocessing + model training + evaluation):

```bash
python src/modeling.py
```

This script will:

1. Execute the `run_pipeline()` from `preprocessing_pipeline.py` to clean and prepare the data.
2. Train all defined models.
3. Calculate the weighted ensemble prediction.
4. Output the final RMSE score and a comparison of potential vs. actual prices.

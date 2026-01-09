import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split 
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
import lightgbm as lgb

from preprocessing_pipeline import main as run_pipeline


class AmesHousingCostPredictor:
    def __init__(self, df):
        self.df = df
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.results = {}
    
    def prepare_data(self, target_col='saleprice', test_size=0.2):

        print('Splitting Data')

        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]

        # Split Data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
            )
        
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)

        print(f'X_train shape: {self.X_train.shape}')
        print(f'X_test shape: {self.X_test.shape}')
        print(f'y_train shape: {self.y_train.shape}')
        print(f'y_test shape: {self.y_test.shape}')

        return self.X_train, self.y_train, self.X_test, self.y_test
    
    def train_models(self):
        print('Training Models')
        
        models = {
            'lasso': LassoCV(cv=5, random_state=42, max_iter=10000),
            'ridge': RidgeCV(cv=5, alphas=[0.05, 0.1, 0.3, 1, 3, 5, 10, 15, 30, 50, 75]),
            'gbr': GradientBoostingRegressor(n_estimators=3000,
                                            learning_rate=0.05,
                                            max_depth=4,
                                            max_features='sqrt',
                                            min_samples_leaf=15,
                                            min_samples_split=10,
                                            loss='huber',
                                            random_state=42),
            'xgb': XGBRegressor(n_estimators=3000,
                                learning_rate=0.05,
                                max_depth=4,
                                min_child_weight=1,
                                gamma=0.1,
                                subsample=0.7,
                                colsample_bytree=0.7,
                                reg_alpha=0.5,
                                reg_lambda=0.5,
                                random_state=42,
                                n_jobs=-1),
            'lgbm': lgb.LGBMRegressor(objective='regression',
                                    num_leaves=31,
                                    learning_rate=0.05,
                                    n_estimators=3000,
                                    max_depth=-1,
                                    bagging_fraction=0.8,
                                    feature_fraction=0.8,
                                    bagging_freq=5,
                                    random_state=42,
                                    n_jobs=-1)
        }

        results = {}
        for name, model in models.items():
            print(f'Fitting {name} model')
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            results[name] = {'preds': y_pred, 'rmse': rmse}
            print(f'{name} RMSE on log scale: {rmse:.5f}')
        
        self.models = models
        self.results = results
        return results
    
    def blend_results(self):
        pred_ridge = self.results['ridge']['preds']
        pred_gbr = self.results['gbr']['preds']
        pred_xgb = self.results['xgb']['preds']
        pred_lgbm = self.results['lgbm']['preds']

        # We give 50% weight to GBR because it broke the 0.12 barrier
        # We give 20% to LightGBM to add non-linear diversity
        # We give 30% combined to Linear models to prevent overfitting

        final_blend = (0.50 * pred_gbr) + \
            (0.20 * pred_lgbm) + \
            (0.15 * pred_xgb) + \
            (0.15 * pred_ridge)

        rmse_blend = np.sqrt(mean_squared_error(self.y_test, final_blend))
        
        return rmse_blend, final_blend 

    def compare_predictions(self, actual, predicted):
        y_pred_dollar = np.expm1(predicted)
        y_test_dollar = np.expm1(actual)

        mean_dollar_error = np.mean(np.abs(y_test_dollar - y_pred_dollar))
        print(f'Average Dollar Error: ${mean_dollar_error:.2f}')

        comparison = pd.DataFrame({
            'Actual': y_test_dollar,
            'Predicted': y_pred_dollar,
            'Difference': np.abs(y_test_dollar - y_pred_dollar)
        })

        print(comparison.head(10))

    def plot_feature_importance(self, model_name, model_type='tree', top_n=20):
        """
        Visualizes feature importance for both Tree models (GBR/XGB) and Linear models (Lasso/Ridge).
        """
        plt.figure(figsize=(12, 8))

        X = self.df.drop(columns=['saleprice'])
        feature_names = X.columns

        if model_type == 'tree':
            # Tree models use .feature_importances_
            importances = self.models[model_name].feature_importances_
            title = f"Top {top_n} Features ({model_name} Importance)"
            x_label = "Relative Importance Score"
        
            # Create DataFrame
            df_imp = pd.DataFrame({'Feature': feature_names, 'Value': importances})
            
            # Sort by magnitude
            df_imp = df_imp.sort_values(by='Value', ascending=False).head(top_n)
            
            # Plot (Single color for magnitude)
            sns.barplot(x='Value', y='Feature', data=df_imp, palette='viridis')
    
        elif model_type == 'linear':
            # Linear models use .coef_
            importances = self.models[model_name].coef_
            title = f"Top {top_n} Features ({model_name} Coefficients - Directional)"
            x_label = "Coefficient Impact (Standardized)"
            
            # Create DataFrame
            df_imp = pd.DataFrame({'Feature': feature_names, 'Value': importances})
            
            # Create a column for color (Positive vs Negative impact)
            df_imp['Color'] = df_imp['Value'].apply(lambda x: 'Positive' if x > 0 else 'Negative')
            
            # Sort by ABSOLUTE magnitude to find the most impactful features, regardless of direction
            df_imp['AbsValue'] = df_imp['Value'].abs()
            df_imp = df_imp.sort_values(by='AbsValue', ascending=False).head(top_n)
            
            # Plot (Red for negative, Green for positive)
            sns.barplot(x='Value', y='Feature', data=df_imp, hue='Color', dodge=False, palette={'Positive': 'green', 'Negative': 'red'})

        # 2. Aesthetics
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel("Feature", fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    
    df_clean = run_pipeline()

    predictor = AmesHousingCostPredictor(df_clean)
    
    predictor.prepare_data()

    predictor.train_models()

    rmse_blend, y_pred = predictor.blend_results()

    # predictor.plot_feature_importance('gbr', model_type='tree')
    # predictor.plot_feature_importance('ridge', model_type='linear')

    print(f'Final RMSE: {rmse_blend:.5f}')

    predictor.compare_predictions(predictor.y_test, y_pred)
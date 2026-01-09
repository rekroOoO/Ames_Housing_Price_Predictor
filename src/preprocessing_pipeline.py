import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data')
FILE_NAME = 'AmesHousing.csv'

def load_and_clean_data(path, filename):

    # data = pd.read_csv(os.path.join(DATA_PATH, FILE_NAME))
    data = pd.read_csv(f"{path}//{filename}", low_memory=False)
    
    data.columns = data.columns.str.strip().str.replace(' ', '_').str.lower()
    
    data['has_pool'] = data['pool_area'].apply(lambda x: 1 if x > 0 else 0) 
    data = data.drop(columns=['pool_area', 'pool_qc', 'fence', 'alley', 'misc_feature', 'order'])
    
    return data

def impute_missing(df):

    df = df.copy()
    
    cat_cols_missing = ['mas_vnr_type', 'garage_cond', 'garage_finish', 'garage_qual', 'garage_type', 'fireplace_qu',
               'bsmt_exposure', 'bsmtfin_type_2', 'bsmtfin_type_1', 'bsmt_qual', 'bsmt_cond']
    num_cols_missing = ['mas_vnr_area', 'garage_yr_blt', 'bsmt_full_bath', 'bsmt_half_bath', 'garage_cars',
               'bsmt_unf_sf', 'bsmtfin_sf_1', 'bsmtfin_sf_2', 'total_bsmt_sf', 'garage_area']
    
    cat_cols = df.select_dtypes(include=['object']).columns
    num_cols = df.select_dtypes(include=np.number).columns

    df[cat_cols_missing] = df[cat_cols_missing].fillna('None')
    df[num_cols_missing] = df[num_cols_missing].fillna(0.0)
    df['electrical'] = df['electrical'].fillna(df['electrical'].mode()[0])

    lot_front_corr = df[num_cols].corr()['lot_frontage'].drop('saleprice').sort_values(ascending=False)[:21].index
    lot_front_miss_idx = df[df['lot_frontage'].isnull()].index

    imputer = IterativeImputer(random_state=42, max_iter=10)

    df[lot_front_corr] = imputer.fit_transform(df[lot_front_corr])

    return df

def encode_features(df):

    df = df.copy()
    cat_cols = df.select_dtypes(include=['object']).columns
    num_cols = df.select_dtypes(include=np.number).columns


    # 1. Define the mapping for ordinal features
    qual_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}

    # 2. List of features to map
    ordinal_cols = ['exter_qual',
                    'exter_cond',
                    'bsmt_qual',
                    'bsmt_cond',
                    'heating_qc',
                    'kitchen_qual',
                    'fireplace_qu',
                    'garage_qual',
                    'garage_cond']

    # 3. Apply the mapping (only to columns that exist in the dataset)
    # We check if 'if cols in df.columns' to avoid errors if some columns are dropped in previous steps
    for col in ordinal_cols:
        if col in df.columns:
            df[col] = df[col].map(qual_map)
    
    # 4. Drop columns with high cardinality
    vars_to_drop = []

    for col in cat_cols:
        top_pct = df[col].value_counts(normalize=True).iloc[0] * 100
        n_unique = df[col].nunique()

        if top_pct > 90:
            vars_to_drop.append(col)
    
    # 5. OneHotEncode remaining categorical features
    df_enc = df.drop(columns=vars_to_drop)
    
    df_cat = df_enc.copy()
    cat_cols = df_enc.select_dtypes(include=['object']).columns
    df_cat = df_cat[cat_cols]
    df_cat = pd.get_dummies(df_cat)

    df_enc = df_enc.drop(columns=cat_cols).join(df_cat)
    
    return df_enc

def engineer_features(df):
    
    df = df.copy()

    df['total_sf'] = df['1st_flr_sf'] + df['2nd_flr_sf'] + df['total_bsmt_sf']
    df['house_age'] = df['yr_sold'] - df['year_built']
    df['remod_age'] = df['yr_sold'] - df['year_remod/add']
    
    df['remod_age'] = df['remod_age'].apply(lambda x: 0 if x < 0 else x)
    df['house_age'] = df['house_age'].apply(lambda x: 0 if x < 0 else x)

    df['total_bath'] = (df['full_bath'] +
                        (0.5 * df['half_bath']) +
                        df['bsmt_full_bath'] +
                        (0.5 * df['bsmt_half_bath']))

    df['living_area_ratio'] = df['gr_liv_area'] / (df['lot_area'] + 1e-5)
    df['room_density'] = df['totrms_abvgrd'] / (df['gr_liv_area'] + 1e-5)

    df['overall_score'] = df['overall_qual'] * df['overall_cond']
    df['exterior_score'] = df['exter_qual'] + df['exter_cond']
    df['has_fireplace'] = (df['fireplaces'] > 0).astype(int)
    df['total_porch_sf'] = df['open_porch_sf'] + df['screen_porch'] + df['wood_deck_sf']
    df['popular_neighborhood'] = (df['neighborhood_NridgHt'] + df['neighborhood_StoneBr'] + df['neighborhood_NoRidge']).astype(int)

    df = df.drop(columns=['year_built', 'year_remod/add', 'yr_sold', 'overall_cond',
                            'full_bath', 'half_bath', 'bsmt_full_bath', 'bsmt_half_bath',
                            'lot_area', 'totrms_abvgrd', 'exter_qual', 'exter_cond',
                            'open_porch_sf', 'screen_porch', 'wood_deck_sf',
                            '1st_flr_sf', '2nd_flr_sf', 'total_bsmt_sf'])
    
    df['saleprice'] = np.log1p(df['saleprice'])

    return df

def remove_outliers(df):

    df = df.copy()

    df = df.drop(df[df['gr_liv_area'] > 4000].index)
    df = df.drop(df[df['total_sf'] > 6000].index)
    df = df.drop(df[df['mas_vnr_area'] > 800].index)
    df = df.drop(df[df['garage_area'] > 1100].index)
    df = df.drop(df[df['total_porch_sf'] > 800].index)

    return df

def main():
    # 1. Load and clean data
    data = load_and_clean_data(DATA_PATH, FILE_NAME)

    # 2. Impute missing values
    data = impute_missing(data)

    # 3. Encode features
    data = encode_features(data)

    # 4. Engineer features
    data = engineer_features(data)

    # 5. Remove outliers
    data = remove_outliers(data)

    print(f'Preprocessing Pipeline completed. Final dataset shape: {data.shape}')
    print(f'Missing Values remaining: {data.isnull().sum().sum()}')

    data.to_csv(os.path.join(DATA_PATH, 'AmesHousing_Preprocessed.csv'), index=False)

    return data

if __name__ == '__main__':
    data_final = main()
    print(data_final.head())


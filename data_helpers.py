import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split, TimeSeriesSplit


RANK_CUTOFFS = pd.Series({
        'conqueror': 1400, 
        'diamond': 1200, 
        'platinum': 1000, 
        'gold': 700, 
        'silver': 500, 
        'bronze': 100,
        'unranked': 0
    })

def get_rank_tier(rank):
    return RANK_CUTOFFS.index[(RANK_CUTOFFS <= rank).argmax()]

def preprocess_data(df, duration_filter=180, rating_filter=0):
    
    df = df.dropna().copy()
    df['rating_diff_player_1'] = (
        (df['rating_player_1'] - df['rating_player_2']) 
    )
    df['rating_diff_player_2'] = -df['rating_diff_player_1']

    df['rank_player_1'] = df['rating_player_1'].apply(get_rank_tier)
    df['rank_player_2'] = df['rating_player_2'].apply(get_rank_tier)

    df['patch'] = df['patch'].astype(str)

    rename_mapper = {
        col: col[:-1] + ('1' if col[-1] == '2' else '2')
        for col in df.columns 
        if '_player_' in col
    }

    df2 = df.rename(columns=rename_mapper)

    df_combined = pd.concat([df, df2], axis=0, ignore_index=True)
    df_combined.head()

    df_combined['player_1_wins'] = (df_combined['result_player_1'] == 'win').astype(int)

    df_combined = df_combined.sort_values('updated_at')

    df_rank_filtered = (
        df_combined.query(
            (
                f'(rating_player_1 > {rating_filter} and rating_player_2 > {rating_filter})'
                f' and (duration >= {duration_filter})'
            )
        ).copy().reset_index(drop=True)
    )
    
    return df_rank_filtered 

def concat(values, sep='_x_'):
    return sep.join(values)
    
def combine_categorical_features(df, features, degree=2):
    from itertools import combinations
    feature_groups = {}
    for feat_grp in combinations(features, degree):
        new_col_name = concat(feat_grp)
        feature_groups[new_col_name] = df[list(feat_grp)].apply(concat, axis=1)
    
    return pd.DataFrame(feature_groups)

class FeatureTransform:
    def __init__(self, 
                 max_categorical_degree=2, 
                 scale_numeric_columns=True, 
                 scaler=StandardScaler,
                 min_nonzero_count=1,
                 combine_categorical_and_numeric=False):
        self.max_categorical_degree = max_categorical_degree
        self.scale_numeric_columns = scale_numeric_columns
        self.combine_categorical_and_numeric = combine_categorical_and_numeric
        self.min_nonzero_count = min_nonzero_count
        self.scaler = scaler
    
    def __construct_categorical_dfs(self, df, categorical_features):
        degree_dfs = [df[categorical_features]] + [
            combine_categorical_features(df, categorical_features, degree=i)
            for i in range(2, self.max_categorical_degree)
        ]
        
        return pd.concat(degree_dfs, axis=1)
    
    def fit(self, df: pd.DataFrame, categorical_features: list, numeric_features: list):
        ## Construct Categorical DFs
        categorical_df = self.__construct_categorical_dfs(df, categorical_features)
        
        numerical_df = df[numeric_features]
        
        if self.scale_numeric_columns:
            self.scaler_ = self.scaler().fit(numerical_df)
            scaled = self.scaler_.transform(numerical_df)
            numerical_df = pd.DataFrame(scaled, columns=numerical_df.columns)
            
        combined_df = pd.concat([categorical_df, numerical_df], axis=1)
        
        rows = [row for _, row in combined_df.iterrows()]
        self.dict_vectorizer_ = DictVectorizer().fit(rows)
        
        if self.min_nonzero_count > 1:
            X = self.dict_vectorizer_.transform(rows)
            self.sel_nnz_ = (np.abs(X).sum(axis=0) >= self.min_nonzero_count).A.flatten()
            
        self.categorical_features_ = categorical_features
        self.numeric_features_ = numeric_features
        return self
    
    def transform(self, df: pd.DataFrame):
        categorical_df = self.__construct_categorical_dfs(df, self.categorical_features_)
        numerical_df = df[self.numeric_features_]
        
        if self.scale_numeric_columns:
            scaled = self.scaler_.transform(numerical_df)
            numerical_df = pd.DataFrame(scaled, columns=numerical_df.columns)
        
        combined_df = pd.concat([categorical_df, numerical_df], axis=1)
        
        X = self.dict_vectorizer_.transform([row for _, row in combined_df.iterrows()])
        
        if self.min_nonzero_count > 1:
            X = X[:, self.sel_nnz_]
            fnames = np.array(self.dict_vectorizer_.feature_names_)[self.sel_nnz_]
        else:
            fnames = np.array(self.dict_vectorizer_.feature_names_)
        
        if self.combine_categorical_and_numeric:
            from scipy.sparse import hstack
            numeric_sel = np.array([
                c in self.numeric_features_ 
                for c in fnames
            ])
            
            Xnum = X[:, numeric_sel].A
            Xcat = X[:, ~numeric_sel]
            
            cat_cross_numeric = [X] + [Xcat.T.multiply(nx).T for nx in Xnum.T]
            
            X = hstack(cat_cross_numeric).tocsr()
            
        return X
    
    def fit_transform(self, df: pd.DataFrame, categorical_features: list, numeric_features: list):
        self.fit(df, categorical_features, numeric_features)
        
        return self.transform(df)
    
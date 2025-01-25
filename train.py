import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split, TimeSeriesSplit

from data_helpers import preprocess_data, FeatureTransform

from pickle import dump
from global_params import *


def run_cv_loop(X, y, model, n_folds=10, seed=1234):
    results = {'train_acc': [], 'train_auc': [], 'cv_acc': [], 'cv_auc': []}
    
    tss = TimeSeriesSplit(n_splits=10)
    for train, cv in tss.split(X):
        X_train, y_train = X[train], y[train]
        X_cv, y_cv = X[cv], y[cv]
        model.fit(X_train, y_train)
        
        pred_train = model.predict(X_train)
        pred_cv = model.predict(X_cv)
        
        results['train_acc'].append(accuracy_score(y_train, pred_train > 0.5))
        results['train_auc'].append(roc_auc_score(y_train, pred_train))
        results['cv_acc'].append(accuracy_score(y_cv, pred_cv > 0.5))
        results['cv_auc'].append(roc_auc_score(y_cv, pred_cv))
        
    result_df = pd.DataFrame(results)
    result_df.index.name = 'fold'
    
    return result_df


if __name__ == '__main__':
    print('Loading Data')
    df = pd.read_csv(DATA_FILE)

    print('Preprocessing Data')
    df_filtered = preprocess_data(df, duration_filter=DURATION_FILTER, rating_filter=RATING_FILTER)

    ft = FeatureTransform(max_categorical_degree=3, min_nonzero_count=5, 
                          combine_categorical_and_numeric=False)

    print('Constructing Feature Vectors')
    X = ft.fit_transform(df_filtered, 
                         categorical_features=CATEGORICAL_COLS, 
                         numeric_features=NUMERIC_COLS)
    X_baseline = df_filtered[BASELINE_COLS]
    y = df_filtered[LABEL_COL].values

    print('Running CV')
    model = LogisticRegression(**LR_PARAMS)
    cv_results = run_cv_loop(X, y, model)

    print('Cross Validation Results')
    print(cv_results.mean() - 2 * cv_results.std() / np.sqrt(cv_results.shape[0] - 1))

    print('Training Full Model')
    model = model.fit(X, y)

    print('Training Baseline Model')
    baseline_model = LogisticRegression().fit(X_baseline, y)

    print(f'Saving model to {MODEL_OUTFILE}')
    with open(MODEL_OUTFILE, 'wb') as outfile:
        dump(
            {'baseline_model': baseline_model, 'model': model, 'feature_transform': ft},
            outfile
         )


# FILE IO
DATA_FILE = 'data/clean/clean_data.csv'
MODEL_OUTFILE = 'models/lr_v1.m'

# Column Definitions
CATEGORICAL_COLS = ['civ_player_1', 'civ_player_2', 'map', 'rank_player_1', 'patch']
NUMERIC_COLS = ['rating_diff_player_1']
BASELINE_COLS = NUMERIC_COLS
LABEL_COL = 'player_1_wins'

# ETL Filters
DURATION_FILTER = 3 * 60
RATING_FILTER = 0
MAX_CATEGORICAL_DEGREE = 3
MIN_NONZERO_COUNT = 5
COMBINE_CATEGORICAL_AND_NUMERIC = True

# Model Params
LR_PARAMS = {'C': 0.0001, 'max_iter': 500}
SCALE_FACTOR = 11/7
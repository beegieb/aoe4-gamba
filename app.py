import streamlit as st
import pandas as pd
import numpy as np
from itertools import product
from pickle import load

from global_params import *

def scale_adjust_pred(pred, scale):
    return np.clip(scale * pred - 0.5 * (scale - 1), 0 ,1)


@st.cache
def load_model(model_file):
    with open(model_file, 'rb') as infile:
        model = load(infile)
    return model

saved_models = load_model(MODEL_OUTFILE)

baseline_model = saved_models['baseline_model']
model = saved_models['model']
ft = saved_models['feature_transform']

civs = ['chinese', 'hre', 'english', 'mongols', 'french', 'rus', 'abbasid', 'delhi']
ranks = ['unranked', 'silver', 'gold', 'platinum', 'diamond', 'conqueror']
cols = [
    'civ_player_1', 'civ_player_2', 'rank_player_1', 'map', 'rating_diff_player_1', 'patch'
]
maps = ['Lipany', 'Boulder Bay', 'The Pit', 'MegaRandom', 'Nagari',
       'King of the Hill', 'Hill and Dale', 'Mountain Pass', 'High View',
       'Danube River', 'Dry Arabia', 'Ancient Spires', 'French Pass',
       'Altai', 'Mongolian Heights', 'Black Forest']

patchs = ['19801', '20249']


def construct_df(civ_p1, civ_p2='any', rank='any', game_map='any', rating_diff=0):
    from itertools import product
    
    if civ_p1 == 'any':
        civ_player_1 = civs
    else:
        civ_player_1 = [civ_p1]
    
    if civ_p2 == 'any':
        civ_player_2 = civs
    else:
        civ_player_2 = [civ_p2]
    
    if rank == 'any':
        rank_player_1 = ranks
    else:
        rank_player_1 = [rank]
    
    if game_map == 'any':
        gmap = maps
    else:
        gmap = [game_map]
    
    if not isinstance(rating_diff, list):
        rating_diff = [rating_diff]
    
    combined_data = list(
        product(
            civ_player_1, civ_player_2, rank_player_1, gmap, rating_diff,
            [max(patchs)]
        )
    )
    
    return pd.DataFrame(combined_data, columns=cols)


def get_kelly_criterion(pwin, gain):
    return pwin - (1 - pwin) / gain


def odds(p):
    return p / (1 - p)


def get_kelly_criterion_with_bet_pool(pw, nw, nl, b):
    pl = (1 - pw)
    
    return (pw * nl - pl * nw) / (nl + pl * b)


def get_model_predictions(predictor, feature_transform, rating_diff, civ1, civ2, game_map):
    prob = predictor.predict_proba(
        feature_transform.transform(
            construct_df(civ1, civ2, rank='conqueror', game_map=game_map, rating_diff=rating_diff)
        )
    ).mean(axis=0)[1]
    
    return scale_adjust_pred(prob, SCALE_FACTOR)

def get_predictions_for_given_rating_diff(rating_diff, civ_player_1, civ_player_2, game_map='any'):

    prob1 = get_model_predictions(model, ft, rating_diff, civ_player_1, civ_player_2, game_map)
    prob2 = get_model_predictions(model, ft, -rating_diff, civ_player_2, civ_player_1, game_map)

    return (prob1 + (1 - prob2)) / 2


def get_egctv_prediction_amount_from_rating_diff(
        bankroll, community_prob_win_p1, rating_diff, civ_p1, civ_p2, game_map='any'):
    prob_p1_win = get_predictions_for_given_rating_diff(rating_diff, civ_p1, civ_p2, game_map)
    prob_p2_win = 1 - prob_p1_win
    
    payout_p1 = 1 / odds(community_prob_win_p1)
    payout_p2 = 1 / odds(1 - community_prob_win_p1)
    
    bet_fraction_p1 = get_kelly_criterion(prob_p1_win, payout_p1)
    bet_fraction_p2 = get_kelly_criterion(prob_p2_win, payout_p2)
    
#     print(payout_p1, payout_p2, bet_fraction_p1, bet_fraction_p2)
    return bankroll * bet_fraction_p1, bankroll * bet_fraction_p2

def get_egctv_prediction_amount_from_rating_diff_with_community_bets(
        bankroll, community_bet_p1, community_bet_p2, 
        rating_diff, civ_p1, civ_p2, game_map='any', use_avg=False):
    prob_p1_win = get_predictions_for_given_rating_diff(rating_diff, civ_p1, civ_p2, game_map)
    
    if use_avg:
        implied_probability = community_bet_p1 / (community_bet_p1 + community_bet_p2)
        prob_p1_win = np.sqrt(prob_p1_win * implied_probability)
    
    prob_p2_win = 1 - prob_p1_win
    
    
    bet_fraction_p1 = get_kelly_criterion_with_bet_pool(
        prob_p1_win, community_bet_p1, community_bet_p2, bankroll
    )
    bet_fraction_p2 = get_kelly_criterion_with_bet_pool(
        prob_p2_win, community_bet_p2, community_bet_p1, bankroll
    )

    return bankroll * bet_fraction_p1, bankroll * bet_fraction_p2


def sidebar():
    sidebar_values = {}
    st.sidebar.subheader('Inputs')
    sidebar_values['rating_player_1'] = st.sidebar.number_input(
        'ELO Rating Player 1', 0, key='rating_p1'
    )
    sidebar_values['civ_player_1'] = st.sidebar.selectbox(
        'Civ Player 1', civs, key='civ_p1'
    )
    
    sidebar_values['rating_player_2'] = st.sidebar.number_input(
        'ELO Rating Player 2', 0, key='rating_p2'
    )
    sidebar_values['civ_player_2'] = st.sidebar.selectbox(
        'Civ Player 2', civs, key='rating_p2'
    )
   
    sidebar_values['map'] = st.sidebar.selectbox(
        'Map', ['any'] + maps, key='map'
    )
    
    sidebar_values['bankroll'] = st.sidebar.number_input(
        'Bankroll', 1, key='bankroll'
    )
    sidebar_values['community_bet_p1'] = st.sidebar.number_input(
        'Community Bet Player 1', 1, key='community_bet_p1'
    )
    sidebar_values['community_bet_p2'] = st.sidebar.number_input(
        'Community Bet Player 2', 1, key='community_bet_p2'
    )
    sidebar_values['use_avg'] = st.sidebar.checkbox('Use Avg', key='use_avg')
    return sidebar_values


def layout(sidebar_values):
    st.title('EGCTV AOE4 Betting Tool')
    
    rating_diff = sidebar_values['rating_player_1'] - sidebar_values['rating_player_2']
    civ1 = sidebar_values['civ_player_1']
    civ2 = sidebar_values['civ_player_2']
    game_map = sidebar_values['map']
    p = get_predictions_for_given_rating_diff(rating_diff, civ1, civ2, game_map)
    b1, b2 = get_egctv_prediction_amount_from_rating_diff_with_community_bets(
        sidebar_values['bankroll'], 
        sidebar_values['community_bet_p1'],
        sidebar_values['community_bet_p2'],
        rating_diff, 
        civ1, 
        civ2,
        game_map  
    )
    
    implied_prob_win = sidebar_values['community_bet_p1'] / (
        sidebar_values['community_bet_p1'] + sidebar_values['community_bet_p2']
    )
    
    model_community_geometric_avg = np.sqrt(implied_prob_win * p)
    
    b1_a, b2_a = get_egctv_prediction_amount_from_rating_diff_with_community_bets(
        sidebar_values['bankroll'], 
        sidebar_values['community_bet_p1'],
        sidebar_values['community_bet_p2'],
        rating_diff, 
        civ1, 
        civ2,
        game_map, 
        use_avg=True
    )
    
    if sidebar_values['use_avg']:
        b1_, b2_ = b1_a, b2_a
    else:
        b1_, b2_ = b1, b2
        
    if b1_ > b2_:
        i = 1
        b = b1_
    else: 
        i = 2
        b = b2_
    
    st.header('Bet Summary')
    st.markdown(
            f"""
            Bet on **Player {i}**
            
            Bet amount: **{int(b)}**
            
            Implied Probabilty of Player 1 Win: **{np.round(100 * implied_prob_win, 2)}%**
            
            Expected Probabilty of Player 1 Win: **{np.round(100 * p, 2)}%**
            
            Geometric Mean of Implied and Expected Probability: **{np.round(100 * model_community_geometric_avg, 2)}%**    
            """
    )
    
    community_edge = np.linspace(0.01, 0.99, 501)
    
    pool = sidebar_values['community_bet_p1'] + sidebar_values['community_bet_p2']
    c1, c2 = get_egctv_prediction_amount_from_rating_diff_with_community_bets(
        sidebar_values['bankroll'], 
        community_edge * pool,
        (1 - community_edge) * pool,
        rating_diff, 
        civ1, 
        civ2,
        game_map
    )
    
    c1[c1 < 0] = np.nan
    c2[c2 < 0] = np.nan
    
    plot_df = pd.DataFrame({
            'Player 1': c1, 
            'Player 2': c2, 
            'Community Prob Player 1 Win': community_edge
        })
    
    st.header('Bet Amount vs Community Probability of Player 1 Win')
    st.line_chart(plot_df.set_index('Community Prob Player 1 Win'))
    
    pc = pool * community_edge
    pnc = pool * (1 - community_edge)
    adjusted_edge = (
        (pc + pd.Series(c1).fillna(0)) / 
        (pool + pd.Series(c2).fillna(0) + pd.Series(c1).fillna(0))
    )
    plot_df = pd.DataFrame({
            'Player 1': c1 * odds(1 - adjusted_edge) * p - c1 * (1 - p), 
            'Player 2': c2 * odds(adjusted_edge) * (1 - p) - c2 * p, 
            'Community Prob Player 1 Win': community_edge
        })
    st.header('Expected Reward vs Community Probability of Player 1 Win')
    st.line_chart(plot_df.set_index('Community Prob Player 1 Win'))
    

sidebar_values = sidebar()
layout(sidebar_values)

# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:59:20 2026

@author: coleb
"""
#%% Initialize

#### Libraries, Paths, and Imports
import os
# import sys
# import gif
# import copy
# import time
# import math
# import pickle
# import sklearn
# import itertools
import importlib
# import neurodsp
# import matplotlib
# import numpy as np
# import scipy as sp
# import pandas as pd
# import matplotlib_venn
# import statsmodels.api as sm
# import statsmodels.formula.api as sm_api
# import matplotlib.lines as mlines
# from matplotlib import pyplot as plt
# import matplotlib.patches as mpatches
# from matplotlib.colors import Normalize
# from matplotlib.colors import BoundaryNorm
# from numpy.polynomial.polynomial import polyfit

# import Whitehall_utils as utils
# from file_info import get_block_info, get_area_info

# import DecisionMakingBehavior_Whitehall as BehaviorAnalysis

from Whitehall_Processing import load_data

from Whitehall_ProcessingChecks import plot_unit_psth

import Whitehall_Globals
from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
REGRESSOR_SUPERSET_DICT,ALL_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
LEARNING_RATES,ALPHA_THRESHOLD,
COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES,
OVERWRITE_SPIKES,OVERWRITE_LFP,LOAD_BEHAV,LOAD_SPIKES,LOAD_LFP,VERBOSE)

import Whitehall_LearningRateAnalysis
from Whitehall_LearningRateAnalysis import Process_LearningRates, LearningRate_Analysis

import Whitehall_BehaviorAnalysis
from Whitehall_BehaviorAnalysis import BehaviorPlots, Behavior_Analysis


os.chdir(PROJ_FOLDER)

#%% Load Data

from Whitehall_Data import SessionData

SPIKES_LIST, BEHAV_LIST, LFP_LIST = load_data(OVERWRITE_SPIKES, OVERWRITE_LFP, LOAD_BEHAV, LOAD_SPIKES, LOAD_LFP, VERBOSE)

DATA = SessionData(SESSIONS, SPIKES_LIST, BEHAV_LIST, LFP_LIST)



#%% Reload scripts
# if an imported script was edited, run this section to update the import

# importlib.reload(Whitehall_LearningRateAnalysis)
# from Whitehall_LearningRateAnalysis import Process_LearningRates, LearningRate_Analysis

# importlib.reload(Whitehall_BehaviorAnalysis)
# from Whitehall_BehaviorAnalysis import BehaviorPlots, Behavior_Analysis

# importlib.reload(Whitehall_Globals)
# from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
# PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
# REGRESSOR_SUPERSET_DICT,ALL_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
# VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
# T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
# LEARNING_RATES,ALPHA_THRESHOLD,
# COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES)



# %% Behavior

# %%% Test LR Grid
# session, subsession, trials = "braz20260911_03_te2608", 'all trials', (1000,1200)
# session, subsession, trials = "braz20260728_03_te2536", 'all trials', (1000,1200)
# session, subsession, trials = "braz20260909_03_te2602", 'all trials', (0,100)

# bp=BehaviorPlots(DATA,session,subsession)

# _=bp.plot_values_lr_grid(num_targs=2, trials_to_plot=trials,
#                 dual_color_by='pos', dual_other_alpha=0.5,
  #               cmap='viridis', save_flag=False)



#%%% Test imposing LRs and recalculating value
# session, subsession, trials = SESSIONS[0], 'all trials', (1000,1200)

# BEHAV_LIST[0].get_behavior()
# bp=BehaviorPlots(DATA,session,subsession)
# _=bp.plot_values_vs_rewprob(num_targs=2,trials_to_plot=trials,save_flag=False)

# BEHAV_LIST[0].get_behavior(True,[0.1,0.1],'DualBaselineSide')
# bp=BehaviorPlots(DATA,session,subsession)
# _=bp.plot_values_vs_rewprob(num_targs=2,trials_to_plot=trials,save_flag=False)

# BEHAV_LIST[0].get_behavior(True,[0.7,0.7],'DualBaselineSide')
# bp=BehaviorPlots(DATA,session,subsession)
# _=bp.plot_values_vs_rewprob(num_targs=2,trials_to_plot=trials,save_flag=False)

# BEHAV_LIST[0].get_behavior(True,[0.7,0.1],'DualBaselineSide')
# bp=BehaviorPlots(DATA,session,subsession)
# _=bp.plot_values_vs_rewprob(num_targs=2,trials_to_plot=trials,save_flag=False)

# BEHAV_LIST[0].get_behavior(True,[0.1,0.7],'DualBaselineSide')
# bp=BehaviorPlots(DATA,session,subsession)
# _=bp.plot_values_vs_rewprob(num_targs=2,trials_to_plot=trials,save_flag=False)

#%% Learning Rates

#%%% Get behavior learning rate grids (needs only be run once)
# Process_LearningRates.get_learning_rate_grid_behavior(DATA)

#%%% Get best learning rate for each neuron

# file_name = 'LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3'
# _ = Process_LearningRates(DATA, value_model='DualBaselineSide',
#                             do_even_num_trials=True,
#                             normalize_within_trials=False,
#                             normalize_across_trials=True,
#                             encoding_alpha_thresh=0.005,
#                             n_consec=3,     
#                             file_save_name=file_name)

file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
_ = Process_LearningRates(DATA, value_model='BaselineSide',
                            do_even_num_trials=True,
                            normalize_within_trials=False,
                            normalize_across_trials=False,
                            encoding_alpha_thresh=0.005,
                            n_consec=3,     
                            file_save_name=file_name)

# file_name = 'LearningRates_dualbaslineside_evenntrials_bothnorm_alpha005_nconsec3'
# _ = Process_LearningRates(DATA, value_model='DualBaselineSide',
#                             do_even_num_trials=True,
#                             normalize_within_trials=True,
#                             normalize_across_trials=True,
#                             encoding_alpha_thresh=0.005,
#                             n_consec=3,     
#                             file_save_name=file_name)


#%%% Analyze learning rates

# file_name = 'LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3'
# _ = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)

# file_name = 'LearningRates_baslineside_evenntrials_acrosstrnorm_alpha005_nconsec3'
# _ = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)

# file_name = 'LearningRates_dualbaslineside_evenntrials_bothnorm_alpha005_nconsec3'
# _ = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)


#%%% Compare rsqr of single vs dual lr

files = ['LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3',
         'LearningRates_baslineside_evenntrials_acrosstrnorm_alpha005_nconsec3']
names = ['Dual',
         'Single']

# LearningRate_Analysis.compare_rsqr(files,names)

#%%% Rainbow Plots of specific units
# unit, regressor, learning_rates, value_model = "Unit D-1-10 braz20260728_03_te2536_u1", 'Q2', [0.05,0.6], 'DualBaselineSide'
# unit, regressor, learning_rates, value_model = "Unit D-1-32 braz20260728_03_te2536_u1", 'Qchosen', [0.8,0.35], 'DualBaselineSide'
# unit, regressor, learning_rates, value_model = "Unit D-1-27 braz20260728_03_te2536_u1", 'Q2', [0.5,0.5], 'DualBaselineSide'
# unit, regressor, learning_rates, value_model = "Unit D-1-27 braz20260728_03_te2536_u1", 'Qchosen', [], 'DualBaselineSide'
# unit, regressor, learning_rates, value_model = "Unit A-1-19 braz20260728_03_te2536_u1", 'Qchosen', [], 'DualBaselineSide'
# unit, regressor, learning_rates, value_model = "Unit C-1-19 braz20260729_03_te2539_u1", 'Q2', [0.01], 'BaselineSide'
# unit, regressor, learning_rates, value_model = "Unit D-1-03 braz20260729_03_te2539_u1", 'Q1', [0.023], 'BaselineSide'
# unit, regressor, learning_rates, value_model = "Unit D-1-10 braz20260729_03_te2539_u1", 'Qchosen', [0.9], 'BaselineSide'



# fig,is_sig,sig_bins = \
#     LearningRate_Analysis.rainbow_temporal_encoding_plots(DATA,
#             unit, regressor, learning_rates, value_model,
#             alpha=0.005, n_consec=3, n_value_bins=8, 
#             normalize_across_trials=False, normalize_within_trials=False)
    
    # need to debug. why arent betas changing when I change from default lrs to specific lrs?
    # also need to do if normacross and normwithin vs normacross not within and normwihtin not across

#%% Processing

#%%% PSTH
# _=plot_unit_psth(DATA, unit="Unit D-1-03 braz20260729_03_te2539_u1", normalize_across_trials=False, normalize_within_trials=False)

# _=plot_unit_psth(DATA, unit='Unit A-1-19 braz20260728_03_te2536_u1', normalize_across_trials=False, normalize_within_trials=False)
# _=plot_unit_psth(DATA, unit='Unit A-1-19 braz20260728_03_te2536_u1', normalize_across_trials=False, normalize_within_trials=True)

# _=plot_unit_psth(DATA, unit='Unit D-1-10 braz20260728_03_te2536_u1', normalize_across_trials=False, normalize_within_trials=False)
# _=plot_unit_psth(DATA, unit='Unit D-1-10 braz20260728_03_te2536_u1', normalize_across_trials=False, normalize_within_trials=True)

# _=plot_unit_psth(DATA, unit='Unit C-1-26 braz20260803_03_te2548_u1', normalize_across_trials=False, normalize_within_trials=False)
# _=plot_unit_psth(DATA, unit='Unit C-1-26 braz20260803_03_te2548_u1', normalize_across_trials=False, normalize_within_trials=True)

# _=plot_unit_psth(DATA, unit='Unit D-1-10 braz20260803_03_te2548_u1', normalize_across_trials=False, normalize_within_trials=False)
# _=plot_unit_psth(DATA, unit='Unit D-1-10 braz20260803_03_te2548_u1', normalize_across_trials=False, normalize_within_trials=True)

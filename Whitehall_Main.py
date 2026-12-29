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

import Whitehall_utils as utils
# from file_info import get_block_info, get_area_info

# import DecisionMakingBehavior_Whitehall as BehaviorAnalysis

from Whitehall_Processing import load_data

from Whitehall_ProcessingChecks import plot_unit_psth


from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
NUISANCE_REGRESSORS,VALUE_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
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

#%%% Value and FR vs Trials

# unit, subsession, trials ="Unit C-1-19 braz20260729_03_te2539_u1", 'all trials', (0,1080)
# # lr, smoothing =  [0.01], 30
# lr, smoothing =  [0.42697082405892106], 30


# session = utils.get_session_from_unit(unit)
# bp=BehaviorPlots(DATA,session,subsession,lr)
# _,_,_ = bp.plot_behavior(['values', 'rewprob', 'blocks', 'fr'],
#                                 value_cols=['Q2'], choice_targets=[2],
#                                 unit=unit, smooth_window=smoothing,trials_to_plot=trials)

#%% Learning Rates

#%%% Get behavior learning rate grids (needs only be run once)
# Process_LearningRates.get_learning_rate_grid_behavior(DATA)

#%%% Get best learning rate for each neuron

file_name = 'LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3'
_ = Process_LearningRates(DATA, value_model='DualBaselineSide',
                            do_even_num_trials=True,
                            normalize_within_trials=False,
                            normalize_across_trials=False,
                            encoding_alpha_thresh=0.05,
                            n_consec=3,     
                            file_save_name=file_name)

# os.system("shutdown /s /t 60")

# file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# _ = Process_LearningRates(DATA, value_model='BaselineSide',
#                             do_even_num_trials=True,
#                             normalize_within_trials=False,
#                             normalize_across_trials=False,
#                             encoding_alpha_thresh=0.005,
#                             n_consec=3,     
#                             file_save_name=file_name)

# file_name = 'LearningRates_neurontyping_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# _ = Process_LearningRates(DATA, value_model='BaselineSide',
#                             do_even_num_trials=True,
#                             normalize_within_trials=False,
#                             normalize_across_trials=False,
#                             encoding_alpha_thresh=0.005,
#                             n_consec=3,     
#                             file_save_name=file_name)

#%%% Copy over learning rate dfs from hard drive

# utils.copy_dfs("D:\Whitehall\data", DATA_FOLDER, "LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3")

#%%% Analyze learning rates

# file_name = 'LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3'
# file_name = 'LearningRates_neurontyping_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# LR = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)

# file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# LR = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)
# LR.plot_learning_rate_hist_neuron_type(neuron_types=['Qoffer'])
# LR.plot_learning_rate_swarms_neuron_type(neuron_types=['Qoffer'])
# LR.plot_learning_rate_violins_neuron_type(neuron_types=['Qoffer','Qchosen'])

# file_name = 'LearningRates_dualbaslineside_evenntrials_bothnorm_alpha005_nconsec3'
# _ = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)


#%%% LR vs encoding duration

# LR.plot_lr_vs_encoding_duration()


#%%% Compare rsqr of single vs dual lr

# files = ['LearningRates_dualbaslineside_evenntrials_acrosstrnorm_alpha005_nconsec3',
#          'LearningRates_baslineside_evenntrials_acrosstrnorm_alpha005_nconsec3']
# names = ['Dual',
#          'Single']

# LearningRate_Analysis.compare_rsqr(files,names)


#%%% Look at units in lr df sorted by rsqr
# file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# LR = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)

# df_sorted = LR.allsess_lr_df.sort_values(by='R-Squared',ascending=False)
# utils.save_csv(df_sorted,'SortedLRdf','',r"C:\Users\coleb\Desktop")

#%%% Rainbow Plots of specific units
# value_model = 'BaselineSide'
# file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# LR = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)
# df = LR.allsess_lr_df

# units_subsessions = [('Unit D-1-31 braz20260908_03_te2599_u1','stable block'),
#                      ('Unit D-1-27 braz20260910_03_te2605_u1','volatile block'),
#                      ('Unit D-1-26 braz20260814_03_te2572_u1','volatile block'),
#                      # ('Unit D-1-03 braz20260730_03_te2542_u1','volatile block'),
#                      # ('Unit C-1-24 braz20260805_03_te2554_u1','all trials'),
                     
#                      # ('Unit D-1-06 braz20260804_03_te2551_u1','all trials'),
#                      ('Unit D-1-02 braz20260803_03_te2548_u1','all trials'),
#                      ('Unit D-1-13 braz20260910_03_te2605_u1','stable block'),
#                      ('Unit D-1-03 braz20260729_03_te2539_u1','stable block'),
#                      ('Unit D-1-22 braz20260925_03_te2625_u1','stable block')]

# for unit,subsession in units_subsessions:
#     # Get unit data
#     regressor = df['Neuron Type'].loc[(df['Unit']==unit) & (df['Subsession']==subsession)].values[0]
#     learning_rates = df['Learning Rate'].loc[(df['Unit']==unit) & (df['Subsession']==subsession)].values[0]
    
#     _,_,_ = \
#         LearningRate_Analysis.rainbow_temporal_encoding_plots_new(DATA,
#                 unit, regressor, [learning_rates], value_model,
#                 alpha=0.005, n_consec=3, n_value_bins=8, 
#                 normalize_across_trials=False, normalize_within_trials=False)
    

#%%% Investigate R-sqr of lr units
# file_name = 'LearningRates_baslineside_evenntrials_nonorm_alpha005_nconsec3'
# LR = LearningRate_Analysis(file_name,do_stable_first_only=False,do_volatile_first_only=False)

# _=LearningRate_Analysis.plot_rsquared_violins(LR.allsess_lr_df, group_by="subsession")
# _=LearningRate_Analysis.plot_rsquared_violins(LR.allsess_lr_df, group_by="neuron_type")
# _=LearningRate_Analysis.plot_rsquared_violins(LR.allsess_lr_df, group_by="area")
# _=LearningRate_Analysis.plot_rsquared_3d(LR.allsess_lr_df, subsession="all trials")
    
#%%% Rainbow plots of ALL units

# LR.rainbow_plots_all_units(DATA)


#%%% Check out Spikes
# session = 'braz20260804_03_te2551'
# session = 'braz20260730_03_te2542'
# Spikes, Behav, LFP = DATA.get(SESSIONS.index(session), session)
# print(Spikes.psth_dict.keys())
# print('\n')
# print(Spikes.unit_labels)
# print('\n')
# print(Spikes.excluded_units)

#%%% Find when lr is too low using anova
# session = 'braz20260804_03_te2551'
# session = 'braz20260730_03_te2542'
# Spikes, Behav, LFP = DATA.get(SESSIONS.index(session), session)
# Behav.behavior_df.columns
# utils.save_csv(Behav.behavior_df,'behavexample','',r"C:\Users\coleb\Desktop")

# lrs = [0.001,0.01,0.05,0.1,0.2,0.3,0.5]

# for learning_rate in lrs:
    # Behav.get_behavior(Q_learning=True,learning_rates=[learning_rate],value_model='BaselineSide')
    
    # print(f'--------LR={learning_rate}--------')
    # Behav.print_range_var(['Q1','Q2','Qchosen'])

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

#%% Check rewprobs and stab/vol

# Whitehall_BehaviorAnalysis.check_rewprobs(DATA)
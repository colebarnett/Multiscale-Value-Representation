# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 14:30:16 2026

@author: coleb
"""
#### Libraries, Paths, and Imports
import os
import sys
# import gif
# import copy
import time
# import math
# import pickle
# import sklearn
# import neurodsp
# import matplotlib
import numpy as np
import scipy as sp
import pandas as pd
# import matplotlib_venn
# import statsmodels.api as sm
# import statsmodels.formula.api as sm_api
# import matplotlib.lines as mlines
from matplotlib import pyplot as plt
# import matplotlib.patches as mpatches
# from matplotlib.colors import BoundaryNorm
# from numpy.polynomial.polynomial import polyfit

import Whitehall_utils as utils
from file_info import get_block_info, get_area_info

from Whitehall_Processing import ProcessSpikes,ProcessBehavior

from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
REGRESSOR_SUPERSET_DICT,ALL_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
LEARNING_RATES,ALPHA_THRESHOLD,
COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES,
OVERWRITE_SPIKES,OVERWRITE_LFP,LOAD_BEHAV,LOAD_SPIKES,LOAD_LFP,VERBOSE)

from RishiValueModeling import ValueModelingClass
import DecisionMakingBehavior_Whitehall as BehaviorAnalysis
from TwoStageQLearning_DualBaselineSide import Calc_DistrQlearning_2Targs_DualBaselineSide
from TwoStageQLearning_BaselineSide import Calc_DistrQlearning_2Targs_BaselineSide

#%%

def run_value_model_comparison():
    
    aics_list=[]
    for s,session in enumerate(SESSIONS):
        
        hdf_file = os.path.join(DATA_FOLDER, session, session + '.hdf')
        vmc = ValueModelingClass()
        fig, ax1,ax2,ax3,ax4, aic_values, ll_values, acc_values = vmc.plot_model_comparison(hdf_file, num_trials_A=0, num_trials_B=0)
        aics_list.append(aic_values)
    
    
    ## sum aic over sessions
    models = list(aics_list[0].keys())
    tot_aic_dict = {}
    
    for model in models:
        
        aics = []
        for aic_dict in aics_list: #umpack each sess
            
            aics.append(aic_dict[model])
        
        tot_aic_dict[model] = np.sum(aics)
     
        
    ## plot
    fig,ax = plt.subplots(layout='constrained')
    # Sort models by aic (lower is better)
    sorted_models = sorted(tot_aic_dict.items(), key=lambda x: x[1])
    model_names = [key for key,val in sorted_models]
    aic_vals = [aic for _, aic in sorted_models]
    
    # Create bar chart
    bars = ax.barh(range(len(sorted_models)), aic_vals, alpha=0.7)
    
    ax.set_yticks(range(len(sorted_models)))
    ax.set_yticklabels(model_names, fontsize=10)
    ax.set_xlabel('AIC (lower is better)', fontsize=14)
    ax.set_title('Model Comparison (AIC)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Highlight best model (lowest AIC)
    best_idx = 0
    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(3)
    
    # Add AIC values as text
    for i, (model, aic) in enumerate(sorted_models):
        ax.text(aic + (max(aic_vals) - min(aic_vals)) * 0.01, i, 
                f'{aic:.1f}', 
                va='center', fontsize=9)

    return


def units_by_ch(DATA):
    
    areas = ('Cd','OFC')
    n_chs_per_area=32
    dict_out={}
    for area,area_code in zip(areas,['Unit C','Unit D']):
        
        counter=np.zeros(n_chs_per_area)
        for s, session, Spikes, Behav, LFP in DATA.items():

            incl_spikes = Spikes.fr_df.columns
            
            area_spikes = [sp for sp in incl_spikes if area_code in sp]
            
            for ch in range(n_chs_per_area):
            
                if ch+1 < 10:
                    unit_code = f'{area_code}-1-0{str(ch+1)}' #e.g. Unit D-1-09
                elif ch+1 > 9:
                    unit_code = f'{area_code}-1-{str(ch+1)}' #e.g. Unit D-1-25
                counter[ch] += len([sp for sp in area_spikes if unit_code in sp])
                
        
        fig,ax=plt.subplots(layout='constrained')
        ax.bar(np.arange(n_chs_per_area)+1,counter)
        ax.set_title(f'{area} spike count per ch')
        ax.set_ylabel('Num Included Spikes')
        ax.set_xlabel('Ch num')
        ax.set_xticks(np.arange(n_chs_per_area,step=2)+1)
        
        dict_out[f'unit counts per ch, {area}'] = counter
        
        
    utils.save_pkl(dict_out,'UnitCountsByCh','',DATA_FOLDER)    
    return 


def units_totals_new(DATA):
    
    areas = ('Cd','OFC')
    totals = {}
    sortd=[]
    incl=[]
    for area,area_code in zip(areas,['Unit C','Unit D']):
        
        s_counter=0
        i_counter=0
        for s, session, Spikes, Behav, LFP in DATA.items():
            
            sorted_spikes = Spikes.unit_labels
            incl_spikes = Spikes.fr_df.columns
            
            # sortd.append(len([sp for sp in sorted_spikes if area_code in sp]))
            # incl.append(len([sp for sp in incl_spikes if area_code in sp]))
            # val.append(len([sp for sp in value_spikes if area_code in sp]))
            s_counter+=len([sp for sp in sorted_spikes if area_code in sp])
            i_counter+=len([sp for sp in incl_spikes if area_code in sp])
        
        sortd.append(s_counter)
        incl.append(i_counter)
    
    totals={'Sorted': sortd,
            'Included': incl}
    
    fig,ax=plt.subplots(layout='constrained')
    res = ax.grouped_bar(totals, tick_labels=areas, group_spacing=1)
    for container in res.bar_containers:
        ax.bar_label(container, padding=3)

    # Add some text for labels, title, etc.
    ax.set_ylabel('Number of units')
    ax.set_title('Unit Totals')
    ax.legend(loc='upper left', ncols=1)
    ax.set_ylim(0,375)
  
    return

def behavior_checks(DATA):
    
    print('BEHAVIOR CHECKS')
    
    all_trials=[]
    unique_trials=[]
    completed_trials=[]
    pct_rewarded=[]
    side_bias=[]
    rights=[]
    lefts=[]
    for s, session, Spikes, Behav, LFP in DATA.items():
        
        print(f'{session}: {s+1}/{len(SESSIONS)}')
        #add in for subsession here
        
        
        #load hdf
        be = BehaviorAnalysis.ChoiceBehavior_Whitehall([Behav.hdf_file]) #method needs hdf filenames in a list
        
        #get info about trials
        all_ = len(be.ind_center_states)
        unique = len(be.ind_wait_states)
        completed = len(be.ind_check_reward_states)
        hold_pen = len(be.ind_hold_penalty_states)
        timeout = len(be.ind_timeout_penalty_states)
        rewarded = len(be.ind_reward_states)
        pct_rew = rewarded/completed
        side = Behav.behavior_df['ChoiceSide'] # -1 or 1
        bias = np.mean(side)
        right = np.sum(side == -1)
        left = np.sum(side == -1)
        assert right + left == len(side)
        
        assert abs(completed + hold_pen + timeout - all_) < 2 #making sure number of total trials add up (can be off by 1 since task can end abruptly)
        
        all_trials.append(all_)
        unique_trials.append(unique)
        completed_trials.append(completed)
        pct_rewarded.append(pct_rew)
        side_bias.append(bias)
        rights.append(right)
        lefts.append(left)
        print(f'All trials: {all_}')
        print(f'Unique trials: {unique}')
        print(f'Completed trials: {completed}')
        print(f'Percent completed trials rewarded: {pct_rew}')
        print(f'Side bias: {bias}')
        
        print('-'*30)
        
    # summarize info across sessions using histograms
    fig,axs = plt.subplots(2,2,layout='constrained')
    axs[0,0].hist(all_trials,color='tab:blue')
    axs[0,0].set_title('Num Trials')
    
    # axs[1,0].hist(side_bias,color='tab:orange')
    # axs[1,0].set_title('Side Bias')
    axs[1,0].scatter(lefts,rights,color='tab:orange')
    axs[1,0].set_xlabel('left choices')
    axs[1,0].set_ylabel('right choices')
    axs[1,0].set_title('Left/Right Choices')
    
    axs[0,1].hist(completed_trials,color='tab:green')
    axs[0,1].set_title('Num Completed Trials')
    
    axs[1,1].hist(pct_rewarded,color='tab:red')
    axs[1,1].set_title('Pct Trials Rewarded')
    
    

    fig.suptitle('Behavior Checks - Histograms over all sessions')
    
    return


def spike_inclusion_sanity():
    
    session = "braz20260729_03_te2539"
    _ = ProcessSpikes(session,True)
    
    # for session in SESSIONS[:3]:
    #     _=ProcessSpikes(session,True)
    
    return

def plot_unit_psth(DATA, unit, normalize_across_trials=False, normalize_within_trials=False):
    """Trial-averaged PSTH (mean +/- SEM) for one unit.

    unit : unit label, e.g. 'Unit C-1-03 braz20260911_03_te2608_u1'
    normalize_within_trials : z-score each trial across time bins (axis=1)
    normalize_across_trials : z-score each time bin across trials (axis=0)
    """
    # Load session data from the unit label
    session = unit.split()[-1].rsplit('_', 1)[0]
    Spikes, Behav, LFP = DATA.get(SESSIONS.index(session), session)
    psths = Spikes.psth_dict[unit]
    assert psths.shape[1] == N_TIMEBINS
    mean_fr = Spikes.raw_fr_df[unit].mean()

    # Normalize as specified (within-trial first)
    norm_steps = []
    if normalize_within_trials:
        psths = sp.stats.zscore(psths, axis=1)
        norm_steps.append('z-scored within trials')
    if normalize_across_trials:
        psths = sp.stats.zscore(psths, axis=0)
        norm_steps.append('z-scored across trials')
    norm_str = ', then '.join(norm_steps) if norm_steps else 'raw (no normalization)'

    avg, sem = utils.get_avg_sem(psths, axis=0)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(T_VECTOR, avg, color='k')
    ax.fill_between(T_VECTOR, avg - sem, avg + sem, color='k', alpha=0.2)

    # Dotted line at the unit's trial-averaged FR (only meaningful on the raw-FR scale)
    if not norm_steps:
        ax.axhline(mean_fr, color='k', linestyle=':', label=f'mean FR = {mean_fr:.2f}')
        ax.legend(frameon=False)

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('FR (z)' if norm_steps else 'FR')
    ax.set_title(f'{unit}\n{norm_str} (n={psths.shape[0]} trials)')
    plt.show()

    return fig





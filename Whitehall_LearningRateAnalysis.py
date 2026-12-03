# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 13:31:09 2026

@author: coleb
"""
#### Libraries, Paths, and Imports
import os
# import sys
# import gif
# import copy
import time
# import math
# import pickle
# import sklearn
import itertools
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
from matplotlib.colors import Normalize
# from matplotlib.colors import BoundaryNorm
# from numpy.polynomial.polynomial import polyfit

import Whitehall_utils as utils
from file_info import get_block_info, get_area_info
# import DecisionMakingBehavior_Whitehall as BehaviorAnalysis
from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
REGRESSOR_SUPERSET_DICT,ALL_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
LEARNING_RATES,ALPHA_THRESHOLD,
COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES)


os.chdir(PROJ_FOLDER)

#%% Main


def _timebin_lin_reg(psth,behav_df,value_type,normalize_across_trials):
    # regress fr against the given behavior calculated for this learning rate and set of regressors
    # do this for each timebin
    
    fits = [utils.linear_encoding_regression(psth[:,k],behav_df,normalize_across_trials) for k in range(N_TIMEBINS)]
    
    fit_fpvals = np.array([f.f_pvalue for f in fits])
    reg_pvals = np.array([f.pvalues[value_type] for f in fits])
    beta_coefs = np.array([f.params[value_type] for f in fits])
    rsqrs = np.array([f.rsquared for f in fits])
    lls = np.array([f.llf for f in fits])
    
    return fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls

def _lr_timebin_lin_reg(learning_rates,Behavior,psth_subsess,trials,regressors,neuron_type,value_model,normalize_across_trials):
    # Do _timebin_lin_reg() but for any given learning rate(s)
    
    #get behav with any lrs for the current subsess
    Behavior.get_behavior(Q_learning=True,learning_rates=learning_rates,value_model=value_model)
    behav_subsess = Behavior.behavior_df[regressors].iloc[trials]
    
    # regress fr against the behavior calculated for this learning rate and set of regressors
    # do this for each timebin
    fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _timebin_lin_reg(psth_subsess,behav_subsess,neuron_type,normalize_across_trials)
    
    return fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls

def _best_ll_lr_timebin_lin_reg(learning_rates,Behavior,psth,trials,regressors,neuron_type,value_model,normalize_across_trials,n_consec):
    # Do _lr_timebin_lin_reg() and return the avg of the best N log likelihoods, where N=ENCODING_NCONSEC
    
    _, _, _, _, lls = _lr_timebin_lin_reg(learning_rates,Behavior,psth,trials,regressors,neuron_type,value_model,normalize_across_trials)

    return utils.mean_of_top_n_of_arr(lls,n_consec)



class Process_LearningRates:
    
    def __init__(self,DATA,
                    value_model='DualBaselineSide',
                    do_even_num_trials=True,
                    normalize_within_trials=False,
                    normalize_across_trials=True,
                    encoding_alpha_thresh=0.005, #significance threshold for each timebin
                    n_consec=3, #num of consecutive significant time bins needed to be determined as encoding):     
                    file_save_name='LearningRates'):
       
        self.lr_dfs = []
        for s,session in enumerate(SESSIONS):
            
            start = time.time()

            try:
                lr_grid_behav_dict = utils.load_pkl('LR_Grid_behavior_dfs_dict',session,DATA_FOLDER)
            except FileNotFoundError:
                print('Need to run get_learning_rate_grid_behavior first!')
                return
            
            # Get learning rate for each unit
            Spikes, Behav, _ = DATA.get(s,session)
            
            learning_rate_df = self.get_learning_rates(Spikes.psth_dict,Behav,lr_grid_behav_dict,
                                   value_model,
                                   do_even_num_trials,
                                   normalize_within_trials,
                                   normalize_across_trials,
                                   encoding_alpha_thresh, #significance threshold for each timebin
                                   n_consec, #num of consecutive significant time bins needed to be determined as encoding):     
                                   )
                
            utils.save_csv(learning_rate_df,file_save_name,session,DATA_FOLDER)

            utils.get_time_left_big(start,s,len(SESSIONS))
                
            self.lr_dfs.append(learning_rate_df)
       
        self.allsess_lr_df = utils.merge_sessions_df(self.lr_dfs)
        utils.save_csv(self.allsess_lr_df,file_save_name,'',DATA_FOLDER)
        
        return 
    
    @staticmethod
    def get_learning_rate_grid_behavior(DATA):
        for s,session in enumerate(SESSIONS):
            
            start = time.time()
            Spikes, Behav, LFP = DATA.get(s,session)
            Behav.get_learning_rate_grid_behavior()
            utils.get_time_left(start,s,len(SESSIONS))
            
        return

    @staticmethod
    def get_learning_rates(psth_dict, Behavior, lr_grid_behav_dict,
                           value_model='DualBaselineSide',
                           do_even_num_trials=True,
                           normalize_within_trials=False,
                           normalize_across_trials=False,
                           encoding_alpha_thresh=0.005,  # significance threshold for each timebin
                           n_consec=3,  # num consecutive significant bins needed to count as encoding
                           ):
        """
        Fit RL learning rate(s) per unit by regressing binned firing rates on model-derived
        value regressors, separately for each subsession.
        
        For SUBSESSIONS[0] ('all trials'), the neuron type (value regressor set), encoding
        timebins and learning rate(s) are all fit. For the remaining subsessions ('stable
        block', 'volatile block'), the neuron type and timebins are fixed to the 'all trials'
        fit, and only the learning rate(s), beta coefficients and R^2 are refit. Units with
        no significant encoding in 'all trials' get 'None' entries in every subsession.
        
        Parameters
        ----------
        psth_dict : dict
            unit -> PSTH array of shape (n_trials, N_TIMEBINS), covering all session trials.
        Behavior : object
            Behavior object; its behavior_df is restored to the original on return.
        lr_grid_behav_dict : dict
            value_model -> {'learning rate grid': array of LRs to test,
                            'data': {LR key -> behavior_df with value regressors computed
                                     at that LR}}. The LR key is a (pos, neg) tuple for dual-LR
            models and a single float otherwise, rounded to 2 decimals.
        value_model : str
            RL value model name. Models containing 'Dual' fit separate positive and negative
            learning rates; all others fit a single learning rate.
        do_even_num_trials : bool
            If True, select subsession trials with utils.get_trials_even_num, else utils.get_trials.
        normalize_within_trials : bool
            If True, z-score each trial's PSTH across timebins before fitting.
        normalize_across_trials : bool
            Passed to the timebin regressions to normalize across trials.
        encoding_alpha_thresh : float
            Per-timebin significance threshold for the model F-test and value regressor.
        n_consec : int
            Number of consecutive significant timebins required to classify a unit as
            encoding; also the number of top bins averaged for R^2 / log-likelihood.
        
        Returns
        -------
        learning_rate_df : pd.DataFrame
            One row per unit x subsession with columns: Unit, Subsession, Neuron Type,
            learning rate column(s) ('Pos Learning Rate' and 'Neg Learning Rate', or
            'Learning Rate'), Timebin Indices, Beta Coefs, R-Squared.
        """
        behavior_df_orig = Behavior.behavior_df.copy()
        is_dual = 'Dual' in value_model
        n_lrs = 2 if is_dual else 1
        lr_cols = ['Pos Learning Rate', 'Neg Learning Rate'] if is_dual else ['Learning Rate']
        lr_grid = lr_grid_behav_dict[value_model]['learning rate grid']
        lr_data = lr_grid_behav_dict[value_model]['data']
        get_trials = utils.get_trials_even_num if do_even_num_trials else utils.get_trials
        print(f'{len(psth_dict)} neurons')
        

        def empty_fit():
            """Return a placeholder fit result for a unit with no encoding (all fields 'None', R^2 = 0)."""
            return {'type': 'None', 'bins': 'None', 'lrs': ['None'] * n_lrs, 'betas': 'None', 'rsqr': 0.}
        

        def fit(psth, trials, fixed=None):
            """
            Fit one unit within one subsession: grid search over learning rate(s), then
            refine the best grid point with Nelder-Mead.
            
            Parameters
            ----------
            psth : array, shape (n_subsession_trials, N_TIMEBINS)
                The unit's PSTHs restricted to the subsession's trials.
            trials : array-like
                Indices of the subsession's trials into the full behavior_df.
            fixed : tuple (neuron_type, bin_idxs) or None
                None: free fit. Search all neuron types in REGRESSOR_SUPERSET_DICT; a candidate
                counts only if utils.find_sig_bins finds n_consec consecutive significant bins.
                Tuple: search only the learning rate(s), using the given neuron type and timebins,
                with no significance requirement.
            
            Returns
            -------
            dict
                Keys: 'type' (neuron type), 'bins' (timebin indices), 'lrs' (list of learning
                rates), 'betas' (beta coefficients at those bins) and 'rsqr' (mean of the top
                n_consec R^2 values). Returns an empty fit if no candidate qualifies.
            """
            types = (REGRESSOR_SUPERSET_DICT if fixed is None
                     else {fixed[0]: REGRESSOR_SUPERSET_DICT[fixed[0]]})
            best = empty_fit()
            if fixed is not None:
                best['rsqr'] = -np.inf  # always take the best LR for the fixed type/bins
                

            def consider(lrs, value_type, reg_out):
                """
                Score one candidate (learning rate(s) + neuron type) from its timebin regression
                output, and replace `best` if it has a higher R^2.
                
                Free fit: the candidate must have n_consec consecutive significant bins; its score
                is the mean of the top n_consec R^2 values across timebins. Fixed fit: the bins are
                the fixed ones, and the score is the mean of the top n_consec R^2 values within them.
                
                Parameters
                ----------
                lrs : sequence of float
                    Learning rate(s) for this candidate.
                value_type : str
                    Neuron type (key into REGRESSOR_SUPERSET_DICT).
                reg_out : tuple
                    (fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls) from _timebin_lin_reg or
                    _lr_timebin_lin_reg.
                """
                fit_fpvals, reg_pvals, betas, rsqrs, _ = reg_out
                if fixed is None:
                    is_signif, bins = utils.find_sig_bins(fit_fpvals, reg_pvals,
                                                          encoding_alpha_thresh, n_consec)
                    if not is_signif:
                        return
                    rsqr = utils.mean_of_top_n_of_arr(rsqrs[bins], n_consec)
                else:
                    bins = fixed[1]
                    rsqr = utils.mean_of_top_n_of_arr(rsqrs[bins], n_consec)
                if rsqr > best['rsqr']:
                    best.update(type=value_type, bins=bins, lrs=list(lrs), betas=betas[bins], rsqr=rsqr)
                return

            ## Grid search
            for combo in itertools.product(lr_grid, repeat=n_lrs):
                lrs = tuple(np.round(combo, decimals=2).astype(float))  # floating point safety
                behavior_df = lr_data[lrs if is_dual else lrs[0]]
                for value_type, regressors in types.items():
                    consider(lrs, value_type,
                             _timebin_lin_reg(psth, behavior_df[regressors].iloc[trials],
                                              value_type, normalize_across_trials))
            if best['type'] == 'None':
                return best

            ## Refine with optimizer (neuron type unchanged)
            nt = best['type']
            regressors = REGRESSOR_SUPERSET_DICT[nt]
            reg = lambda x: _lr_timebin_lin_reg(list(x), Behavior, psth, trials, regressors, nt,
                                                value_model, normalize_across_trials)
            if fixed is None: #free fit
                nll = lambda x: -_best_ll_lr_timebin_lin_reg(x, Behavior, psth, trials, regressors, nt,
                                                             value_model, normalize_across_trials, n_consec)
            else: #enforced timebins
                nll = lambda x: -utils.mean_of_top_n_of_arr(reg(x)[4][fixed[1]], n_consec)  # [4] returns LL, and fixed[1] makes it summed over the fixed bins
            x = sp.optimize.minimize(nll, best['lrs'], bounds=[(0.01, 1)] * n_lrs,
                                     method='Nelder-Mead', tol=1e-4).x
            consider(x, nt, reg(x))  # keep only if it beats the grid
            return best


        ## Actually run
        rows, fixed_fits = [], {}
        for subsess in SUBSESSIONS:
            trials = get_trials(behavior_df_orig, subsess)
            if len(trials) <= 1:
                print(f'No trials for {subsess}. Skipping!')
                continue
            print(subsess)

            for i, (unit, psths) in enumerate(psth_dict.items()):
                start = time.time()
                assert psths.shape == (len(behavior_df_orig), N_TIMEBINS)
                if normalize_within_trials:
                    psths = sp.stats.zscore(psths, axis=1)
                psth = psths[trials, :]

                if subsess == SUBSESSIONS[0]: #all trials
                    best = fit(psth, trials)
                    fixed_fits[unit] = (best['type'], best['bins'])
                elif fixed_fits.get(unit, ('None',))[0] != 'None': #'stable block' or 'volatile block', unit found to be encoding in 'all trials'
                    best = fit(psth, trials, fixed=fixed_fits[unit])
                else:
                    best = empty_fit()  #'stable block' or 'volatile block', but found not encoding in 'all trials'

                rows.append({'Unit': unit, 'Subsession': subsess, 'Neuron Type': best['type'],
                             **dict(zip(lr_cols, best['lrs'])),
                             'Timebin Indices': best['bins'], 'Beta Coefs': best['betas'],
                             'R-Squared': best['rsqr']})
                utils.get_time_left(start, i, len(psth_dict))

        Behavior.behavior_df = behavior_df_orig  # restore original behavior
        return pd.DataFrame(rows)  # learning_rate_df.    rows: units x subsessions


class LearningRate_Analysis:
    
    def __init__(self,file_name,do_stable_first_only=False,do_volatile_first_only=False):
        
        self.fig_folder = 'LearningRates'
        self.file_name = file_name
       
        self.lr_dfs = []
        for s,session in enumerate(SESSIONS):
            
            #to test stab->vol vs vol->stab
            is_stable_block, is_volatile_block = get_block_info(session)
            if do_volatile_first_only:
                if is_stable_block[0]==1 and is_volatile_block[0]==0:
                    continue #skip stab first
            if do_stable_first_only:
                if is_stable_block[0]==0 and is_volatile_block[0]==1:
                    continue #skip vol first
            
            # Load learning rate for each sess
            learning_rate_df = utils.load_csv(file_name,session,DATA_FOLDER)
            self.lr_dfs.append(learning_rate_df)
       
        self.allsess_lr_df = utils.merge_sessions_df(self.lr_dfs)
        utils.save_csv(self.allsess_lr_df,file_name,'',DATA_FOLDER)

        
        if do_stable_first_only:
            suptitle = 'Stable to Volatile Sessions'
        elif do_volatile_first_only:
            suptitle = 'Volatile to Stable Sessions'
        else:
            suptitle = 'All Sessions'
            
        # Plot
        # self.plot_learning_rate_dual_violins(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_learning_rate_dual_hists_new(self.allsess_lr_df,suptitle,self.fig_folder)
        # self.plot_learning_rate_single_hists_new(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_winbias_violins(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_learning_rate_scatter_1(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_learning_rate_scatter_2(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_learning_rate_scatter_all_combined(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        # self.plot_winbias_hist(self.allsess_lr_df,self.allsess_nt_df,suptitle,self.fig_folder)
        
        # self.new_scatter_hists(self.allsess_lr_df)
        
        self.plot_learning_rate_hist_neuron_type(file_name,self.allsess_lr_df,'Qchosen',f'{file_name}\nQchosen - {suptitle}',self.fig_folder)
        self.plot_learning_rate_hist_neuron_type(file_name,self.allsess_lr_df,'Q1',f'{file_name}\nQ1 - {suptitle}',self.fig_folder)
        self.plot_learning_rate_hist_neuron_type(file_name,self.allsess_lr_df,'Q2',f'{file_name}\nQ2 - {suptitle}',self.fig_folder)
        
        # self.plot_lr_vs_rsqr(self.allsess_lr_df,suptitle)
        return
    
    
    @staticmethod
    def compare_rsqr(files,names):
        

        
        means, sems = {}, {}
        for file,name in zip(files,names):
            df = utils.load_csv(file,'',DATA_FOLDER)
            df = df.dropna(subset=['Neuron Type'])   # drop units with no fit (R² = 0)
            g = df.groupby('Subsession')['R-Squared']
            means[name] = g.mean()[SUBSESSIONS]
            sems[name] = g.sem()[SUBSESSIONS]
        
        means = pd.DataFrame(means)
        sems = pd.DataFrame(sems)
        means.index = sems.index = SUBSESSIONS
        
        means.plot.bar(yerr=sems, capsize=4, rot=0)
        plt.ylabel('Mean R²')
        plt.tight_layout()
        plt.show()
        return
    
    
    def new_scatter_hists(self,learning_rate_df):
        
        condition = 'all trials'   # 'stable block', 'volatile block', or 'all trials'
        
        for area in AREAS:
            
            area_df = utils.area_parser(learning_rate_df,area)
            df = area_df.dropna(subset=['Neuron Type'])
            df = df[df['Subsession'] == condition]
            neg, pos, r2 = df['Neg Learning Rate'], df['Pos Learning Rate'], df['R-Squared']
            
            fig = plt.figure(figsize=(7, 7))
            gs = fig.add_gridspec(2, 3, width_ratios=[4, 1, 0.2], height_ratios=[1, 4],
                                  hspace=0.05, wspace=0.1)
            ax = fig.add_subplot(gs[1, 0])
            ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
            ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
            cax = fig.add_subplot(gs[1, 2])
            
            sc = ax.scatter(neg, pos, c=r2, cmap='inferno', edgecolor='k', s=50)
            ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xlabel='Negative learning rate', ylabel='Positive learning rate')
            
            bins = np.linspace(0, 1, 21)
            ax_top.hist(neg, bins=bins, color='gray', edgecolor='k')
            ax_right.hist(pos, bins=bins, color='gray', edgecolor='k', orientation='horizontal')
            ax_top.tick_params(labelbottom=False)
            ax_right.tick_params(labelleft=False)
            ax_top.set_ylabel('Num Neurons')
            ax_right.set_xlabel('Num Neurons')
            
            fig.colorbar(sc, cax=cax, label='R²')
            fig.suptitle(condition + '\n' + area)
            plt.show()
        
        return
    
    
    

    @staticmethod
    def plot_learning_rate_hist_neuron_type(file_name, learning_rate_df, neuron_type, suptitle, fig_folder):
        
        # areas = AREAS + ['all areas']
        areas = AREAS
        # cols = ['Learning Rate for Qchosen']
    
        for i, area in enumerate(areas):
    
            # area_neuron_type_df = utils.area_parser(neuron_type_df, area)
            area_learning_rate_df = utils.area_parser(learning_rate_df, area)
    
            print(area)
            if area_learning_rate_df.empty:
                print('skipped!')
                continue
    
            #get all neurons which encode specified neuron_type
            area_type_learning_rate_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains(neuron_type)]

            if 'dual' in file_name:

                                                                                                #all trials
                fig,axs=plt.subplots(1,2,layout='constrained')
                
                for i,pos_neg in enumerate(['Pos','Neg']):
                    
                    # Get stable and volatile lrs
                    alltr_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'all trials']
                    alltrs = pd.to_numeric(alltr_learning_rate_df[f'{pos_neg} Learning Rate'].values)
                    #hists
                    ax=axs[i]
                    ax.hist(alltrs,label=f'all trials, n={len(alltrs)}',bins=20,range=(0,1),alpha=0.5,color='tab:green')
                    #mean markers
                    y_max1 = np.max(np.histogram(alltrs,bins=20,range=(0,1))[0])
                    y_max = np.max(y_max1)
                    ax.plot(np.mean(alltrs),y_max,marker='v',color='tab:green')
                    #plot details
                    ax.set_title(f'{pos_neg} LR Hist')
                    ax.set_ylabel('Number of neurons')
                    ax.set_xlabel('Learning Rate')
                    ax.legend()
                    fig.suptitle(suptitle + f'\n{area}')
                
                
                #stable vs volatile overlay
                fig,axs=plt.subplots(1,2,layout='constrained')
                
                for i,pos_neg in enumerate(['Pos','Neg']):
                    
                    # Get stable and volatile lrs
                    stab_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'stable block']
                    vol_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'volatile block']
                    stabs = pd.to_numeric(stab_learning_rate_df[f'{pos_neg} Learning Rate'].values)
                    vols = pd.to_numeric(vol_learning_rate_df[f'{pos_neg} Learning Rate'].values)
                    
                    #stats
                    res = sp.stats.ttest_ind(stabs, vols, equal_var=True)
                    #hists
                    ax=axs[i]
                    ax.hist(vols,label=f'volatile, n={len(vols)}',bins=20,range=(0,1),alpha=0.5,color='tab:blue')
                    ax.hist(stabs,label=f'stable, n={len(stabs)}',bins=20,range=(0,1),alpha=0.5,color='tab:orange')
                    #mean markers
                    y_max1 = np.max(np.histogram(vols,bins=20,range=(0,1))[0])
                    y_max2 = np.max(np.histogram(stabs,bins=20,range=(0,1))[0])
                    y_max = np.max([y_max1,y_max2])
                    ax.plot(np.mean(vols),y_max,marker='v',color='tab:blue')
                    ax.plot(np.mean(stabs),y_max,marker='v',color='tab:orange')
                    #plot details
                    ax.set_title(f'{pos_neg} LR Hist\np={res.pvalue:.4f}')
                    ax.set_ylabel('Number of neurons')
                    ax.set_xlabel('Learning Rate')
                    ax.legend()
                    fig.suptitle(suptitle + f'\n{area}')
                    
                    
                    
            if 'dual' not in file_name:
                
                #all trials
                fig,ax=plt.subplots(layout='constrained')
                    
                # Get stable and volatile lrs
                alltr_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'all trials']
                alltrs = pd.to_numeric(alltr_learning_rate_df['Learning Rate'].values)
                # alltrs = pd.to_numeric(alltr_learning_rate_df['Learning Rate'].str.removeprefix('[').str.removesuffix(']').values)
                #hists
                ax.hist(alltrs,label=f'all trials, n={len(alltrs)}',bins=20,range=(0,1),alpha=0.5,color='tab:green')
                #mean markers
                y_max1 = np.max(np.histogram(alltrs,bins=20,range=(0,1))[0])
                y_max = np.max(y_max1)
                ax.plot(np.mean(alltrs),y_max,marker='v',color='tab:green')
                #plot details
                ax.set_title('LR Hist')
                ax.set_ylabel('Number of neurons')
                ax.set_xlabel('Learning Rate')
                ax.legend()
                fig.suptitle(suptitle + f'\n{area}')
                
                
                #stable vs volatile overlay
                fig,ax=plt.subplots(layout='constrained')
                    
                # Get stable and volatile lrs
                stab_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'stable block']
                vol_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'volatile block']
                stabs = pd.to_numeric(stab_learning_rate_df['Learning Rate'].values)
                vols = pd.to_numeric(vol_learning_rate_df['Learning Rate'].values)
                # stabs = pd.to_numeric(stab_learning_rate_df['Learning Rate'].str.removeprefix('[').str.removesuffix(']').values)
                # vols = pd.to_numeric(vol_learning_rate_df['Learning Rate'].str.removeprefix('[').str.removesuffix(']').values)
                
                #stats
                res = sp.stats.ttest_ind(stabs, vols, equal_var=True)
                #hists
                ax.hist(vols,label=f'volatile, n={len(vols)}',bins=20,range=(0,1),alpha=0.5,color='tab:blue')
                ax.hist(stabs,label=f'stable, n={len(stabs)}',bins=20,range=(0,1),alpha=0.5,color='tab:orange')
                #mean markers
                y_max1 = np.max(np.histogram(vols,bins=20,range=(0,1))[0])
                y_max2 = np.max(np.histogram(stabs,bins=20,range=(0,1))[0])
                y_max = np.max([y_max1,y_max2])
                ax.plot(np.mean(vols),y_max,marker='v',color='tab:blue')
                ax.plot(np.mean(stabs),y_max,marker='v',color='tab:orange')
                #plot details
                ax.set_title(f'LR Hist\np={res.pvalue:.4f}')
                ax.set_ylabel('Number of neurons')
                ax.set_xlabel('Learning Rate')
                ax.legend()
                fig.suptitle(suptitle + f'\n{area}')
                
        return  
 
    @staticmethod    
    def run_scatter_plot_tuning_curves(DATA,session_to_plot,file_name):
        
        for s, session, Spikes, Behav, LFP in DATA.items():

            #choose which session to do (optional)
            if session_to_plot:
                cond = session == session_to_plot
            else:
                cond = True
            
            if cond:
                start = time.time()
                print(session)
                
                learning_rate_df = utils.load_csv(file_name,session,DATA_FOLDER)
                
                print('data loaded')
                
                LearningRate_Analysis.plot_scatter_tuning_curves_value(Spikes.fr_df,Behav.behavior_df,learning_rate_df)
                
                utils.get_time_left(start,s,len(SESSIONS))        
            
        return


    @staticmethod    
    def plot_scatter_tuning_curves_value(fr_df,behavior_df,learning_rate_df):
        assert len(fr_df) == len(behavior_df)
        
        # units = list(fr_df.keys())
        # units = utils.get_unique_units(learning_rate_df["Unit"], SUBSESSIONS)
        subsession = 'all trials'
        
        #only plot neurons that were found to encode during specified subsession
        units = learning_rate_df["Unit"].loc[learning_rate_df["Unit"].str.endswith(subsession)]
        units = units.str.removesuffix(f' - {subsession}')
        
        if len(units) < 1:
            return None #skip whole thing if there aren't any units for this session
        
        for i,unit in enumerate(units): #loop thru all units of session
        
            neuron_type = str(utils.get_unit_data(learning_rate_df,f'{unit} - {subsession}','Neuron Type'))
            # print(unit)
            # print(neuron_type)
            
            if 'Q' not in neuron_type: #only do for value neurons
                continue
            
            if 'Unit A' in unit: #exclude vmPFC
                continue
            
            #get values relevant to neuron type
            values = behavior_df[neuron_type]
            
            exclude = 0.05
            excl_top = 1-exclude
            include = (values>exclude) & (values<excl_top)
            
            x = values.iloc[include]
            y = fr_df[unit].iloc[include]
            
            #find the trials corresponding to value bins, then get values and frs of those trials
            value_bins = np.linspace(0, 1, 6)
            binned_value_avg = np.zeros(len(value_bins)-1)
            binned_value_sem = np.zeros_like(binned_value_avg)
            binned_fr_avg = np.zeros_like(binned_value_avg)
            binned_fr_sem = np.zeros_like(binned_value_avg)
            for j, (bot, top) in enumerate(zip(value_bins[:-1], value_bins[1:])):
                trials = np.nonzero((x>bot)&(x<top))[0]
                binned_value_avg[j], binned_value_sem[j] = utils.get_avg_sem(x.iloc[trials],axis=0)
                binned_fr_avg[j], binned_fr_sem[j] = utils.get_avg_sem(y.iloc[trials],axis=0)
            
            #plotit
            fig,ax = plt.subplots(layout="constrained")
            ax.errorbar(binned_value_avg, binned_fr_avg, xerr=binned_value_sem, yerr=binned_fr_sem,color='k')
    
            ax.scatter(x,y,alpha=0.05,color='k')
            ax.plot(np.unique(x), np.poly1d(np.polyfit(x, y, 1))(np.unique(x)),'-',color='red')
            r,pval = sp.stats.pearsonr(x,y)
            ax.set_xlabel(neuron_type)
            ax.set_ylabel('Z-scored FR')
            ax.set_title(f'Value encoding tuning curve. Outer {exclude} excluded.\nRSqr={r**2}')
            ax.set_ylim([-1,1])
            
            fig.suptitle(f'{unit}\n{neuron_type} encoding unit')
            plt.show()
        
        
        return    
    
    @staticmethod
    def rainbow_temporal_encoding_plots(DATA, unit, regressor, learning_rates=None, value_model=VALUE_MODEL, alpha=0.05, n_consec=3, 
                                        n_value_bins=6, normalize_across_trials=True, normalize_within_trials=False):
        """Rainbow plot for one unit.
    
        Top: trial-averaged PSTHs, split into bins by the value of `regressor`.
        Bottom: OLS beta for `regressor` at each time bin (all regressors fit jointly),
                red = p<=alpha, blue = p<0.1, grey = n.s.
    
        unit      : unit label, e.g. 'Unit C-1-03 braz20260911_03_te2608_u1'
        regressor : column of the session's behavior_df to plot
        n_value_bins : number of regressor-value groups (rainbow lines)
        """
    
        # Load session data from the unit label
        session = unit.split()[-1].rsplit('_', 1)[0]  # "Unit C-1-03 braz20260911_03_te2608_u1" -> 'braz20260911_03_te2608'
        Spikes, Behav, LFP = DATA.get(SESSIONS.index(session), session)
        psths = Spikes.psth_dict[unit]
        behavior_df_orig = Behav.behavior_df.copy()
        assert psths.shape == (len(behavior_df_orig), N_TIMEBINS)
        
        #normalize as specified
        if normalize_within_trials:
            psths = sp.stats.zscore(psths,axis=1)
        if normalize_across_trials:
            psths = sp.stats.zscore(psths,axis=0)
        
        # Get the set of regressors that goes with the specified regressor
        try:
            regs = REGRESSOR_SUPERSET_DICT[regressor]
        except KeyError:
            regs = ALL_REGRESSORS
    
        # If learning rates are specified, do regressions based on values computed with those learning rates
        if learning_rates:
            fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = \
                _lr_timebin_lin_reg(learning_rates,Behav,psths,np.arange(len(behavior_df_orig)),
                                    regs,regressor,value_model,normalize_across_trials)
                
            Behav.get_behavior(Q_learning=True,learning_rates=learning_rates,value_model=value_model)
            values = Behav.behavior_df[regressor].to_numpy()
                
        # If learning rates aren't specified, do regression using behavioral learning rate
        else:
            fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = \
                _timebin_lin_reg(psths,behavior_df_orig[regs],regressor,normalize_across_trials)
            values = behavior_df_orig[regressor].to_numpy()
            
        
        # Find if and which bins significantly encode the regressor
        is_sig, sig_bins = utils.find_sig_bins(reg_pvals, fit_fpvals, alpha, n_consec)
    
        # Bin trials by regressor value (equal-width, non-overlapping bins)
        
        edges = np.linspace(values.min(), values.max(), n_value_bins + 1)
        value_bin_idx = np.digitize(values, edges[1:-1])  # 0 .. n_value_bins-1
        centers = (edges[:-1] + edges[1:]) / 2
        cmap = plt.cm.jet
        norm = Normalize(edges[0], edges[-1])
    
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, height_ratios=[2, 1], layout="constrained")
    
        # Top: PSTH per value bin
        for j in range(n_value_bins):
            in_bin = value_bin_idx == j
            if not in_bin.any():
                continue
            avg, sem = utils.get_avg_sem(psths[in_bin], axis=0)
            color = cmap(norm(centers[j]))
            ax1.plot(T_VECTOR, avg, color=color)
            ax1.fill_between(T_VECTOR, avg - sem, avg + sem, color=color, alpha=0.1)
        ax1.set_ylabel('FR')
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                     ax=ax1, location='top', label=regressor)
    
        # Bottom: beta over time, colored by significance
        colors = np.where(reg_pvals <= alpha, 'red', np.where(reg_pvals < 0.1, 'blue', 'grey'))
        ax2.scatter(T_VECTOR, beta_coefs, c=colors)
        ax2.axhline(0, color='k')
        ax2.set_ylabel('Beta coeff')
        ax2.set_xlabel('Time (s)')
    
        fig.suptitle(unit)
        plt.show()
        
        Behav.behavior_df = behavior_df_orig   # restore original behavior
        return fig, is_sig, sig_bins

    

 
    
#### Run



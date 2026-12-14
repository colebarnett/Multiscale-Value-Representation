# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 13:31:09 2026

@author: coleb
"""
#### Libraries, Paths, and Imports
import os
import re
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
import seaborn as sns
# import matplotlib_venn
# import statsmodels.api as sm
# import statsmodels.formula.api as sm_api
# import matplotlib.lines as mlines
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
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

#### Main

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
    def get_learning_rates(psth_dict,Behavior,lr_grid_behav_dict,
                           value_model='DualBaselineSide',
                           do_even_num_trials=True,
                           normalize_within_trials=False,
                           normalize_across_trials=True,
                           encoding_alpha_thresh=0.005, #significance threshold for each timebin
                           n_consec=3, #num of consecutive significant time bins needed to be determined as encoding):     
                           ):
        
        ## Define functions that will be used here
        def _timebin_lin_reg(psth,behav_df,value_type):
            # regress fr against the given behavior calculated for this learning rate and set of regressors
            # do this for each timebin
            
            fits = [utils.linear_encoding_regression(psth[:,k],behav_df,normalize_across_trials) for k in range(N_TIMEBINS)]
            
            fit_fpvals = np.array([f.f_pvalue for f in fits])
            reg_pvals = np.array([f.pvalues[value_type] for f in fits])
            beta_coefs = np.array([f.params[value_type] for f in fits])
            rsqrs = np.array([f.rsquared for f in fits])
            lls = np.array([f.llf for f in fits])
            
            return fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls
        
        def _lr_timebin_lin_reg(learning_rates,Behavior,psth_subsess,trials,regressors,neuron_type):
            # Do _timebin_lin_reg() but for any given learning rate(s)
            
            #get behav with any lrs for the current subsess
            Behavior.get_behavior(Q_learning=True,learning_rates=learning_rates,value_model=value_model)
            behav_subsess = Behavior.behavior_df[regressors].iloc[trials]
            
            # regress fr against the behavior calculated for this learning rate and set of regressors
            # do this for each timebin
            fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _timebin_lin_reg(psth_subsess,behav_subsess,neuron_type)
            
            return fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls
        
        def _best_ll_lr_timebin_lin_reg(learning_rates,Behavior,psth,trials,regressors,neuron_type):
            # Do _lr_timebin_lin_reg() and return the avg of the best N log likelihoods, where N=ENCODING_NCONSEC
            
            _, _, _, _, lls = _lr_timebin_lin_reg(learning_rates,Behavior,psth,trials,regressors,neuron_type)

            return utils.mean_of_top_n_of_arr(lls,n_consec)
        
        
        
        # Value regressors at the behaviorally fit learning rates (used for the encoding filter)
        Behavior.get_behavior(Q_learning=True,value_model=value_model)
        behavior_df_orig = Behavior.behavior_df.copy() 
        behav_alpha = Behavior.Q_learning_params['alpha'] # read now, before the optimizer changes Behavior
        behavioral_lrs = [behav_alpha, behav_alpha] if 'Dual' in value_model else [behav_alpha]
    
        units = psth_dict.keys()
        print(f'{len(units)} neurons')
        
        #this is an array of lrs to test
        learning_rate_grid = lr_grid_behav_dict[value_model]['learning rate grid'] 
        
        df_rows_learning_rates = [] #to save out info in a df
        for stable_or_volatile in SUBSESSIONS:        
            
            if do_even_num_trials:
                trials = utils.get_trials_even_num(behavior_df_orig,stable_or_volatile)
            else:
                trials = utils.get_trials(behavior_df_orig,stable_or_volatile)
        
            if not len(trials) > 1: #if no trials for current subsession
                print(f'No trials for {stable_or_volatile}. Skipping!')    
                continue
            else:
                print(stable_or_volatile)
        
            # Get FR for each neuron
            for i,unit in enumerate(units):
                
                start = time.time()
                
                #get psths for unit
                psths = psth_dict[unit] #shape = n_trials x n_timebins
                assert psths.shape == (len(behavior_df_orig), N_TIMEBINS)
                
                #normalize if specified
                if normalize_within_trials:
                    psths = sp.stats.zscore(psths,axis=1)
                    
                #get trials for subsession
                psth_subsess = psths[trials,:] #psths for all subsession trials
                
                ## Encoding filter: test each regressor set at the behavioral learning rates
                ## Only regressor sets that pass are carried into the grid search; if none pass, 
                ## the grid search does no regressions and the optimizer is skipped (neuron_type stays 'None')
                ## The best passing fit seeds the search, so grid/optimizer LRs must beat the behavioral LRs
                best_rsqr = 0.
                best_learning_rates = ['None','None'] if 'Dual' in value_model else ['None']
                neuron_type = 'None'
                betas = 'None'
                bin_idxs = 'None'
                passing_regressors = {}
                for value_type,regressors in REGRESSOR_SUPERSET_DICT.items():
                    behav_subsess = behavior_df_orig[regressors].iloc[trials]
                    fit_fpvals, reg_pvals, beta_coefs, rsqrs, _ = _timebin_lin_reg(psth_subsess,behav_subsess,value_type)
                    is_signif, signif_bin_idxs = utils.find_sig_bins(fit_fpvals, reg_pvals, encoding_alpha_thresh, n_consec)
                    if is_signif:
                        passing_regressors[value_type] = regressors
                        
                        #avg of best rsqrs only, same scoring as the grid search
                        avg_rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec)
                        if avg_rsqr > best_rsqr:
                            best_rsqr = avg_rsqr
                            best_learning_rates = list(behavioral_lrs)
                            neuron_type = value_type
                            betas = beta_coefs[signif_bin_idxs]
                            bin_idxs = signif_bin_idxs
                passed_filter = len(passing_regressors) > 0
                
                ## Dual LR Case
                if 'Dual' in value_model: 
                
                    ## Do regression for all learning rate combos
                    ## Keep regressor set and learning rate(s) that fit best (starting from the behavioral-LR seed)
                
                    ##Grid search
                    for pos_alpha in learning_rate_grid:
                        for neg_alpha in learning_rate_grid:
                            
                            pos_alpha, neg_alpha = np.round([pos_alpha,neg_alpha],decimals=2).astype(float) # to help with floating point errors
                            behavior_df = lr_grid_behav_dict[value_model]['data'][(pos_alpha, neg_alpha)]
                            
                            # get set of regressors 
                            for value_type,regressors in passing_regressors.items():
                                
                                behav_subsess = behavior_df[regressors].iloc[trials]       
                                
                                # regress fr against the behavior calculated for this learning rate and set of regressors
                                # do this for each timebin
                                fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _timebin_lin_reg(psth_subsess,behav_subsess,value_type)
                                
                                # only consider if regression and value regressor are both significant
                                is_signif,signif_bin_idxs = utils.find_sig_bins(fit_fpvals, reg_pvals, encoding_alpha_thresh, n_consec)
                                if is_signif: 
                                    
                                    #avg of best rsqrs only. So as to not punish if more bins are signif but with lower rsqr
                                    avg_rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec) 
                                    
                                    # take lr and value type if it yields the best rsqr so far, otherwise continue on
                                    if avg_rsqr > best_rsqr:
                                        best_rsqr = avg_rsqr
                                        best_learning_rates = [pos_alpha,neg_alpha]
                                        neuron_type = value_type
                                        betas = beta_coefs[signif_bin_idxs]
                                        bin_idxs = signif_bin_idxs
    
                
                    ## Refine grid search using optimizer
                    if neuron_type != 'None':
                        regressors = REGRESSOR_SUPERSET_DICT[neuron_type]
                        
                        nll = lambda *args: -1*_best_ll_lr_timebin_lin_reg(*args)
                        x0 = best_learning_rates  # [pos_alpha, neg_alpha]
                        result_A = sp.optimize.minimize(nll, x0, 
                        		   args=(Behavior,psth_subsess,trials,regressors,neuron_type),
                        		   bounds=[(0.01,1), (0.01,1)],
                        		   method='Nelder-Mead',
                                   tol=1e-4)
                        [pos_alpha,neg_alpha] = result_A["x"]
                        
                        ## Redo timebin regs with optimized lrs to see if it is actually better
                        fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _lr_timebin_lin_reg([pos_alpha, neg_alpha], Behavior, psth_subsess, trials, regressors, neuron_type)
                        
                        # only consider if regression and value regressor are both significant
                        is_signif,signif_bin_idxs = utils.find_sig_bins(fit_fpvals, reg_pvals, encoding_alpha_thresh, n_consec)
                        if is_signif: 
                            
                            #avg of best rsqrs only. So as to not punish if more bins are signif but with lower rsqr
                            avg_rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec) 
                            
                            # take lr and value type if it yields the best rsqr so far
                            if avg_rsqr > best_rsqr:
                                best_rsqr = avg_rsqr
                                best_learning_rates = [pos_alpha,neg_alpha]
                                # neuron_type = value_type # this isnt changed by the optimizer
                                betas = beta_coefs[signif_bin_idxs]
                                bin_idxs = signif_bin_idxs
                            
                    
                    #save out info for unit
                    lr_row_dict = {'Unit': unit,
                                   'Subsession': stable_or_volatile,
                                   'Neuron Type': neuron_type,
                                   'Passed Filter': passed_filter,
                                   'Pos Learning Rate': best_learning_rates[0],
                                   'Neg Learning Rate': best_learning_rates[1],
                                   'Timebin Indices': bin_idxs,
                                   'Beta Coefs': betas,
                                   'R-Squared': best_rsqr}
                    df_rows_learning_rates.append(lr_row_dict)
                    
                    
                    
                ## Single LR Case    
                if 'Dual' not in value_model:
                    
                    ## Do regression for all learning rate combos
                    ## Keep regressor set and learning rate(s) that fit best (starting from the behavioral-LR seed)
                
                    ##Grid search
                    for alpha in learning_rate_grid:
                            
                        alpha = np.round(alpha,decimals=2).astype(float) # to help with floating point errors
                        behavior_df = lr_grid_behav_dict[value_model]['data'][(alpha)]
                        
                        # get set of regressors 
                        for value_type,regressors in passing_regressors.items():
                            
                            behav_subsess = behavior_df[regressors].iloc[trials]       
                            
                            # regress fr against the behavior calculated for this learning rate and set of regressors
                            # do this for each timebin
                            fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _timebin_lin_reg(psth_subsess,behav_subsess,value_type)
                            
                            # only consider if regression and value regressor are both significant
                            is_signif,signif_bin_idxs = utils.find_sig_bins(fit_fpvals, reg_pvals, encoding_alpha_thresh, n_consec)
                            if is_signif: 
                                
                                #avg of best rsqrs only. So as to not punish if more bins are signif but with lower rsqr
                                avg_rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec) 
                                
                                # take lr and value type if it yields the best rsqr so far, otherwise continue on
                                if avg_rsqr > best_rsqr:
                                    best_rsqr = avg_rsqr
                                    best_learning_rates = [alpha]
                                    neuron_type = value_type
                                    betas = beta_coefs[signif_bin_idxs]
                                    bin_idxs = signif_bin_idxs
    
                
                    ## Refine grid search using optimizer
                    if neuron_type != 'None':
                        regressors = REGRESSOR_SUPERSET_DICT[neuron_type]
                        
                        nll = lambda *args: -1*_best_ll_lr_timebin_lin_reg(*args)
                        x0 = best_learning_rates  # [alpha]
                        result_A = sp.optimize.minimize(nll, x0, 
                        		   args=(Behavior,psth_subsess,trials,regressors,neuron_type),
                        		   bounds=[(0.01,1)],
                        		   method='Nelder-Mead',
                                   tol=1e-4)
                        [alpha] = result_A["x"]
                        
                        ## Redo timebin regs with optimized lrs to see if it is actually better
                        fit_fpvals, reg_pvals, beta_coefs, rsqrs, lls = _lr_timebin_lin_reg([alpha], Behavior, psth_subsess, trials, regressors, neuron_type)
                        
                        # only consider if regression and value regressor are both significant
                        is_signif,signif_bin_idxs = utils.find_sig_bins(fit_fpvals, reg_pvals, encoding_alpha_thresh, n_consec)
                        if is_signif: 
                            
                            #avg of best rsqrs only. So as to not punish if more bins are signif but with lower rsqr
                            avg_rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec) 
                            
                            # take lr and value type if it yields the best rsqr so far
                            if avg_rsqr > best_rsqr:
                                best_rsqr = avg_rsqr
                                best_learning_rates = [alpha]
                                # neuron_type = value_type # this isnt changed by the optimizer
                                betas = beta_coefs[signif_bin_idxs]
                                bin_idxs = signif_bin_idxs
                            
                    
                    #save out info for unit
                    lr_row_dict = {'Unit': unit,
                                   'Subsession': stable_or_volatile,
                                   'Neuron Type': neuron_type,
                                   'Passed Filter': passed_filter,
                                   'Learning Rate': best_learning_rates[0],
                                   'Timebin Indices': bin_idxs,
                                   'Beta Coefs': betas,
                                   'R-Squared': best_rsqr}
                    df_rows_learning_rates.append(lr_row_dict)
                
                utils.get_time_left(start,i,len(units))
                                
        learning_rate_df = pd.DataFrame(df_rows_learning_rates) #rows: units x subsessions
        # utils.save_csv(learning_rate_df,'LR',"debug",DATA_FOLDER)

        return learning_rate_df


class LearningRate_Analysis:
    
    def __init__(self,file_name,do_stable_first_only=False,do_volatile_first_only=False,neuron_types=['Qoffer','Qchosen']):
        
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
            self.suptitle = 'Stable to Volatile Sessions'
        elif do_volatile_first_only:
            self.suptitle = 'Volatile to Stable Sessions'
        else:
            self.suptitle = 'All Sessions'
            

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
    
    @staticmethod
    def plot_rsquared_violins(df, group_by="subsession", ax=None):
        """Violin plots of log10(R-squared) grouped by 'subsession', 'neuron_type', or 'area'."""
        df = df.copy()
        if group_by == "subsession":
            col = "Subsession"
        elif group_by == "neuron_type":
            col = "Neuron Type"
        elif group_by == "area":
            col = "Area"
            df[col] = df["Unit"].str.extract(r"^Unit ([CD])", expand=False)
        else:
            raise ValueError("group_by must be 'subsession', 'neuron_type', or 'area'")
    
        df = df.dropna(subset=[col, "R-Squared"])
        df = df[df["R-Squared"] > 0]  # log10 undefined for zeros
        labels = sorted(df[col].unique())
        data = [np.log10(df.loc[df[col] == g, "R-Squared"].values) for g in labels]
    
        if ax is None:
            _, ax = plt.subplots(figsize=(1.8 * len(labels) + 2, 4))
    
        positions = np.arange(1, len(labels) + 1)
        ax.violinplot(data, positions=positions, showmedians=True)
        for x, vals in zip(positions, data):
            ax.scatter(x + np.random.uniform(-0.08, 0.08, len(vals)), vals, s=10, color="k", alpha=0.6)
    
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{g}\n(n={len(v)})" for g, v in zip(labels, data)])
        ax.set_xlabel(col)
        ax.set_ylabel("R-squared")
        ax.set_title(f'R-Sqr or Learning Rate fits, grouped by {group_by}')
    
        # Axis is in log10 units; label ticks with the original decimal values
        ymin, ymax = ax.get_ylim()
        ticks = [m * 10.0**e for e in range(-4, 1) for m in (1, 2, 3, 4, 5)]
        ticks = [t for t in ticks if ymin <= np.log10(t) <= ymax]
        ax.yaxis.set_major_locator(ticker.FixedLocator(np.log10(ticks)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{10**y:.4g}"))
        return ax
    
    @staticmethod
    def plot_rsquared_3d(df, subsession="all trials"):
        """2x2 figure relating learning rate, # timebin indices, and R-squared:
        3D scatter, LR vs # timebins colored by R-squared, R-squared vs LR, R-squared vs # timebins."""
        df = df.copy()
        if subsession is not None:
            df = df[df["Subsession"] == subsession]
        df["n_timebins"] = df["Timebin Indices"].map(
            lambda s: len(re.findall(r"-?\d+", s)) if isinstance(s, str) else np.nan)
        df = df.dropna(subset=["Learning Rate", "n_timebins", "R-Squared"])
        lr, nt, rsq = df["Learning Rate"], df["n_timebins"], df["R-Squared"]
    
        fig = plt.figure(figsize=(12, 10))
        ax3d = fig.add_subplot(2, 2, 1, projection="3d")
        ax_lr_nt, ax_rsq_lr, ax_rsq_nt = (fig.add_subplot(2, 2, k) for k in (2, 3, 4))
        color_kw = dict(c=rsq, cmap="viridis", s=40, edgecolor="k")
    
        # 1) 3D: learning rate, # timebins, R-squared
        ax3d.scatter(lr, nt, rsq, depthshade=False, **color_kw)
        ax3d.set_xlabel("Learning rate")
        ax3d.set_ylabel("# timebin indices")
        ax3d.set_zlabel("R-squared")
    
        # 2) Learning rate vs # timebins, colored by R-squared
        sc = ax_lr_nt.scatter(lr, nt, **color_kw)
        ax_lr_nt.set_xlabel("Learning rate")
        ax_lr_nt.set_ylabel("# timebin indices")
        fig.colorbar(sc, ax=ax_lr_nt, label="R-squared")
    
        # 3, 4) R-squared vs each variable, with Spearman correlation
        for ax, x, xlabel in [(ax_rsq_lr, lr, "Learning rate"), (ax_rsq_nt, nt, "# timebin indices")]:
            ax.scatter(x, rsq, s=30, color="k", alpha=0.7)
            rho, p = sp.stats.spearmanr(x, rsq)
            ax.set_title(f"Spearman \u03c1 = {rho:.2f}, p = {p:.3g}", fontsize=10)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("R-squared")
    
        fig.suptitle(f"{subsession or 'all subsessions'} (n = {len(df)})")
        fig.subplots_adjust(wspace=0.35, hspace=0.35)
        return fig
    
    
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
    
    
    

    def plot_learning_rate_hist_neuron_type(self,neuron_types):
        
        # areas = AREAS + ['all areas']
        areas = AREAS
        # cols = ['Learning Rate for Qchosen']
    
        for i, area in enumerate(areas):
    
            # area_neuron_type_df = utils.area_parser(neuron_type_df, area)
            area_learning_rate_df = utils.area_parser(self.allsess_lr_df, area)
    
            print(area)
            if area_learning_rate_df.empty:
                print('skipped!')
                continue
            
            for neuron_type in neuron_types:
    
                #get all neurons which encode specified neuron_type
                if neuron_type == 'Qoffer':
                    Q1_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q1')]
                    Q2_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q2')]
                    area_type_learning_rate_df = pd.concat([Q1_df,Q2_df])
                else:
                    area_type_learning_rate_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains(neuron_type)]
                        
                        
                assert 'dual' not in self.file_name
                    
                ##all trials
                fig,ax=plt.subplots(layout='constrained')
                    
                # Get all trials lrs
                alltr_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'all trials']
                alltrs = pd.to_numeric(alltr_learning_rate_df['Learning Rate'].values)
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
                fig.suptitle(self.suptitle + f'\n{area}, {neuron_type}')
            
                    
                # Get stable and volatile lrs
                stab_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'stable block']
                vol_learning_rate_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == 'volatile block']
                stabs = pd.to_numeric(stab_learning_rate_df['Learning Rate'].values)
                vols = pd.to_numeric(vol_learning_rate_df['Learning Rate'].values)
                
                # Pair stable and volatile lrs by unit ID (not row order)
                stab_by_unit = stab_learning_rate_df.drop_duplicates('Unit').set_index('Unit')['Learning Rate']
                vol_by_unit = vol_learning_rate_df.drop_duplicates('Unit').set_index('Unit')['Learning Rate']
                paired_lr_df = pd.concat([stab_by_unit.rename('stable'), vol_by_unit.rename('volatile')], axis=1, join='inner')
                paired_lr_df = paired_lr_df.apply(pd.to_numeric).dropna()
                paired_stabs = paired_lr_df['stable'].values
                paired_vols = paired_lr_df['volatile'].values
                assert set(stab_by_unit.index) == set(vol_by_unit.index),f'units missing from a block: {set(stab_by_unit.index) ^ set(vol_by_unit.index)}'
                
                #stats (paired by unit)
                res = sp.stats.ttest_rel(paired_stabs, paired_vols)
                
                ##stable vs volatile overlay
                fig,ax=plt.subplots(layout='constrained')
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
                fig.suptitle(self.suptitle + f'\n{area}, {neuron_type}')
                
                
                ##paired differences (volatile - stable)
                fig,ax=plt.subplots(layout='constrained')
                
                diffs = paired_vols - paired_stabs
                
                #hist
                counts, _, _ = ax.hist(diffs,label=f'diff, n={len(diffs)}',bins=40,range=(-1,1),alpha=0.5,color='tab:purple')
                #zero line and mean marker
                ax.axvline(0,color='k',linestyle='--',linewidth=1)
                ax.plot(np.mean(diffs),np.max(counts),marker='v',color='tab:purple')
                #plot details
                ax.set_title(f'Paired LR Difference\nmean={np.mean(diffs):.3f}, p={res.pvalue:.4f}')
                ax.set_ylabel('Number of neurons')
                ax.set_xlabel(r'$\Delta$ Learning Rate (volatile $-$ stable)')
                ax.legend()
                fig.suptitle(self.suptitle + f'\n{area}, {neuron_type}')
                   
        return   
    
    def plot_learning_rate_violins_neuron_type(self,neuron_types):
        
        areas = AREAS
        subsessions = ['all trials', 'stable block', 'volatile block']
        colors = ['tab:green', 'tab:orange', 'tab:blue']   # same colors as the LR hists
        group_gap = 1   # empty slot between area groups
        
        for neuron_type in neuron_types:
            
            fig,ax=plt.subplots(layout='constrained')
            group_centers = []
            
            for i, area in enumerate(areas):
                
                area_learning_rate_df = utils.area_parser(self.allsess_lr_df, area)
                
                #get all neurons which encode specified neuron_type (same as LR hists)
                if neuron_type == 'Qoffer':
                    Q1_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q1')]
                    Q2_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q2')]
                    area_type_learning_rate_df = pd.concat([Q1_df,Q2_df])
                    area_type_learning_rate_df = area_type_learning_rate_df.drop_duplicates(['Unit','Subsession'])
                else:
                    area_type_learning_rate_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains(neuron_type)]
                
                #x positions for this area's three violins
                positions = np.arange(len(subsessions)) + i*(len(subsessions)+group_gap)
                group_centers.append(positions.mean())
                
                for subsession, pos, color in zip(subsessions, positions, colors):
                    
                    sub_df = area_type_learning_rate_df[area_type_learning_rate_df['Subsession'] == subsession]
                    lrs = pd.to_numeric(sub_df['Learning Rate']).dropna().values
                    
                    #violinplot fails on fewer than 2 points, so leave the slot empty
                    if len(lrs) < 2:
                        continue
                    
                    parts = ax.violinplot(lrs, positions=[pos], widths=0.8, showmedians=True)
                    for body in parts['bodies']:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.5)
                    for key in ['cbars','cmins','cmaxes','cmedians']:
                        parts[key].set_color(color)
                    
                    #n below each violin
                    ax.text(pos, -0.08, f'n={len(lrs)}', ha='center', va='top', fontsize=8)
            
            #plot details
            ax.set_xticks(group_centers)
            ax.set_xticklabels(areas)
            ax.tick_params(axis='x', length=0, pad=18)   # leave room for the n labels
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel('Learning Rate')
            ax.spines[['top','right']].set_visible(False)
            handles = [Patch(facecolor=c, alpha=0.5, label=s) for s, c in zip(subsessions, colors)]
            ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(1,1))
            ax.set_title('LR Violins')
            fig.suptitle(self.suptitle + f'\n{neuron_type}')
        
        return 
    
    def plot_learning_rate_swarms_neuron_type(self,neuron_types):
        
        areas = AREAS
        subsessions = ['all trials', 'stable block', 'volatile block']
        colors = ['tab:green', 'tab:orange', 'tab:blue']   # same colors as the LR hists
        dodge_width = 0.8   # total width of each area group (seaborn default)
        
        for neuron_type in neuron_types:
            
            # collect this neuron type's lrs across areas into one long-form df
            plot_dfs = []
            for area in areas:
                
                area_learning_rate_df = utils.area_parser(self.allsess_lr_df, area)
                
                #get all neurons which encode specified neuron_type (same as LR hists)
                if neuron_type == 'Qoffer':
                    Q1_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q1')]
                    Q2_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains('Q2')]
                    area_type_learning_rate_df = pd.concat([Q1_df,Q2_df])
                    area_type_learning_rate_df = area_type_learning_rate_df.drop_duplicates(['Unit','Subsession'])
                else:
                    area_type_learning_rate_df = area_learning_rate_df[area_learning_rate_df['Neuron Type'].str.contains(neuron_type)]
                
                plot_dfs.append(pd.DataFrame({
                    'Area': area,
                    'Subsession': area_type_learning_rate_df['Subsession'].values,
                    'Learning Rate': pd.to_numeric(area_type_learning_rate_df['Learning Rate']).values}))
            
            plot_df = pd.concat(plot_dfs).dropna(subset=['Learning Rate'])
            
            fig,ax=plt.subplots(layout='constrained')
            
            #swarms
            sns.swarmplot(data=plot_df, x='Area', y='Learning Rate', hue='Subsession',
                          order=areas, hue_order=subsessions, palette=colors,
                          dodge=True, size=4, ax=ax)
            
            #median lines (boxplot with everything but the median hidden)
            sns.boxplot(data=plot_df, x='Area', y='Learning Rate', hue='Subsession',
                        order=areas, hue_order=subsessions, dodge=True, width=dodge_width,
                        showbox=False, showcaps=False, showfliers=False,
                        whiskerprops={'visible':False},
                        medianprops={'color':'k','linewidth':1.5},
                        legend=False, ax=ax)
            
            #n below each swarm (seaborn dodge puts hue level j at area_index + offsets[j])
            slot_width = dodge_width/len(subsessions)
            offsets = -dodge_width/2 + slot_width/2 + slot_width*np.arange(len(subsessions))
            for i, area in enumerate(areas):
                for subsession, offset in zip(subsessions, offsets):
                    n = np.sum((plot_df['Area'] == area) & (plot_df['Subsession'] == subsession))
                    ax.text(i + offset, -0.08, f'n={n}', ha='center', va='top', fontsize=8)
            
            #plot details
            ax.tick_params(axis='x', length=0, pad=18)   # leave room for the n labels
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel('')
            ax.set_ylabel('Learning Rate')
            ax.spines[['top','right']].set_visible(False)
            ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1,1))
            ax.set_title('LR Swarms')
            fig.suptitle(self.suptitle + f'\n{neuron_type}')
        
        return      

    def plot_lr_vs_encoding_duration(self,hue='Neuron Type', jitter=0.15,
                                     log_y=False, save_path=None):
        """Scatter learning rate against encoding duration (number of timebin indices),
        using only the 'all trials' subsession.
    
        Parameters
        ----------
        df_or_path : pd.DataFrame or str
            LearningRates dataframe, or path to the saved CSV.
        hue : str or None
            Column used to color points (default 'Neuron Type').
        jitter : float
            Horizontal jitter (in timebins) to separate units with identical counts.
            Only affects display; statistics use the true counts.
        log_y : bool
            Plot learning rate on a log axis.
        title : str or None
            Figure title.
        save_path : str or None
            If given, the figure is saved here.
    
        Returns
        -------
        fig : matplotlib.figure.Figure
        results : dict
            n, Spearman rho/p and Pearson r/p.
        """
        def _n_timebins(cell):
            """Count timebin indices in a cell saved from a numpy array.
        
            Handles numpy's printed form ('[ 0  1  2 ...\\n 24 25]'), Python list
            strings ('[0, 1, 2]'), and actual list/array objects. Returns NaN for
            missing entries (units with no significant fit).
            """
            if cell is None or (isinstance(cell, float) and np.isnan(cell)):
                return np.nan
            if isinstance(cell, str):
                return len(re.findall(r'-?\d+', cell))
            return len(cell)
        
        
    
        if isinstance(self.allsess_lr_df, pd.DataFrame):
            df = self.allsess_lr_df.copy()
        else:
            df = pd.read_csv(self.allsess_lr_df, index_col=0)
    
        df = df[df['Subsession'] == 'all trials'].copy()
        df['n_timebins'] = df['Timebin Indices'].map(_n_timebins)
        df = df.dropna(subset=['n_timebins', 'Learning Rate'])
    
        x = df['n_timebins'].to_numpy(dtype=float)
        y = df['Learning Rate'].to_numpy(dtype=float)
        x_plot = x + np.random.default_rng(0).uniform(-jitter, jitter, size=len(x))
    
        fig, ax = plt.subplots(figsize=(5, 4))
    
        hue_levels = sorted(df[hue].dropna().unique()) if hue else [None]
        colors = dict(zip(hue_levels, plt.rcParams['axes.prop_cycle'].by_key()['color']))
        for level in hue_levels:
            mask = (df[hue] == level).to_numpy() if hue else np.ones(len(df), bool)
            ax.scatter(x_plot[mask], y[mask], s=40, alpha=0.8, color=colors.get(level),
                       edgecolor='k', linewidth=0.5, label=level)
    
        rho, p_s = sp.stats.spearmanr(x, y) if len(x) > 2 else (np.nan, np.nan)
        r, p_p = sp.stats.pearsonr(x, y) if len(x) > 2 else (np.nan, np.nan)
        results = dict(n=len(x), spearman_rho=rho, spearman_p=p_s,
                       pearson_r=r, pearson_p=p_p)
    
        ax.set_title(f'all trials\nSpearman ρ = {rho:.2f}, p = {p_s:.3g} (n = {len(x)})',
                     fontsize=10)
        ax.set_xlabel('# timebin indices')
        ax.set_ylabel('Learning rate')
        if log_y:
            ax.set_yscale('log')
        ax.spines[['top', 'right']].set_visible(False)
        if hue:
            ax.legend(title=hue, frameon=False, fontsize=8)
        fig.suptitle(self.suptitle)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
    
        return fig, results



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
        session = utils.get_session_from_unit(unit)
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


    @staticmethod
    def rainbow_temporal_encoding_plots_new(DATA, unit, regressor, learning_rates=None, value_model=VALUE_MODEL, alpha=0.05, n_consec=3,
                                        n_value_bins=6, normalize_across_trials=False, normalize_within_trials=False):
        """Rainbow plot for one unit.
    
        Trial-averaged PSTHs, split into bins by the value of `regressor`.
        Background shading from the regressor's per-time-bin OLS p-value (all regressors fit jointly):
            light red = p <= alpha, light blue = alpha < p < 0.1.
    
        unit      : unit label, e.g. 'Unit C-1-03 braz20260911_03_te2608_u1'
        regressor : column of the session's behavior_df to plot
        n_value_bins : number of regressor-value groups (rainbow lines)
        """
        
        def _shade_bins(ax, mask, color, alpha=0.15):
            """Shade each contiguous run of True time bins in `mask` across the full y-range."""
            dt = T_VECTOR[1] - T_VECTOR[0]  # assumes evenly spaced time bins
            edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1) - 1
            for s, e in zip(starts, ends):
                ax.axvspan(T_VECTOR[s] - dt / 2, T_VECTOR[e] + dt / 2,
                           color=color, alpha=alpha, lw=0, zorder=0)
                
            return
    
        # Load session data from the unit label
        session = utils.get_session_from_unit(unit)
        Spikes, Behav, LFP = DATA.get(SESSIONS.index(session), session)
        # print(Spikes.psth_dict.keys())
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
            
        rsqr = utils.mean_of_top_n_of_arr(rsqrs,n_consec)
    
    
        # Find if and which bins significantly encode the regressor
        is_sig, sig_bins = utils.find_sig_bins(reg_pvals, fit_fpvals, alpha, n_consec)
    
        # Bin trials by regressor value (equal-width, non-overlapping bins)
        edges = np.linspace(values.min(), values.max(), n_value_bins + 1)
        value_bin_idx = np.digitize(values, edges[1:-1])  # 0 .. n_value_bins-1
        centers = (edges[:-1] + edges[1:]) / 2
        cmap = plt.cm.jet
        norm = Normalize(edges[0], edges[-1])
    
        fig, ax = plt.subplots(layout="constrained")
    
        # Shade significant (red) and approaching-significance (blue) time bins
        _shade_bins(ax, reg_pvals <= alpha, 'red')
        _shade_bins(ax, (reg_pvals > alpha) & (reg_pvals < 0.1), 'blue')
    
        # PSTH per value bin
        for j in range(n_value_bins):
            in_bin = value_bin_idx == j
            if not in_bin.any():
                continue
            avg, sem = utils.get_avg_sem(psths[in_bin], axis=0)
            color = cmap(norm(centers[j]))
            ax.plot(T_VECTOR, avg, color=color)
            ax.fill_between(T_VECTOR, avg - sem, avg + sem, color=color, alpha=0.1)
        ax.set_ylabel('FR')
        ax.set_xlabel('Time (s)')
        lr_label = f", Learning rate: {', '.join(f'{lr:.3g}' for lr in learning_rates)}, R^2: {rsqr:.3f}" if learning_rates else ', Learning rate: behavioral'
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                     ax=ax, location='top', label=regressor + lr_label)
    
        fig.suptitle(unit)
        plt.show()
    
        Behav.behavior_df = behavior_df_orig   # restore original behavior
        return fig, is_sig, sig_bins
    

    def rainbow_plots_all_units(self, DATA, subsession='all trials', **plot_kwargs):
        """Call rainbow_temporal_encoding_plots for every unit in a learning-rate results df.
    
        For each unit, the unit's 'Neuron Type' is passed as `regressor` and its
        'Learning Rate' as `learning_rates`. Units with no neuron type or learning
        rate (NaN) are skipped.
    
        subsession  : which 'Subsession' rows to use (default 'all trials')
        plot_kwargs : passed through to rainbow_temporal_encoding_plots
                      (e.g. value_model, alpha, n_consec, n_value_bins, normalize_*)
    
        Returns dict: unit -> (fig, is_sig, sig_bins)
        """
        
        results = {}
        for df in self.lr_dfs:
    
            rows = self.allsess_lr_df[self.allsess_lr_df['Subsession'] == subsession]
            rows = rows.dropna(subset=['Neuron Type', 'Learning Rate'])
            
            for _, row in rows.iterrows():
                unit = row['Unit']
                results[unit] = self.rainbow_temporal_encoding_plots_new(
                    DATA, unit, row['Neuron Type'],
                    learning_rates=[row['Learning Rate']],
                    **plot_kwargs)
    
        return results

    

 
    
#### Run



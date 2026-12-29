# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:30:04 2026

@author: coleb

Script to caluclate p-values via the freedman-lane permutation method
"""

#%% Imports
from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
NUISANCE_REGRESSORS,VALUE_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
LEARNING_RATES,ALPHA_THRESHOLD,
COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES,
OVERWRITE_SPIKES,OVERWRITE_LFP,LOAD_BEHAV,LOAD_SPIKES,LOAD_LFP,VERBOSE)
from Whitehall_Data import SessionData
from Whitehall_Processing import load_data

SPIKES_LIST, BEHAV_LIST, LFP_LIST = load_data(OVERWRITE_SPIKES, OVERWRITE_LFP, LOAD_BEHAV, LOAD_SPIKES, LOAD_LFP, VERBOSE)

DATA = SessionData(SESSIONS, SPIKES_LIST, BEHAV_LIST, LFP_LIST)



#%% Main
import time
import numpy as np
import Whitehall_utils as utils
from matplotlib import pyplot as plt

class CalcProbNull:
    
    """ 
    Parameters
    ----------
    FR : pd.Series, (n_trials,)
        Firing rate of one unit on each trial (the dependent variable).
    value_regressor : pd.Series, (n_trials,)
        Regressor of interest (e.g. 'Q1').
    nuisance_regressor_matrix : pd.DataFrame, (n_trials, n_nuis_regs)
        Nuisance regressors (e.g. choice, side, time, etc).
    n_permutations : int
        Number of permutations J.
    stat : {'t', 'B', 'Rsqr', 'AdjRsqr'}
        Test statistic for the p-value: t-stat, raw coefficient of the value regressor,
        R-squared of the full regression, and adjusted R-squared of the full regression.
    rng_seed : int
        Seed for np.random.default_rng.
    verbose : bool
        If True, plot residual distributions and the null distribution.
    """
    
    
    def __init__(self,FR,value_regressor,nuisance_regressor_matrix,
                 n_permutations=1000,stat='t',rng_seed=333,verbose=False):
        
        ## Definitions
        self.Y = FR.reshape(1,-1) # 1 x n_trials
        self.X = value_regressor.to_numpy().reshape(-1,1) # n_trials x 1
        self.Z = nuisance_regressor_matrix.to_numpy() # n_trials x n_regs-1
        self.M = np.concatenate((self.X,self.Z),axis=1) # n_trials x n_regs
        self.n_obs = np.shape(self.Y)[1] #n_trials
        self.n_regs = np.shape(self.M)[1] #n_regs
        
        self.J = n_permutations
        self.stat = stat
        self.rng = np.random.default_rng(rng_seed)
        self.verbose = verbose
        
        #add shape asserts
        
        if self.verbose: print('Model initialized!')
        
        return
    
    def run(self):
        
        self.fit_full_model()
        
        self.fit_nuisance_model()
        
        self.get_null_dist()
        
        if self.verbose:
            self.test_resids()
            
        self.get_results()        
        
        return self.pval
    
    def _reg(self, X, y):
        """ Solve the equaiton y = XB using least squares method, and return the
        estimated coefficients (B), t-statistics of the estimated coefs (t), and residuals (e)
        
        X: n_trials x n_regs design (column of ones for intercept will be added herein)
        y: 1 x n_trials"""
        
        y = np.ravel(y)
        X_ = np.column_stack([np.ones(self.n_obs), X])
        assert self.n_obs== X_.shape[0]
        dof = self.n_obs - X_.shape[1]
        
        B, *_ = np.linalg.lstsq(X_, y, rcond=None)   # OLS estimate of coefs
        e = y - X_ @ B #resids
        
        sse = e @ e                          # residual sum of squares
        sst = np.sum((y - y.mean())**2)      # total sum of squares (intercept model)
        r2 = 1 - sse / sst
        r2_adj = 1 - (sse / dof) / (sst / (self.n_obs - 1))
    
        sigma2 = sse / dof  # unbiased estimate of the residual variance
        se = np.sqrt(sigma2 * np.diag(np.linalg.inv(X_.T @ X_)))    # standard error for each coef
        t = B / se         # t-stat for each coef
        
        return B, t, e, r2, r2_adj
    
    def fit_full_model(self):
        
        #regress full model on real (non-permuted) data
        # res = utils.linear_encoding_regression(self.Y.T,self.M,normalize_fr_across_trials=False)
        B, t, e, r2, r2_adj = self._reg(self.M, self.Y)
        
        #save out stats of interest
        self.T0 = t[1] # t-stat.  const is 0th reg, value is first due to def in M
        self.B0 = B[1] # reg coef
        self.R2_0 = r2
        self.AdjR2_0 = r2_adj
        self.e0 = e #resid
        
        if self.verbose: print('Full model fit!')
        
        return

    
    def fit_nuisance_model(self):
        
        #regress real (non-permuted) data using only nusicance regs
        # res = utils.linear_encoding_regression(self.Y.T,self.Z,normalize_fr_across_trials=False)
        B, t, e, r2, r2_adj = self._reg(self.Z, self.Y)
        
        #save out nuisance coefs and resids
        self.gamma_hat = B[1:] #skip const
        self.ez = e
        
        if self.verbose: print('Nuisance model fit!')
        
        return
    
    def get_null_dist(self):
        
        if self.verbose: 
            start = time.time()
            
        #preallocate
        self.Tstar = np.zeros((self.J)) #t-stat
        self.Bstar = np.zeros((self.J)) #reg coef
        self.R2star = np.zeros((self.J)) #r-squared
        self.AdjR2star = np.zeros((self.J)) #adjusted r-squared
        self.estar = np.zeros((self.J,self.n_obs)) #permuted resids
        
        #precompute things that are the same across all permutations (design matrix, etc)
        X_ = np.column_stack([np.ones(self.n_obs), self.M])
        XtX_inv = np.linalg.inv(X_.T @ X_)
        X_pinv = XtX_inv @ X_.T                             # For any y: B = X_pinv @ y
        dof = self.n_obs - X_.shape[1]                      
        nuisance_fit = self.Z @ self.gamma_hat
        
        #build all J permuted datasets 
        permutations = np.array([self.rng.permutation(self.n_obs) for _ in range(self.J)])  #Row j of perm_idx is the trial ordering for permutation j
        Ystar = self.ez[permutations] + nuisance_fit              # J x n_trials
        
        #regress full model on permuted data to get null results
        # One permutation:  B = X_pinv @ y -> (n_regs+1,)
        # All permutations: stack each y as a row of Ystar -> Bstar_all = Ystar @ X_pinv.T
        Bstar_allreg = Ystar @ X_pinv.T
        Ystar_hat = Bstar_allreg @ X_.T
        self.estar = Ystar - Ystar_hat
        
        #get t-stats for all coefs
        sigma2 = np.sum(self.estar**2, axis=1) / dof  #Residual variance for each permutation
        se_value = np.sqrt(sigma2 * XtX_inv[1, 1])
        
        #save out stats of interest
        self.Bstar = Bstar_allreg[:, 1] #const is 0th reg, value is first due to def in M
        self.Tstar = self.Bstar / se_value
        
        
        if self.verbose: 
            time_taken = time.time() - start
            
        if self.verbose: print(f'Null dist made!  \n{time_taken:.2f} secs taken to do {self.J} permutations.')
        
        return    
    
    
    def test_resids(self):
        """
        To test for error exchangeability (ee) and independent symmetric error (ise)
        """
        
        fig,axs = plt.subplots(1,2)
        
        #real resids
        ax=axs[0]
        ax.hist(self.e0, bins=20, histtype="step")
        ax.set_title('Full model resids')
        ax.set_xlabel('Resid value')
        ax.set_ylabel('Frequency')
        
        #permuted resids
        ax=axs[1]
        bins = np.histogram_bin_edges(self.estar, bins=20)
        ax.hist(self.estar.T, bins=bins, histtype="step", alpha=0.3, linewidth=0.8)
        ax.set_title('Permuted model resids')
        ax.set_xlabel('Resid value')
        # ax.set_ylabel('Frequency')
        
        return
    
    def get_results(self):
        
        if self.stat == 't':
            perm = self.Tstar
            full = self.T0
            name = 'T-stat'
            
        elif self.stat == 'B':
            perm = self.Bstar
            full = self.B0
            name = 'Coef'
            
        elif self.stat == 'Rsqr':
            perm = self.R2star
            full = self.R2_0
            name = 'R-Squared'
            
        elif self.stat == 'AdjRsqr':
            perm = self.AdjR2star
            full = self.AdjR2_0
            name = 'Adj R-Squared'
            
        else:
            raise ValueError('Invalid stat requested!')
        
        #p-value = how many permutations had higher stat, divided by number of permutations
        self.pval = np.sum(np.abs(perm) >= np.abs(full)) / np.size(perm)
        
        if self.verbose:
            fig,ax = plt.subplots()
            ax.hist(perm,bins=20,color='gray',label='Freedman-Lane Null Dist')
            ax.axvline(np.percentile(perm,95),color='black',linestyle='--',label='Null 95th percentile')
            ax.axvline(np.percentile(perm,5),color='black',linestyle='--',label='Null 5th percentile')
            ax.axvline(full,color='red',label=f'Observed {name}, p={self.pval:.4f}')
            ax.legend()
            ax.set_xlabel(name)
            ax.set_ylabel('Frequency')
                
        return
    
    
    
    
# #test out

        
# sess = 0
# unit = 0
# vreg = 'Q1'
# nregs = ['ChoiceTarg','ChoiceExploit ⊥ Q1','ChoiceSide','Time','Prev_Rew ⊥ Q1']


# S = SPIKES_LIST[sess]
# B = BEHAV_LIST[sess]

# fr=S.raw_fr_df.iloc[:, 0].to_numpy()
# nuisance = B.behavior_df[nregs]   
# val = B.behavior_df[vreg] 

# start = time.time()

# for jjj in range(100):
#     C = CalcProbNull(fr,val,nuisance,10000,verbose=False,stat='t')
#     C.run()       

# print(time.time() - start)
# print('secs')

# p = CalcProbNull(fr,val,nuisance,1000,verbose=True,stat='AdjRsqr').run()
# print(p)   
            
            
        
        
        
        
        
    
    
        
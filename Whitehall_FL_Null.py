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
    
    
    def __init__(self, FR, P, Rz, M, MtM_inv, M_pinv, stat='t', verbose=False):
        
        ## Definitions
        self.Y = FR #n_trials
        self.P = P #n_perms x n_trials
        self.Rz = Rz #n_trials
        self.M = M #n_trials x n_regs
        self.MtM_inv = MtM_inv #n_regs x n_regs
        self.M_pinv = M_pinv #n_regs x n_trials
        self.n_obs = np.shape(self.Y)[0] #n_trials
        self.n_regs = np.shape(self.M)[1] #n_regressors (incl const)
        self.n_permuts = np.shape(self.P)[0] #n_permutations
        
        assert self.M.shape[0] == self.M_pinv.shape[1] == self.Rz.shape[0] == self.P.shape[1] == self.n_obs
        assert self.MtM_inv.shape[0] == self.MtM_inv.shape[1] == self.n_regs

        self.stat = stat
        self.verbose = verbose
        
        if self.verbose: print('Model initialized!')
        
        return
    
    def run(self):
        
        self.fit_full_model()
        
        self.get_null_dist()
        
        if self.verbose:
            self.test_resids()
            
        self.get_results()        
        
        return self.pval#, self.stat_out
    

    
    def fit_full_model(self):
        
        B_allreg = self.M_pinv @ self.Y
        Y_hat = B_allreg @ self.M.T
        self.e0 = self.Y - Y_hat
        dof = self.n_obs - self.n_regs
        
        #get t-stats for all coefs
        sigma2 = np.sum(self.e0**2) / dof  #Residual variance for each permutation
        se_value = np.sqrt(sigma2 * self.MtM_inv[1, 1])
        
        #save out stats of interest
        self.B0 = B_allreg[0] #value is 0th due to def in M
        self.T0 = self.B0 / se_value
        
        if self.verbose: print('Full model fit!')
        
        return

    

    
    def get_null_dist(self):
        
        if self.verbose: 
            start = time.time()
            
        #preallocate
        self.Tstar = np.zeros((self.n_permuts)) #t-stat
        self.Bstar = np.zeros((self.n_permuts)) #reg coef
        self.R2star = np.zeros((self.n_permuts)) #r-squared
        self.AdjR2star = np.zeros((self.n_permuts)) #adjusted r-squared
        self.estar = np.zeros((self.n_permuts,self.n_obs)) #permuted resids
        

        dof = self.n_obs - self.n_regs        
       
        #create permutations by permuting rows of residual forming matrix
        ez = self.Rz @ self.Y          # nuisance-model residuals
        Ystar = ez[self.P]             # n_permuts x n_trials
        
        
        #regress full model on permuted data to get null results
        # One permutation:  B = M_pinv @ y -> (n_regs+1,)
        # All permutations: stack each y as a row of Ystar -> Bstar_all = Ystar @ M_pinv.T
        Bstar_allreg = Ystar @ self.M_pinv.T
        Ystar_hat = Bstar_allreg @ self.M.T
        self.estar = Ystar - Ystar_hat
        
        #get t-stats for all coefs
        sigma2 = np.sum(self.estar**2, axis=1) / dof  #Residual variance for each permutation
        se_value = np.sqrt(sigma2 * self.MtM_inv[1, 1])
        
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
            
        else:
            raise ValueError('Invalid stat requested!')
        
        #p-value = how many permutations had higher stat, divided by number of permutations
        self.pval = np.sum(np.abs(perm) >= np.abs(full)) / np.size(perm)
        self.stat_out = full #full model result, defined above
        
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
    

## These need only be run once per session
# since nuisance variables are the same across neurons and timebins in a session

def get_nuis_resid_forming_matrix(nuisance_regressor_matrix,n_obs):
    assert nuisance_regressor_matrix.shape[0] == n_obs
    Z = np.column_stack((nuisance_regressor_matrix,np.ones(n_obs))) #add const as last col
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    Z_pinv = ZtZ_inv @ Z.T
    Hz = Z @ Z_pinv
    Rz = np.identity(Hz.shape[0]) - Hz
    return Rz #ez_hat = Rz @ Y , Rz = n_trials x n_trials

def get_permutation_matrix(n_permutations,n_obs,rng_seed=333):
    rng = np.random.default_rng(rng_seed)
    P = np.array([rng.permutation(n_obs) for _ in range(n_permutations)])  #permutations
    return P #Row j of P is the trial ordering for permutation j , n_perms x n_trials


## This need only be run once per learning rate (or learning rate combination)
# since value variable is the same across timebins for a given learning rate

def get_full_design_matrix(value_regressor,nuisance_regressor_matrix,n_obs):
    assert n_obs == value_regressor.shape[0] == nuisance_regressor_matrix.shape[0]
    
    #M is the full design matrix, const incl. value is 0th column
    M = np.column_stack((value_regressor,nuisance_regressor_matrix,np.ones(n_obs))) # n_trials x n_regs
    
    #M_pinv is the pseudoinverse
    # B = M_pinv @ y
    #This will allow us to do all permutated regressions at once
    MtM_inv = np.linalg.inv(M.T @ M) # n_regs x n_regs
    M_pinv = MtM_inv @ M.T # n_regs x n_trials
    
    return M, MtM_inv, M_pinv

    

#%% load data
# SPIKES_LIST, BEHAV_LIST, LFP_LIST = load_data(OVERWRITE_SPIKES, OVERWRITE_LFP, LOAD_BEHAV, LOAD_SPIKES, LOAD_LFP, VERBOSE)
# DATA = SessionData(SESSIONS, SPIKES_LIST, BEHAV_LIST, LFP_LIST)

#%% test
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
# P = get_permutation_matrix(10000,len(fr))
# Rz = get_nuis_resid_forming_matrix(nuisance,len(fr))
# M, MtM_inv, M_pinv = get_full_design_matrix(val,nuisance,len(fr))


# for jjj in range(100):
#     C = CalcProbNull(fr, P, Rz, M, MtM_inv, M_pinv,verbose=False,stat='t')
#     p,t = C.run()       

# print(time.time() - start)
# print('secs')

# p = CalcProbNull(fr,val,nuisance,1000,verbose=True,stat='AdjRsqr').run()
# print(p)   
            
            
        
        
        
        
        
    
    
        
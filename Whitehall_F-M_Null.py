# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:30:04 2026

@author: coleb
"""

from Whitehall_Globals import (SUBSESSIONS,SESSIONS,
PROJ_FOLDER,BMI_FOLDER,DATA_FOLDER,NS_FOLDER,NSX_FOLDER,
REGRESSOR_SUPERSET_DICT,ALL_REGRESSORS,FREQ_BANDS,AREAS,REW_PROBS,
VALUE_MODEL,ALIGNMENT,HOLD_DURATION,ENCODING_WINDOW,
T_BEFORE,T_AFTER,T_BOXCAR_SIZE,T_STEP,T_VECTOR,N_TIMEBINS,MIN_FR_THRESH,MIN_NUM_TRIALS,
LEARNING_RATES,ALPHA_THRESHOLD,
COLORS,LINESTYLES,MARKERSTYLES,HATCHSTYLES,
OVERWRITE_SPIKES,OVERWRITE_LFP,LOAD_BEHAV,LOAD_SPIKES,LOAD_LFP,VERBOSE)
from Whitehall_Data import SessionData
from Whitehall_Processing import load_data

SPIKES_LIST, BEHAV_LIST, LFP_LIST = load_data(OVERWRITE_SPIKES, OVERWRITE_LFP, LOAD_BEHAV, LOAD_SPIKES, LOAD_LFP, VERBOSE)

DATA = SessionData(SESSIONS, SPIKES_LIST, BEHAV_LIST, LFP_LIST)



#%%
import time
import numpy as np
import Whitehall_utils as utils
from matplotlib import pyplot as plt

class CalcProbNull:
    def __init__(self,FR,value_regressor,nuisance_regressor_matrix,n_permutations,rng_seed=42):
        
        ## Definitions
        self.Y = FR.to_numpy().reshape(1,-1) # 1 x n_trials
        self.X = value_regressor.to_numpy().reshape(-1,1) # n_trials x 1
        self.Z = nuisance_regressor_matrix.to_numpy() # n_trials x n_regs-1
        self.M = np.concatenate((self.X,self.Z),axis=1) # n_trials x n_regs
        self.n_obs = np.shape(self.Y)[1]
        self.n_regs = np.shape(self.M)[1]
        
        self.J = n_permutations
        self.rng = np.random.default_rng(rng_seed)
        
        #add shape asserts
        
        print('Model initialized!')
        
        return
    
    def run(self,to_plot):
        
        self.fit_full_model()
        
        self.fit_null_model()
        
        self.get_null_dist()
        
        if to_plot:
            self.test_ee_and_ise()
            
        self.get_results(to_plot)        
        
        return
    
    def fit_full_model(self):
        
        #regress real data
        res = utils.linear_encoding_regression(self.Y.T,self.M,normalize_fr_across_trials=False)
        
        #save out stats of interest
        self.T0 = res.tvalues[1] #const is 0th reg, value is first due to def in M
        self.F0 = res.fvalue
        self.e0 = res.resid
        
        print('Full model fit!')
        
        return
    
    def build_permutation_matrix(self):
        ###need to add how to do blocking and turn off sign flipping
        
        Pj = np.eye(self.n_obs)
        self.rng.shuffle(Pj)
        Sj = np.diag(self.rng.choice([-1, 1], size=self.n_obs))
        Pj = Sj @ Pj
        
        return Pj
    
    def fit_null_model(self):
        
        #regress data using only nusicance regs
        res = utils.linear_encoding_regression(self.Y.T,self.Z,normalize_fr_across_trials=False)
        
        #save out nuisance coefs and resids
        self.gamma_hat = res.params[1:] #skip const
        self.ez = res.resid
        
        print('Null model fit!')
        
        return
    
    def get_null_dist(self):
        
        start = time.time()
        self.T_star = np.zeros((self.J))
        self.F_star = np.zeros((self.J))
        self.e_star = np.zeros((self.J,self.n_obs))
        for j in range(self.J): #num permutations
        
            #create a new permutation
            Pj = self.build_permutation_matrix()
        
            #add permuted resids to model to create permuted data
            Yj_star = (Pj @ self.ez) + (self.Z @ self.gamma_hat)
            
            #regress permuted data
            res = utils.linear_encoding_regression(Yj_star.T,self.M,normalize_fr_across_trials=False)
            
            #save out stats of interest
            self.T_star[j] = res.tvalues[1] #const is 0th reg, value is first due to def in M
            self.F_star[j] = res.fvalue
            self.e_star[j,:] = res.resid
            
        
        time_taken = time.time() - start
        print(f'Null dist made!  \n{time_taken:.2f} secs taken to do {self.J} permutations.')
        
        return
    
    def test_ee_and_ise(self):
        
        fig,axs = plt.subplots(1,2)
        
        #real resids
        ax=axs[0]
        ax.hist(self.e0, bins=20, histtype="step")
        ax.set_title('Full model resids')
        ax.set_xlabel('Resid value')
        ax.set_ylabel('Frequency')
        
        #permuted resids
        ax=axs[1]
        bins = np.histogram_bin_edges(self.e_star, bins=20)
        ax.hist(self.e_star.T, bins=bins, histtype="step", alpha=0.3, linewidth=0.8)
        ax.set_title('Permuted model resids')
        ax.set_xlabel('Resid value')
        # ax.set_ylabel('Frequency')
        
        ## add specifications as to how blocking and sign flipping was done
        
        return
    
    def get_results(self,to_plot=False):
        
        permutations = [self.T_star,self.F_star]
        fulls = [self.T0,self.F0]
        names = ['T-stat','F-stat']
        
        for perm,full,name in zip(permutations,fulls,names):
        
            #p-value = how many permutations had higher stat, divided by number of permutations
            prob = np.sum(np.abs(perm) > np.abs(full)) / np.size(perm)
            
            if to_plot:
                fig,ax = plt.subplots()
                ax.hist(perm,bins=20,color='gray',label='Freedman-Lane Null Dist')
                ax.axvline(np.percentile(perm,95),color='black',linestyle='--',label='Null 95th percentile')
                ax.axvline(np.percentile(perm,5),color='black',linestyle='--',label='Null 5th percentile')
                ax.axvline(full,color='red',label=f'Observed {name}, p={prob:.4f}')
                ax.legend()
                ax.set_xlabel(name)
                ax.set_ylabel('Frequency')
                
        return
    
    
    
    
#test out

        
sess = 0
unit = 0
vreg = 'Q1'
nregs = ['ChoiceTarg','ChoiceExploit ⊥ Q1','ChoiceSide','Time','Prev_Rew ⊥ Q1']


S = SPIKES_LIST[sess]
B = BEHAV_LIST[sess]

fr=S.raw_fr_df.iloc[:, 0]
nuisance = B.behavior_df[nregs]   
val = B.behavior_df[vreg] 

C = CalcProbNull(fr,val,nuisance,500)
C.run(to_plot=True)          
            
            
        
        
        
        
        
    
    
        
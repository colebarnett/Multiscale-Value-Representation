# -*- coding: utf-8 -*-
"""
Created on Tue Aug 30 14:13:21 2022

@author: yz25424
"""
import sys
from os import path as ospath
import numpy as np
import scipy as sp
from scipy import io
import matplotlib.pyplot as plt
import tables
import os
import warnings
import time
#import neurodsp

# BMI_FOLDER = r"C:\Users\crb4972\bmi_python" # on Yi's desktop
BMI_FOLDER = r"C:\Users\coleb\Desktop\Santacruz Lab\bmi_python" # on Cole's laptop
NS_FOLDER = ospath.join(BMI_FOLDER,'riglib','ripple','pyns','pyns')

#os.chdir(r"C:\Users\crb4972\bmi_python") # on Yi's desktop
#os.chdir(r"D:\dropbox\Dropbox\Samantha lab\BMI_Airport") # on windows
#os.chdir(r"/Users/zhaoyi/Dropbox/Samantha lab/BMI_Airport") # on mac

sys.path.insert(1,BMI_FOLDER)
sys.path.insert(2,NS_FOLDER)

from riglib.ripple.pyns.pyns.nsexceptions import NeuroshareError, NSReturnTypes
import riglib.ripple.pyns.pyns.nsparser
from riglib.ripple.pyns.pyns.nsparser import ParserFactory
from riglib.ripple.pyns.pyns.nsentity import AnalogEntity, SegmentEntity, EntityType, EventEntity, NeuralEntity
from riglib.blackrock.brpylib import NsxFile

#os.chdir(r"C:\Users\crb4972\bmi_python\riglib\ripple\pyns\pyns") # on on Yi's desktop
#os.chdir(r"D:\dropbox\Dropbox\Samantha lab\BMI_Airport\riglib\ripple\pyns\pyns") # on windows
#os.chdir(r"/Users/zhaoyi/Dropbox/Samantha lab/BMI_Airport/riglib/ripple/pyns/pyns") # on windows
from nsfile import NSFile
#warnings.filterwarnings('ignore')

#%%
class nsyncHDF:
    """General class used to extract non-neural information from Ripple files
    to synchronize with behavioral data saved in linked HDF files.  
    """
    def __init__(self, filename):
        """Initialize new File instance.
        Parameters:
        filename -- relative path to wanted .ns5 file
        """
        print(filename)
        self.name = ospath.basename(filename)[:-4]
        self.path = ospath.dirname(filename)

        # Analogsignals for digital events
        # Naming convention
        # 0 - 3  : SMA 1 - 4
        # 4 - 27 : Pin 1 - 24
        # 28 - 29: Audio 1 - 2 
        # Here we use Pin 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19 (based on Arduino setup)
        self.pins_util = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19]) + 3

        if filename[-4:]=='.ns5':
            self.nsfile = NsxFile(filename)
            start = time.time()
            self.output = self.nsfile.getdata()
            print('data loaded. Time taken: {(time.time()-start)/60} mins')
        else:
            raise Exception('Error: Not an .ns5 file')

    def extract_rows(self):
        """Create .mat synchronization file for synchronizing Ripple and behavioral data (saved in .hdf file).
        Parameters:
        Return:
        hdf_times -- dict, contains row numbers and corresponding time stamps
        """

        # Create dictionary to store synchronization data
        hdf_times = dict()
        hdf_times['row_number'] = []          # PyTable row number
        hdf_times['ripple_samplenumber'] = []    # Corresponding Ripple sample number
        hdf_times['ripple_dio_samplerate'] = []  # Sampling frequency of DIO signal recorded by Ripple system
        hdf_times['ripple_recording_start'] = [] # Ripple sample number when behavior recording begins

        signals = self.output['data']
        fs = self.output['samp_per_s']
        msgtype = signals[self.pins_util[8:], :]
        rownum = signals[self.pins_util[:8], :]

        # Convert to 0 or 1 integers (0 ~ 5000 mV from the recordings)
        rstart = (signals[22 + 3,:] > 2500).astype(int)
        strobe = (signals[20 + 3,:] > 2500).astype(int)
        msgtype = np.flip((msgtype > 2500).astype(int), axis = 0)
        rownum = np.flip((rownum > 2500).astype(int), axis = 0)

        # Convert the binary digits into arrays
        MSGTYPE = np.zeros(msgtype.shape[1])
        ROWNUMB = np.zeros(rownum.shape[1])
        start=time.time()
        for tp in range(MSGTYPE.shape[0]):
            MSGTYPE[tp] = int(''.join(str(i) for i in msgtype[:,tp]), 2)
            ROWNUMB[tp] = int(''.join(str(i) for i in rownum[:,tp]), 2)

            if tp == 100:
                time_per = (time.time() - start) / 100
                time_left = (MSGTYPE.shape[0] - 100) * time_per / 60 #mins
                print(f'Approx {time_left} mins remaining for binary conversion.')
                

        find_recording_start = np.ravel(np.nonzero(strobe))[0]
        find_data_rows = np.logical_and(np.ravel(np.equal(MSGTYPE,13)),np.ravel(np.greater(strobe,0)))  
        find_data_rows_ind = np.ravel(np.nonzero(find_data_rows))

        rows = ROWNUMB[find_data_rows_ind]    # row numbers (mod 256)

        prev_row = rows[0]  # placeholder variable for previous row number
        counter = 0         # counter for number of cycles (i.e. number of times we wrap around from 255 to 0) in hdf row numbers
        start = time.time()
                      
        for ind in range(1,len(rows)):
            row = rows[ind]
            cycle = (row < prev_row) # row counter has cycled when the current row number is less than the previous
            counter += cycle
            rows[ind] = counter*256 + row
            prev_row = row

            if ind == 100:
                time_per = (time.time() - start) / 100
                time_left = (len(rows) - 100) * time_per / 60 #mins
                print(f'Approx {time_left} mins remaining for row unraveling.')

        # Load data into dictionary
        hdf_times['row_number'] = rows
        hdf_times['ripple_samplenumber'] = find_data_rows_ind
        hdf_times['ripple_recording_start'] = find_recording_start
        hdf_times['ripple_dio_samplerate'] = fs

        return hdf_times


    def make_syncHDF_file(self):
        """Create .mat synchronization file for synchronizing Ripple and behavioral data (saved in .hdf file).
        """

        # Create dictionary to store synchronization data
        hdf_times = self.extract_rows()

        # Save syncing data as .mat file
        mat_filename = self.path + '/' + self.name + '_syncHDF.mat'
        print(mat_filename)
        sp.io.savemat(mat_filename,hdf_times)
        print('*'*30)

        return
#%%
# os.chdir(r'C:\Users\crb4972\Desktop\whitehall') # Yi's desktop
#os.chdir(r'D:\brazos') # files that are downloaded
#os.chdir(r"D:\dropbox\Dropbox\Samantha lab\baseline") # on 
#os.chdir(r"Z:\storage\rawdata\ripple")
#os.chdir(r"/Volumes/Backup Plus/Airport/airp")
#os.chdir(r"E:")
#braz = nsyncHDF('braz20220407_04_te243.ns5')
#signals = braz.output['data']
#fs = braz.output['samp_per_s']
#braz.make_syncHDF_file() 


# Get files and folders from user input on command window
#files = input('Enter filename (e.g. airp20251008_02_te2200) or list of filenames separated by spaces: ')
#files = files.split()
#for file in files:
#	sync = nsyncHDF(ospath.join(os.getcwd(),file,file+'.ns5'))
#	sync.make_syncHDF_file()


filepath = "T:\\storage\\ripple\\"
files = [
            "braz20260918_03_te2619",
            "braz20260924_03_te2622",
            "braz20260925_03_te2625",
            "braz20261001_03_te2628",
            "braz20261007_03_te2636",
]
filesuffix = '.ns5'

# Run from idle shell on Yi computer

for file in files:
	sync = nsyncHDF(filepath + file + filesuffix)
	sync.make_syncHDF_file()

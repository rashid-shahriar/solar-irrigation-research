# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 13:54:14 2025

@author: guillaume
"""
import os
import numpy as np
import pandas as pd
import re
seed = 0
np.random.seed(seed) #best 12 avec seed = 9
pathway = "/home/calculs/zuffinetti_gui/Code_python"

# Dowload the contour (here the static water level map is used) ---------------
os.chdir(f"{pathway}/Input_data/Africa/Array_data")
data = np.flip(np.loadtxt('Hst.txt', dtype=float),0)   
os.chdir(f"{pathway}/Input_data/data_augmentation/Africa")

Hbs_ranges = ['0_10m','10_20m','20_30m','30_40m','40_50m','50_100m','100_300m','0_300m']
for ranges in Hbs_ranges:
    interval_Hbs = ranges+"_"+str(seed)  
    
    
    # Define the literature-based intervals for each variable ---------------------
    Hbs_min, Hbs_max = int(re.search(r'(.*?)_', interval_Hbs).group(1)), int(re.search(r'_(.*?)m', interval_Hbs).group(1))
    Hst_min, Hst_max = 10, 500
    T_min, T_max = 1e-6, 5e-1
    S_min, S_max = 1e-5, 0.5
    rb_min, rb_max = 0.05, 0.5
    eta_min, eta_max = 0.1, 0.8
    gamma_min, gamma_max = -0.45/100, -0.3/100
    NOCT_min, NOCT_max = 41,46
    Pmp0_min, Pmp0_max = 0.1, 0.3
    beta_min, beta_max = 1e3, 1e6
    vu_min, vu_max = 0, 1e4
    K_min, K_max = 0, 1e5
    Ppeak_min, Ppeak_max = 100, 10000
    
    
    # Creation of the random maps -------------------------------------------------
    Hbs_mat = np.full(data.shape[:2], np.nan)
    T_mat = np.full(data.shape[:2], np.nan)
    S_mat = np.full(data.shape[:2], np.nan)
    Hst_mat = np.full(data.shape[:2], np.nan)
    beta_mat = np.full(data.shape[:2], np.nan)
    K_mat = np.full(data.shape[:2], np.nan)
    vu_mat = np.full(data.shape[:2], np.nan)
    rb_mat = np.full(data.shape[:2], np.nan)
    eta_mat = np.full(data.shape[:2], np.nan)
    gamma_mat = np.full(data.shape[:2], np.nan)
    NOCT_mat = np.full(data.shape[:2], np.nan)
    Pmp0_mat = np.full(data.shape[:2], np.nan)
    Ppeak_mat = np.full(data.shape[:2], np.nan)
    Hmp_mat = np.full(data.shape[:2], np.nan)
    
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                Hbs_mat[i, j] = Hbs_min + (Hbs_max - Hbs_min) * np.random.rand()
                T_mat[i, j] = 10**(np.log10(T_min) + (np.log10(T_max) - np.log10(T_min)) * np.random.rand())
                S_mat[i, j] = 10**(np.log10(S_min) + (np.log10(S_max) - np.log10(S_min)) * np.random.rand())
                Hst_mat[i, j] = Hst_min + (Hst_max - Hst_min) * np.random.rand()
                beta_mat[i, j] = beta_min + (beta_max - beta_min) * np.random.rand()
                K_mat[i, j] = K_min + (K_max - K_min) * np.random.rand()
                vu_mat[i, j] = vu_min + (vu_max - vu_min) * np.random.rand()
                rb_mat[i, j] = rb_min + (rb_max - rb_min) * np.random.rand()
                eta_mat[i, j] = eta_min + (eta_max - eta_min) * np.random.rand()
                gamma_mat[i, j] = gamma_min + (gamma_max - gamma_min) * np.random.rand()
                NOCT_mat[i, j] = NOCT_min + (NOCT_max - NOCT_min) * np.random.rand()
                Ppeak_mat[i, j] = Ppeak_min + (Ppeak_max - Ppeak_min) * np.random.rand()                
                if Hst_mat[i, j] <= 100:
                    Hmp_mat[i, j] = Hbs_mat[i, j] + 1 + (Hst_mat[i, j] - 1) * np.random.rand()
                else:
                    Hmp_mat[i, j] = Hbs_mat[i, j] + 1 + (100 - 1) * np.random.rand()
                Pmp0_mat[i, j] = Ppeak_mat[i, j]*(0.1+(0.3-0.1) * np.random.rand())
    
    # Saving ----------------------------------------------------------------------
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Hbs_"+interval_Hbs+".txt",np.flip(Hbs_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Transmissivity_"+interval_Hbs+".txt",np.flip(T_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Specific_yield_"+interval_Hbs+".txt",np.flip(S_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Hst_"+interval_Hbs+".txt",np.flip(Hst_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Beta_"+interval_Hbs+".txt",np.flip(beta_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/K_"+interval_Hbs+".txt",np.flip(K_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Vu_"+interval_Hbs+".txt",np.flip(vu_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Rb_"+interval_Hbs+".txt",np.flip(rb_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Eta_"+interval_Hbs+".txt",np.flip(eta_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Gamma_"+interval_Hbs+".txt",np.flip(gamma_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/NOCT_"+interval_Hbs+".txt",np.flip(NOCT_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Pmp0_"+interval_Hbs+".txt",np.flip(Pmp0_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Ppeak_"+interval_Hbs+".txt",np.flip(Ppeak_mat,0))
    np.savetxt(f"{pathway}/Input_data/data_augmentation/Africa/Array_data/Hmp_"+interval_Hbs+".txt",np.flip(Hmp_mat,0))
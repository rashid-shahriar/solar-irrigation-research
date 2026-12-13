# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:43:04 2024

@author: Guillaume
"""

from coordinate2pixel import coordinate2pixel
from inputdata_cleaning import inputdata_cleaning
from Power_block import Power_block
from quadratic_losses import quadratic_losses
from Theis import Theis
import numpy as np
import os
import time
from joblib import Parallel, delayed
from plot_results import plot_map_annual_mean

pathway = "/homelocal/calculs/zuffinetti_gui/Code_python"

Regions = ['data_augmentation/Africa','data_augmentation/IGB']
Hbs_ranges = ["0_10m_0","10_20m_0","20_30m_0","30_40m_0","40_50m_0","50_100m_0","100_300m_0"]

#------------------------------------------------------------------------------
"""Type of GWPSs we want to simulate"""
pumping_system = 'PV' #'PV' 
for Region in Regions: #either "Africa" or "IGB" or "data_augmentation/IGB" or "data_augmentation/Africa"
    for Hbs_range in Hbs_ranges:

        do_you_want_save_results = 'yes' #'yes' or 'no'
        do_you_want_save_figure = 'no' #'yes' or 'no'
        #------------------------------------------------------------------------------
        """Study area"""
        
        # With geographical coordinates
        Study_area = [] # Geographical zone of the studied area within the input data maps; format: np.array or list looking like [[longitude_mini, latitude_min],[longitude_maxi, latitude_maxi]]; Can be left empty (as []) if you want to study the all region; unit = degree
        I,J = coordinate2pixel(Region,Study_area)#Considered lines and columns in the input data matrixes of the study area; format = I ==> np.array of shape I.shape[0], J ==> format = np.array of shape J.shape[0]
        
        # Directly with array coordinates
        # I = np.array([i for i in range(40,41)])
        # J = np.array([i for i in range(200,201)])
        
        #------------------------------------------------------------------------------
        """Other hyper parameters"""
        time_step = 60;#chosen temporal resolution, equal to irradiance temporal resolution when simulating PVGWPSs; unit = min
        Nbr_jour_etudies =366; #When simulating PVGWPSs, it must be lower than or equal to the number of days in irradiance data; unit = day
        dt = 60; #shutdown time when the motor-pump stops due to the water level reaching the motor-pump; must be higher than or equal to time_step; unit = min
        pumping_time_hour = 10;#Optional when pumping_system = 'PV'; number of hours of pumping per day when simulating generic GWPSs; unit = hour/day
        
        #------------------------------------------------------------------------------
        """Loading data"""
        os.chdir(f"{pathway}/Input_data/{Region}/Array_data")
        
        #------------------------------------------------------------------------------
        ## location dependent data
        print('start data loading')
        """Irradiance; Optional when pumping_system = 'Generic'; unit = W/m2"""
        with open('Gpv.txt', 'r') as f:#if data available
            shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
            array_2d = np.loadtxt(f)
            Gpv = np.flip(array_2d.reshape(shape),0).astype(np.float32)
        # Gpv = [0,0,0,0,0,0,0,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,0,0,0,0,0,0,0]#Can be hand-written if data unavailable or for theoritical studies; format = list or np.array of size Number of rows (latitude) x Number of columns (longitude) x temporal dimension if different time series have to be tried or 1 x temporal dimension if a unique time serie has to be tried; Number of rows >= I and Number of columns >= J
        
        """Temperature; Optional when pumping_system = 'Generic'; unit = °C"""
        with open('Temp.txt', 'r') as f:#if data available
            shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
            array_2d = np.loadtxt(f)
            temp = np.flip(array_2d.reshape(shape),0).astype(np.float32)
        # temp = [0,0,0,0,0,0,0,1000,1000,1000,1000,1000,1000,1000,1000,1000,1000,0,0,0,0,0,0,0]#Can be hand-written if data unavailable or for theoritical studies; format = list or np.array of size Number of rows (latitude) x Number of columns (longitude) x temporal dimension if different time series have to be tried or 1 x temporal dimension if a unique time serie has to be tried; Number of rows >= I and Number of columns >= J
        
        """static water depth; unit = m"""
        Hbs_mat = np.flip(np.loadtxt(f'Hbs_{Hbs_range}.txt', dtype=np.float32),0)#if data available
        # Hbs_mat = 10;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """saturated thickness; unit = m"""
        Hst_mat = np.flip(np.loadtxt(f'Hst_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        #Hst_mat = 100;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """depth of the motor-pump; unit = m"""
        Hmp_mat = np.flip(np.loadtxt(f'Hmp_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # Hmp_mat = Hmp(Hbs_mat,Hst_mat);#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J; Hmp must be >Hbs but <=Hbs+Hst
        
        """transmissivity; unit = m2/s"""
        T_mat = np.flip(np.loadtxt(f'Transmissivity_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        #T_mat = 0.00001;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """storativity/specific yield; between 0 and 1; unit = (-)"""
        S_mat = np.flip(np.loadtxt(f'Specific_yield_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        #S_mat = 0.1;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        
        ## Design parameter
        
        """borehole radius; unit = m"""
        rb_mat = np.flip(np.loadtxt(f'Rb_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # rb_mat = 0.1;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; unit = W"""
        Pmp0_mat = np.flip(np.loadtxt(f'Pmp0_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # Pmp0_mat = 0.2*Ppeak;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """PV modules loss coefficient; Optional when pumping_system = 'Generic'; unit = -/°C"""
        gamma_mat = np.flip(np.loadtxt(f'Gamma_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # gamma_mat = -0.4/100;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """Nominal Operating cell temperature; Optional when pumping_system = 'Generic'; unit = °C"""
        NOCT_mat = np.flip(np.loadtxt(f'NOCT_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # NOCT_mat = 44;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """Junction losses; unit = s2/m5"""
        K_mat = np.flip(np.loadtxt(f'K_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # K_mat = 1.7e4;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """borehole losses; unit = m2/s5"""
        beta_mat = np.flip(np.loadtxt(f'Beta_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # beta_mat = 5e4;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """Linear pipe losses; unit = m2/s6"""
        vu_mat = np.flip(np.loadtxt(f'Vu_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # vu_mat = 8.9e2;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """motor-pump efficiency; between 0 and 1; unit = (-)"""
        eta_mat = np.flip(np.loadtxt(f'Eta_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # eta_mat = 0.35;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        """Installed power; unit = W"""
        Ppeak_mat = np.flip(np.loadtxt(f'Ppeak_{Hbs_range}.txt', dtype=np.float32),0);#if data available
        # Ppeak_mat = Ppeak;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J
        
        
        os.chdir(f"{pathway}/GWPS_models")
        print('finished data loading')
        
        
        #------------------------------------------------------------------------------
        """Data cleaning"""
        print('start data cleaning')
        Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp = inputdata_cleaning(pumping_system, Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat,I,J, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp)#data cleaning
        P_mat = Power_block(Region, pumping_system, Ppeak_mat, eta_mat, time_step, Nbr_jour_etudies, Gpv, gamma_mat,NOCT_mat,temp, Pmp0_mat, pumping_time_hour)#Power time series supplied by the PV modules; unit = W
        lambda_mat = quadratic_losses(Hmp_mat,vu_mat,K_mat,beta_mat)#Quadratic losses coefficient lambda; unit = s2/m5
        # del eta_mat, vu_mat, K_mat, Ppeak_mat, Pmp0_mat, gamma_mat, NOCT_mat, temp, Gpv
        print('finished data cleaning')
        
        #------------------------------------------------------------------------------
        """GWPS model"""
        
        start = time.time()
        Nbrmin = Nbr_jour_etudies * 60 * 24  # in minutes
        Q_final = np.full((len(I), len(J), Nbrmin // time_step), np.nan)
        Hb_final = np.full((len(I), len(J), Nbrmin // time_step), np.nan)
        Nbrmin_arret_pompe_final = np.full((len(I), len(J)), np.nan)
        for ii in range(len(I)):
            print(str(ii+1)+'/'+str(len(I)))
            result = np.array(Parallel(n_jobs=-1)(delayed(Theis)(Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat, beta_mat, P_mat, lambda_mat,time_step, Nbrmin, ii, jj, dt) for jj in range(len(J))), dtype=object)
            Q_final[ii, :, :] = np.vstack(result[:,0])
            Nbrmin_arret_pompe_final[ii, :] = np.squeeze(np.vstack(result[:,1]))   
            Hb_final[ii, :] = np.squeeze(np.vstack(result[:,2]))     
        print(time.time() - start)
        
        Q_pw = f"{pathway}/Results_GWPS_models/{Region}/Q_{Hbs_range}.txt" # Choose where and how you want to save the final array file as a .txt file
        Nbrmin_arret_pompe_pw = f"{pathway}/Results_GWPS_models/{Region}/min_arret_pompe_{Hbs_range}.txt" # Choose where and how you want to save the final array file as a .txt file
        
        
        #------------------------------------------------------------------------------
        """Saving results"""
        
        if do_you_want_save_results == 'yes':
            with open(Q_pw, 'w') as f:
                f.write(f"{Q_final.shape}\n")
                np.savetxt(f, Q_final.reshape(-1, Q_final.shape[-1]))
            
            np.savetxt(Nbrmin_arret_pompe_pw, Nbrmin_arret_pompe_final)
        
        #------------------------------------------------------------------------------
        """Visualization of annual daily pumpable volume""" 
        import cmocean
        Vp = 24*3600*np.mean(Q_final,2) #m3/day
        saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/Vp_pbmodel_{Hbs_range}.png"
        plot_map_annual_mean(Region, saved_figure_path,Vp,cmap = cmocean.cm.ice_r,vmin=0,vmax=400, save = do_you_want_save_figure,colorbar = True)  # plot the map of annual mean abstractable groundwater volume calculated by the physics-based model; unit : m3/hour
        
        
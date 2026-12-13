#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 14:46:46 2025

@author: zuffinetti_gui
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:43:04 2024

@author: Guillaume
"""


from inputdata_cleaning import inputdata_cleaning
from Hmp import Hmp
import numpy as np
import os
from librairie_emulateur import Emulateur_complet, erreur_quantification
from coordinate2pixel import coordinate2pixel
from plot_results import plot_map_annual_mean,plot_results_for_studied_area
import dill as pickle
pathway = "/homelocal/calculs/zuffinetti_gui/Code_python"

#------------------------------------------------------------------------------
"""Type of GWPSs we want to simulate"""
pumping_system = 'PV' #'PV'
Region = 'IGB' #either "Africa" or "IGB" or "data_augmentation/IGB" or "data_augmentation/Africa"
Ppeak =100 #Optional if a map of Ppeak is available
Classifier = 'GBC' #emulator model for the motor pump stoppage forecasting model; either 'GBC' or 'MLP' or 'RFC'; format: string
Regressor = 'RFR' # #emulator model for the abstractable groundwater volume prediction model; either 'GBR' or 'MLP' or 'RFR'; format: string
do_you_want_save_results = 'no'
do_you_want_save_figure = 'no' #'yes' or 'no'
do_you_want_comparison_with_test = 'yes' #'yes' or 'no'
#------------------------------------------------------------------------------
"""Study area"""

# With geographical coordinates
Study_area = [] # Geographical zone of the studied area within the input data maps; format: np.array or list looking like [[longitude_mini, latitude_min],[longitude_maxi, latitude_maxi]]; Can be left empty (as []) if you want to study the all region; unit = degree
I,J = coordinate2pixel(Region,Study_area)#Considered lines and columns in the input data matrixes of the study area; format = I ==> np.array of shape I.shape[0], J ==> format = np.array of shape J.shape[0]

if Region == 'Africa':
    Study_location = [28.28,-29] # Optional if do_you_want_comparison_with_test == 'no'; The single location for which a time series of the flow rate is shown and compared to the test; format: np.array or list looking like [longitude, latitude]; unit = degree
elif Region == 'IGB':
    Study_location = [78,28]
# Directly with array coordinates
#I = np.array([i for i in range(200,220)])
#J = np.array([i for i in range(200,220)])

#------------------------------------------------------------------------------
"""Other hyper parameters"""
time_step = 60;#chosen temporal resolution, equal to irradiance temporal resolution when simulating PVGWPSs; unit = min
Nbr_jour_etudies = 366; #When simulating PVGWPSs, it must be lower than or equal to the number of days in irradiance data; unit = day
dt = 60; #shutdown time when the motor-pump stops due to the water level reaching the motor-pump; must be higher than or equal to time_step; unit = min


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
Hbs_mat = np.flip(np.loadtxt('Hbs.txt', dtype=np.float32),0)#if data available
# Hbs_mat = 10;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""saturated thickness; unit = m"""
Hst_mat = np.flip(np.loadtxt('Hst.txt', dtype=np.float32),0);#if data available
#Hst_mat = 100;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""depth of the motor-pump; unit = m"""
#Hmp_mat = np.flip(np.loadtxt(rf'Hmp.txt', dtype=np.float32),0);#if data available
Hmp_mat = Hmp(Hbs_mat,Hst_mat);#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J; Hmp must be >Hbs but <=Hbs+Hst

"""transmissivity; unit = m2/s"""
T_mat = np.flip(np.loadtxt('Transmissivity.txt', dtype=np.float32),0);#if data available
#T_mat = 0.00001;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""storativity/specific yield; between 0 and 1; unit = (-)"""
S_mat = np.flip(np.loadtxt('Specific_yield.txt', dtype=np.float32),0);#if data available
#S_mat = 0.1;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J


## Design parameter

"""borehole radius; unit = m"""
#rb_mat = np.flip(np.loadtxt('Rb.txt', dtype=np.float32),0);#if data available
rb_mat = 0.1;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; unit = W"""
#Pmp0_mat = np.flip(np.loadtxt('Pmp0.txt', dtype=np.float32),0);#if data available
Pmp0_mat = 0.2*Ppeak;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""PV modules loss coefficient; Optional when pumping_system = 'Generic'; unit = -/°C"""
#gamma_mat = np.flip(np.loadtxt('Gamma.txt', dtype=np.float32),0);#if data available
gamma_mat = -0.4/100;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""Nominal Operating cell temperature; Optional when pumping_system = 'Generic'; unit = °C"""
#NOCT_mat = np.flip(np.loadtxt('NOCT.txt', dtype=np.float32),0);#if data available
NOCT_mat = 44;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""Junction losses; unit = s2/m5"""
#K_mat = np.flip(np.loadtxt('K.txt', dtype=np.float32),0);#if data available
K_mat = 1.7e4;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""borehole losses; unit = m2/s5"""
#beta_mat = np.flip(np.loadtxt('Beta.txt', dtype=np.float32),0);#if data available
beta_mat = 5e4;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""Linear pipe losses; unit = m2/s6"""
#vu_mat = np.flip(np.loadtxt('Vu.txt', dtype=np.float32),0);#if data available
vu_mat = 8.9e2;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""motor-pump efficiency; between 0 and 1; unit = (-)"""
#eta_mat = np.flip(np.loadtxt('Eta.txt', dtype=np.float32),0);#if data available
eta_mat = 0.35;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J

"""Installed power; unit = W"""
#Ppeak_mat = np.flip(np.loadtxt('Ppeak.txt', dtype=np.float32),0);#if data available
Ppeak_mat = Ppeak;#Can be hand-written if data unavailable or for theoritical studies; format = integer if a single value is to be tried or list or np.array of size Number of rows (latitude) x Number of columns (longitude) if different values have to be tried; if several values have to be tried then Number of rows >= I and Number of columns >= J


os.chdir(f"{pathway}/GWPS_models")
print('finished data loading')


#------------------------------------------------------------------------------
"""Data cleaning"""
print('start data cleaning')
Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp = inputdata_cleaning(pumping_system, Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat,I,J, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp)#data cleaning
#------------------------------------------------------------------------------
"""Emulators"""
Q_eval = Emulateur_complet(pathway, Regressor,Classifier, Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp)
print('Finish emulating')
if do_you_want_save_results == 'yes':
    with open(rf"{pathway}/Results_GWPS_models/{Region}/Emulator_results/Q_dictionnaire_{Ppeak}.pkl", 'wb') as f:
        pickle.dump(Q_eval, f)
#------------------------------------------------------------------------------
"""Visualization of annual daily pumpable volume""" 
import cmocean
Vp1 = 24*np.mean(Q_eval['median'],2)#m3/day
Vp1_low = 24*np.mean(Q_eval['lower bound'],2)#m3/day
Vp1_up = 24*np.mean(Q_eval['upper bound'],2)#m3/day
saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/Vp_emulator_{Ppeak}.png" # Optional and can be left empty (as []) if do_you_want_save_figure = "no"
saved_figure_path_up = f"{pathway}/Results_GWPS_models/{Region}/Figure/Vp_emulator_up_{Ppeak}.png" # Optional and can be left empty (as []) if do_you_want_save_figure = "no"
saved_figure_path_low = f"{pathway}/Results_GWPS_models/{Region}/Figure/Vp_emulator_low_{Ppeak}.png" # Optional and can be left empty (as []) if do_you_want_save_figure = "no"
plot_map_annual_mean(Region,saved_figure_path,Vp1,cmap = cmocean.cm.ice_r,vmin=0,vmax=400, save = do_you_want_save_figure,colorbar = False) # plot the map of annual mean abstractable groundwater volume predicted by the emulator; unit : m3/hour
plot_map_annual_mean(Region,saved_figure_path_up,Vp1_up,cmap = cmocean.cm.ice_r,vmin=0,vmax=400, save = do_you_want_save_figure,colorbar = False) # plot the map of annual mean abstractable groundwater volume predicted by the emulator; unit : m3/hour
plot_map_annual_mean(Region,saved_figure_path_low,Vp1_low,cmap = cmocean.cm.ice_r,vmin=0,vmax=400, save = do_you_want_save_figure,colorbar = False) # plot the map of annual mean abstractable groundwater volume predicted by the emulator; unit : m3/hour
Vp1[Vp1<0] = np.nan

print('The median daily abstractable groundwater volume across '+Region+' predicted by the emulator is ' +str(np.nanmedian(Vp1))+" m3/day, ranging between "+str(np.nanmin(Vp1))+" m3/day to "+str(np.nanmax(Vp1))+" m3/day")


#------------------------------------------------------------------------------
"""Visualization of comparison with test dataset if you want"""   
if do_you_want_comparison_with_test == 'yes':
    
    print('Start quantifying the errors')
    with open(f"{pathway}/Results_GWPS_models/{Region}/Physics_based_results/Q_{Ppeak}.txt", 'r') as f:#if data available
        shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
        array_2d = np.loadtxt(f)
        Q_test = 3600*array_2d.reshape(shape)[:,:,0:int(Nbr_jour_etudies*24*60/time_step)] #convert in m3/hour  
    Arret_reel = np.loadtxt(f"{pathway}/Results_GWPS_models/{Region}/Physics_based_results/min_arret_pompe_{Ppeak}.txt", dtype=float)
    if len(Q_test.shape) == 3 and Q_test.shape[2]>1:
        Q_test = Q_test[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1,:]
    elif len(Q_test.shape) == 1:
        Q_test = Q_test*np.ones((len(I),len(J),Q_test.shape[0]))
        
    if Arret_reel.size > 1:
        Arret_reel = Arret_reel[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Arret_reel = Arret_reel*np.ones((len(I),len(J)))
    
    R2, NRMSE = erreur_quantification(Q_test,Q_eval['median']) #calculate the error metrics
    print('Finish quantifying the errors')
    
    Vp2 = 24*np.mean(Q_test,2)#m3/day
    Vp2[Arret_reel>0]= -1
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/Vp_pbmodel_{Ppeak}.png"
    plot_map_annual_mean(Region, saved_figure_path,Vp2,cmap = cmocean.cm.ice_r,vmin=0,vmax=400, save = do_you_want_save_figure,colorbar = False)  # plot the map of annual mean abstractable groundwater volume calculated by the physics-based model; unit : m3/hour
    Vp2[Vp2<0] = np.nan
    print('The median daily abstractable groundwater volume across '+Region+' predicted by the physics-based model is ' +str(np.nanmedian(Vp2))+" m3/day, ranging between "+str(np.nanmin(Vp2))+" m3/day to "+str(np.nanmax(Vp2))+" m3/day")
    
    
    erreur = 100*np.abs(Vp1-Vp2)/Vp1
    erreur[(Arret_reel>0)|(Vp1_low<0)]=-1 #negative value for Q_eval means stoppage has been forecasted (see 'EMulateur_complet' function in the appropriate library)
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/erreur_volume_{Ppeak}.png"
    plot_map_annual_mean(Region, saved_figure_path,erreur,cmap = cmocean.cm.amp,vmin=0,vmax=50, save = do_you_want_save_figure,colorbar = False) # plot the map of percentage of error between annual mean abstractable groundwater volume predicted by the emulator and the one calculated by the physics-based model; unit : %
    erreur[erreur<0]=np.nan
    print('The median absolute relative difference between the physics-based model and the  prediction model for abstractable groundwater volume is ' +str(np.nanmedian(erreur))+"%, ranging between "+str(np.nanmin(erreur))+"% to "+str(np.nanmax(erreur))+"%")
    
    
    Arret_reel[Arret_reel>0]= np.nan
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/arret_reel_{Ppeak}.png"
    plot_map_annual_mean(Region,saved_figure_path, Arret_reel,cmocean.cm.thermal,vmin=0,vmax=1, save = do_you_want_save_figure,colorbar = False) # plot the Binary map of pumping stoppage from the physics-based model; 0 means that at this location the pump is not likely to stop; unit : (-)
    
    
    Arret_emulateur = np.where(np.isnan(Vp1), np.nan, 0)    
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/arret_emulator_{Ppeak}.png"
    plot_map_annual_mean(Region, saved_figure_path,Arret_emulateur,cmocean.cm.thermal,vmin=0,vmax=1, save = do_you_want_save_figure,colorbar = False) # plot the Binary map of pumping stoppage from the emulator; 0 means that at this location the pump is not likely to stop; unit : (-)
    
    
    erreur_arret = np.full_like(Arret_emulateur, np.nan)  # Initialise N3 avec NaN
    erreur_arret[(Arret_emulateur == 0) & np.isnan(Arret_reel)] = 0
    erreur_arret[np.isnan(Arret_emulateur) & (Arret_reel == 0)] = 1
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/erreur_arret_{Ppeak}.png"
    plot_map_annual_mean(Region, saved_figure_path,erreur_arret,cmap = cmocean.cm.thermal_r,vmin=0,vmax=1, save = do_you_want_save_figure,colorbar = False) # plot the Binary map of pumping stoppage error between the physics-based model and the emulator; 0 means emulator predicts stoppage when the physics-based model does not predict one and 1 is the opposite. WHen the two agree, the value is nan; unit : (-)
    print('The motor pump stoppage forecasting model misclassifies ' +str(np.sum(~np.isnan(erreur_arret))/np.sum(~np.isnan(Hbs_mat))*100)+"% of locations")
    
    
    #------------------------------------------------------------------------------
    """Visualisation for one location"""
    Vp1_low[Vp1_low<0] = np.nan
    Vp1_up[Vp1_up<0] = np.nan
    saved_figure_path = f"{pathway}/Results_GWPS_models/{Region}/Figure/comparaison_1_day_{Study_location}_{Ppeak}.png"
    plot_results_for_studied_area(Region, saved_figure_path,Study_location, Q_test, Q_eval, save = do_you_want_save_figure) # plot the first day of simulation for the specified studied location; it shows the flow rate time series of the emulator and the physics-based model + interval of confidence for the emulator; unit : m3/hour
    
    # Création de la matrice résultat initialisée à NaN
    result = np.full_like(Vp2, np.nan)
    
    # Masques de validité (aucun NaN)
    valid = ~np.isnan(Vp1_low) & ~np.isnan(Vp1_up) & ~np.isnan(Vp2)
    
    # Masques de condition
    inside = valid & (Vp2 >= Vp1_low) & (Vp2 <= Vp1_up)
    below  = valid & (Vp2 < Vp1_low)
    above  = valid & (Vp2 > Vp1_up)
    
    # Application des conditions
    result[inside] = 0
    result[below]  = (Vp1_low[below] - Vp2[below]) / ((Vp1_low[below]))
    result[above]  = (Vp2[above] - Vp1_up[above]) / ((Vp1_up[above]))
    
    ratio_zero = np.sum(result == 0) / np.sum(~np.isnan(result))
    mean_nonzero = np.mean(result[(~np.isnan(result)) & (result != 0)])
    
    print(f'In {100*ratio_zero}% of locations, the physics-based solution lies in the confidence interval of the emulator')
    print(f'WHen the physics-based solution lies outside the confidence interval, the absolute relative error between the physics-based solution and its closestbranch of the interval is on average {mean_nonzero*100}%')
    
    if Region == 'Africa':
        print('AT locations where the transmissivity is 3.5e-5 m2/s,The median absolute relative difference between the physics-based model and the  prediction model for abstractable groundwater volume is ' +str(np.nanmedian(erreur[np.isclose(T_mat, 3.5e-5)]))+"%, ranging between "+str(np.nanmin(erreur[np.isclose(T_mat, 3.5e-5)]))+"% to "+str(np.nanmax(erreur[np.isclose(T_mat, 3.5e-5)]))+"%")
        print('AT locations where the static water level is 7m,The median absolute relative difference between the physics-based model and the  prediction model for abstractable groundwater volume is ' +str(np.nanmedian(erreur[np.isclose(Hbs_mat, 7)]))+"%, ranging between "+str(np.nanmin(erreur[np.isclose(Hbs_mat, 7)]))+"% to "+str(np.nanmax(erreur[np.isclose(Hbs_mat, 7)]))+"%")
        
    if Region == 'IGB':
        print('AT locations where the transmissivity is 1.4e-1 m2/s,The median absolute relative difference between the physics-based model and the  prediction model for abstractable groundwater volume is ' +str(np.nanmedian(erreur[T_mat>1.3e-1]))+"%, ranging between "+str(np.nanmin(erreur[T_mat>1.3e-1]))+"% to "+str(np.nanmax(erreur[T_mat>1.3e-1]))+"%")
        print('AT locations where the static water level is 1m,The median absolute relative difference between the physics-based model and the  prediction model for abstractable groundwater volume is ' +str(np.nanmedian(erreur[np.isclose(Hbs_mat, 1)]))+"%, ranging between "+str(np.nanmin(erreur[np.isclose(Hbs_mat, 1)]))+"% to "+str(np.nanmax(erreur[np.isclose(Hbs_mat, 1)]))+"%")
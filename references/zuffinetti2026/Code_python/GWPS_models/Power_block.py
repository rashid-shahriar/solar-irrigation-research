# -*- coding: utf-8 -*-
"""
Created on Thu Dec 12 09:16:26 2024

@author: Guillaume
"""
import numpy as np


def Power_block(Region, pumping_system, Ppeak_mat, eta_mat, time_step, Nbr_jour_etudies, Gpv = np.array([]), gamma_mat = np.array([]),NOCT_mat = np.array([]),temp = np.array([]), Pmp0_mat = np.array([])):

## PV power block 
# builds the power time series supplied by the pumping system

#------------------------------------------------------------------------------
# Input data:

# Region = Geographical zone of the whole input data maps; format: 'Region';
# pumping_system = 'PV' 
# Gpv = irradiance time serie; Optional when pumping_system = 'Generic'; format = np.array of shape Gpv.shape[0]xGpv.shape[1]xGpv.shape[2]; unit = W/m2
# Ppeak_mat = Installed power of the pumping system; format = np.array of shape Ppeak_mat.shape[0]xPpeak_mat.shape[1]; unit = W
# gamma_mat = PV modules loss coefficient; Optional when pumping_system = 'Generic'; format = np.array of shape gamma_mat.shape[0]xgamma_mat.shape[1]; unit = -/°C
# NOCT_mat = PV modules NOminal Operating cell temperature; Optional when pumping_system = 'Generic'; format = np.array of shape NOCT_mat.shape[0]xNOCT_mat.shape[1]; unit = °C
# temp = ambiant temperature time serie; Optional when pumping_system = 'Generic'; format = np.array of shape temp.shape[0]xtemp.shape[1]xtemp.shape[2]; unit = °C
# Pmp0_mat = minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; format = np.array of shape Pmp0_mat.shape[0]xPmp0_mat.shape[1]; unit = W
# eta_mat = motor-pump efficiency; between 0 and 1; format = np.array of shape eta_mat.shape[0]xeta_mat.shape[1]; unit = (-)
# time_step = chosen temporal resolution; unit = min; format = integer
# Nbr_jour_etudies = Number of Pumping days considered for the simulation; unit = day; format = integer

#------------------------------------------------------------------------------
# Output data

# P_mat = Power supply time serie; format = np.array of shape eta_mat.shape[0]xeta_mat.shape[1]xint(np.round(Nbr_jour_etudies*60*24/time_step)); unit = W

#------------------------------------------------------------------------------
    if Region == 'Africa' or Region =="data_augmentation/Africa":
        Nbr_jour_Gpv = 366
    elif Region == 'IGB' or Region =="data_augmentation/IGB":
        Nbr_jour_Gpv = 366
    else:
        raise ValueError('The specified region is not available')

## ensure good format
    eta_mat = np.array(eta_mat)
    Ppeak_mat = np.array(Ppeak_mat)
    Pmp0_mat = np.array(Pmp0_mat)
    gamma_mat = np.array(gamma_mat)
    NOCT_mat = np.array(NOCT_mat)
    Gpv = np.array(Gpv)
    temp = np.array(temp)


#------------------------------------------------------------------------------
    P_mat = np.empty((eta_mat.shape[0],eta_mat.shape[1],int(np.round(Nbr_jour_etudies*60*24/time_step))))
    P_mat[:] = np.nan

#------------------------------------------------------------------------------
## Pumping_system = 'PV'
    if pumping_system == 'PV' and Gpv.size == 0:
        raise ValueError('Gpv is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and temp.size == 0:
        raise ValueError('temperature is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and gamma_mat.size == 0:
        raise ValueError('gamma_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and NOCT_mat.size == 0:
        raise ValueError('NOCT_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and Pmp0_mat.size == 0:
        raise ValueError('Pmp0_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and Gpv.size != 0 and temp.size != 0 and gamma_mat.size != 0 and NOCT_mat.size != 0 and Pmp0_mat.size != 0:
        k_values = np.arange(int(np.round(Nbr_jour_etudies * 60 * 24 / time_step)))
        indices = (k_values * time_step / (Nbr_jour_Gpv * 24 * 60 / Gpv.shape[2])).astype(int)


        Gpv_scaled = Gpv[:, :, indices]
        temp_scaled = temp[:,:,indices]
        Pmp_threshold = Pmp0_mat[:, :, None]  # Ajout d'une dimension pour le broadcast
        condition = Gpv_scaled * Ppeak_mat[:, :, None]*(1+gamma_mat[:,:,None]*(temp_scaled+((NOCT_mat[:,:,None]-20)/800)*Gpv_scaled -25)) / 1000 <= Pmp_threshold        
        P_mat = np.where(condition, 0, Gpv_scaled * Ppeak_mat[:, :, None]*(1+gamma_mat[:,:,None]*(temp_scaled+((NOCT_mat[:,:,None]-20)/800)*Gpv_scaled -25))*eta_mat[:,:,None] / 1000)
        

        
    return P_mat




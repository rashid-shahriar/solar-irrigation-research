# -*- coding: utf-8 -*-
"""
Created on Thu Dec 12 10:57:54 2024

@author: Guillaume
"""
import numpy as np
def inputdata_cleaning(pumping_system, Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,nu_mat,beta_mat,eta_mat,Ppeak_mat,I,J, Pmp0_mat = np.array([]),gamma_mat = np.array([]), NOCT_mat = np.array([]),Gpv = np.array([]),temp = np.array([])):
## INPUTDATA_CLEANING 
# removes the data out of the study area if mapped data are available or replicate the value to match the format of the mapped data if a single value is given

#------------------------------------------------------------------------------
# Input data:

# Hbs_mat = static water depth between the ground level to the saturated zone; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = m
# Hst_mat = saturated thickness of the aquifer; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = m
# Hmp_mat = motor-pump depth between the ground level to the motor-pump; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = m
# T_mat = aquifer transmissivity; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = m2/s
# S_mat = storativity/specific yield; between 0 and 1; np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = (-)
# rb_mat = borehole radius; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = m
# Pmp0_mat = minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = W
# gamma_mat = PV modules loss coefficient; Optional when pumping_system = 'Generic'; format = np.array of shape gamma_mat.shape[0]xgamma_mat.shape[1]; unit = -/°C
# NOCT_mat = PV modules NOminal Operating cell temperature; Optional when pumping_system = 'Generic'; format = np.array of shape NOCT_mat.shape[0]xNOCT_mat.shape[1]; unit = °C
# temp = ambiant temperature time serie; Optional when pumping_system = 'Generic'; format = np.array of shape temp.shape[0]xtemp.shape[1]xtemp.shape[2]; unit = °C
# K_mat = Junction losses; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = s2/m5
# nu_mat = Linear pipe losses; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = s2/m6
# beta_mat = borehole losses coefficient; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = s2/m5
# eta_mat = motor-pump efficiency; between 0 and 1; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = (-) 
# Ppeak_mat = Installed power; format = np.array of size Extent_original if mapped data is available or integer if mapped data not available; unit = W
# Gpv = Irradiance; Optional when pumping_system = 'Generic'; format = np.array of size Extent_original*(Nbr_jour_Gpv*24*60/time_step) if mapped data is available or np.array of length (Nbr_jour_Gpv*24*60/time_step) if mapped data not available; unit = W/m2

# I = COnsidered lines in the input data matrixes of the study area; which corresponds to the latitude; format = np.array of shape I.shape[0]
# J = COnsidered columns in the input data matrixes of the study area; which corresponds to the longitude; format = np.array of shape J.shape[0]


#------------------------------------------------------------------------------
# Output data

# Hbs_mat = static water depth between the ground level to the saturated zone; format = np.array of size len(I)xlen(J); unit = m
# Hst_mat = saturated thickness of the aquifer; format = np.array of size len(I)xlen(J); unit = m
# Hmp_mat = motor-pump depth between the ground level to the motor-pump; format = np.array of size len(I)xlen(J); unit = m
# T_mat = aquifer transmissivity; format = np.array of size len(I)xlen(J); unit = m2/s
# S_mat = storativity/specific yield; between 0 and 1; format = np.array of size len(I)xlen(J); unit = (-)
# rb_mat = borehole radius; format = np.array of size len(I)xlen(J); unit = m
# Pmp0_mat = minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; format = np.array of size len(I)xlen(J); unit = W
# gamma_mat = PV modules loss coefficient; Optional when pumping_system = 'Generic'; format = np.array of shape len(I)xlen(J); unit = -/°C
# NOCT_mat = PV modules NOminal Operating cell temperature; Optional when pumping_system = 'Generic'; format = np.array of shape len(I)xlen(J); unit = °C
# temp = ambiant temperature time serie; Optional when pumping_system = 'Generic'; format = np.array of size len(I)xlen(J)x(Nbr_jour_Gpv*24*60/time_step); unit = °C
# K_mat = Junction losses; format = np.array of size len(I)xlen(J); unit = s2/m5
# nu_mat = Linear pipe losses; format = np.array of size len(I)xlen(J); unit = s2/m6
# beta_mat = borehole losses coefficient; format = np.array of size len(I)xlen(J); unit = s2/m5
# eta_mat = motor-pump efficiency; between 0 and 1; format = np.array of size len(I)xlen(J); unit = (-) 
# Ppeak_mat = Installed power; format = np.array of size len(I)xlen(J); unit = W
# Gpv = Irradiance; Optional when pumping_system = 'Generic'; format = np.array of size len(I)xlen(J)x(Nbr_jour_Gpv*24*60/time_step); unit = W/m2

#------------------------------------------------------------------------------
## ensure good format
    Hbs_mat = np.array(Hbs_mat)
    Hst_mat = np.array(Hst_mat)
    Hmp_mat = np.array(Hmp_mat)
    T_mat = np.array(T_mat)
    S_mat = np.array(S_mat)
    rb_mat = np.array(rb_mat)
    K_mat = np.array(K_mat)
    nu_mat = np.array(nu_mat)
    beta_mat = np.array(beta_mat)
    eta_mat = np.array(eta_mat)
    Ppeak_mat = np.array(Ppeak_mat)
    I = np.array(I)
    J = np.array(J)
    Pmp0_mat = np.array(Pmp0_mat)
    gamma_mat = np.array(gamma_mat)
    NOCT_mat = np.array(NOCT_mat)
    Gpv = np.array(Gpv)
    temp = np.array(temp)

#------------------------------------------------------------------------------    

    if pumping_system == 'PV' and Gpv.size == 0:
        raise ValueError('Gpv is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and gamma_mat.size == 0:
        raise ValueError('gamma_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and Pmp0_mat.size == 0:
        raise ValueError('Pmp0_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and NOCT_mat.size == 0:
        raise ValueError('NOCT_mat is needed when simulating PVGWPS')
    elif pumping_system == 'PV' and temp.size == 0:
        raise ValueError('temperature is needed when simulating PVGWPS')

    
    
    if len(Gpv.shape) == 3 and Gpv.shape[2]>1:
        Gpv = Gpv[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1,:]
    elif len(Gpv.shape) == 1:
        Gpv = Gpv*np.ones((len(I),len(J),Gpv.shape[0]))
    else:
        raise ValueError('wrong format for Gpv')
        
    if len(temp.shape) == 3 and temp.shape[2]>1:
        temp = temp[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1,:]
    elif len(temp.shape) == 1:
        temp = temp*np.ones((len(I),len(J),temp.shape[0]))
    else:
        raise ValueError('wrong format for temperature')


    
    if Hbs_mat.size > 1:
        Hbs_mat = Hbs_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Hbs_mat = Hbs_mat*np.ones((len(I),len(J)))

    
    if Hst_mat.size > 1:
        Hst_mat = Hst_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Hst_mat = Hst_mat*np.ones((len(I),len(J)))
        
    
    if Hmp_mat.size > 1:
        Hmp_mat = Hmp_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Hmp_mat = Hmp_mat*np.ones((len(I),len(J)))
    
    
    if T_mat.size > 1:
        T_mat = T_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        T_mat = T_mat*np.ones((len(I),len(J)))
    
    
    if S_mat.size > 1:
        S_mat = S_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        S_mat = S_mat*np.ones((len(I),len(J)))
    
    
    if rb_mat.size > 1:
        rb_mat = rb_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        rb_mat = rb_mat*np.ones((len(I),len(J)))
    
    
    if Pmp0_mat.size > 1:
        Pmp0_mat = Pmp0_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Pmp0_mat = Pmp0_mat*np.ones((len(I),len(J)))
    
        
    if eta_mat.size > 1:
        eta_mat = eta_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        eta_mat = eta_mat*np.ones((len(I),len(J)))
    
    
    if gamma_mat.size > 1:
        gamma_mat = gamma_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        gamma_mat = gamma_mat*np.ones((len(I),len(J)))
        
    if NOCT_mat.size > 1:
        NOCT_mat = NOCT_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        NOCT_mat = NOCT_mat*np.ones((len(I),len(J)))
    
    
    if beta_mat.size > 1:
        beta_mat = beta_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        beta_mat = beta_mat*np.ones((len(I),len(J)))
    
    
    if K_mat.size > 1:
        K_mat = K_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        K_mat = K_mat*np.ones((len(I),len(J)))
    
    
    if nu_mat.size > 1:
        nu_mat = nu_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        nu_mat = nu_mat*np.ones((len(I),len(J)))
    
    
    if Ppeak_mat.size > 1:
        Ppeak_mat = Ppeak_mat[I[0]:I[len(I)-1]+1,J[0]:J[len(J)-1]+1]
    else:
        Ppeak_mat = Ppeak_mat*np.ones((len(I),len(J)))


    return Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,nu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv, temp
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 12 10:43:39 2024

@author: Guillaume
"""
import numpy as np
def quadratic_losses(Hmp_mat,nu_mat,K_mat,beta_mat):

## QUADRATIC LOSSES
# calculates the quadratic losses coefficient lambda

#------------------------------------------------------------------------------
# Input data:

# Hmp_mat = motor-pump depth between the ground level to the motor-pump; format = np.array of shape Hmp_mat.shape[0]xHmp_mat.shape[1]; unit = m
# nu_mat = Linear pipe losses; format = np.array of shape nu_mat.shape[0]xnu_mat.shape[1]; unit = s2/m6
# K_mat = Junction losses; format = np.array of shape K_mat.shape[0]xK_mat.shape[1]; unit = s2/m5
# beta_mat = borehole losses coefficient; format = np.array of shape beta_mat.shape[0]xbeta_mat.shape[1]; unit = s2/m5

#------------------------------------------------------------------------------
# Output data

# lambda_mat = Quadratic losses coefficient lambda; format = np.array of shape lambda_mat.shape[0]xlambda_mat.shape[1]; unit = s2/m5

#------------------------------------------------------------------------------
## ensure good format
    Hmp_mat = np.array(Hmp_mat)
    K_mat = np.array(K_mat)
    nu_mat = np.array(nu_mat)
    beta_mat = np.array(beta_mat)

#------------------------------------------------------------------------------
           
    lambda_mat = nu_mat*Hmp_mat + K_mat + beta_mat
    return lambda_mat


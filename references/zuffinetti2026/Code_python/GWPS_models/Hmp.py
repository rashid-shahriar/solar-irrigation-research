# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 16:12:15 2025

@author: guillaume
"""
import numpy as np

def Hmp(Hbs_mat, Hst_mat):
    Hbs_mat = np.array(Hbs_mat)
    Hst_mat = np.array(Hst_mat)
    Hmp_mat = Hbs_mat + np.where(Hst_mat > 60, 60, Hst_mat)
    
    return Hmp_mat

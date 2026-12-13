# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 15:43:20 2024

@author: Guillaume
"""
import numpy as np
def coordinate2pixel(Region,Study_area):
    
## GEO2PIXEL 
    # it converts the geographical coordinates of the study area (originally in degree) in pixel coordinates to work with matrixes
    
    #--------------------------------------------------------------------------
    # Input data:
    
    # Region = Geographical zone of the whole input data maps; format: string;
    # Study_area = Geographical zone of the studied area within the input data maps; format: np.array [[longitude_mini, latitude_min],[longitude_maxi, latitude_maxi]]; unit = degree
    
    
#------------------------------------------------------------------------------
    # Output data
    
    # I = COnsidered lines in the input data matrixes of the study area; which corresponds to the latitude; format = np.array of shape I.shape[0]
    # J = COnsidered columns in the input data matrixes of the study area; which corresponds to the longitude; format = np.array of shape J.shape[0]

#------------------------------------------------------------------------------
## ensure good format
    if Region == 'Africa' or Region =="data_augmentation/Africa":
        Extent_original = np.array([[-20.1,-37.1],[53.9,39.9]])
        pixel_size = 0.25
    elif Region == 'IGB' or Region =="data_augmentation/IGB":
        Extent_original = np.array([[72.05,21.05],[96.95,33.95]])
        pixel_size = 0.1
    else:
        raise ValueError('The specified region is not available')

    
    Study_area = np.array(Study_area)
    if Study_area.size == 0:
        Study_area = Extent_original
        
    if Study_area[0,0]<Extent_original[0,0] or Study_area[0,1]<Extent_original[0,1] or Study_area[1,0]>Extent_original[1,0] or Study_area[1,1]>Extent_original[1,1]:
        if Region == 'Africa' or Region =="data_augmentation/Africa":
            raise ValueError('Study area outside the specified region: the longitude should be between -20.1 and 53.9 degree and the latitude should be between -37.1 and 39.9 degree')
        elif Region == 'IGB' or Region =="data_augmentation/IGB":                
            raise ValueError('Study area outside the specified region: the longitude should be between 72.05 and 96.95 degree and the latitude should be between 21.05 and 33.95 degree')
#------------------------------------------------------------------------------    

    # does not work if exactly on the border of the original input maps
    if Study_area[0][0] == Extent_original[0][0]:
        Study_area[0][0] = Extent_original[0][0]+1e-10
    elif Study_area[0][0] == Extent_original[1][0]:
        Study_area[0][0] = Extent_original[1][0]-1e-10
    
    
    if Study_area[1][0] == Extent_original[0][0]:
        Study_area[1][0] = Extent_original[0][0]+1e-10
    elif Study_area[1][0] == Extent_original[1][0]:
        Study_area[1][0] = Extent_original[1][0]-1e-10
        
        
    if Study_area[0][1] == Extent_original[0][1]:
        Study_area[0][1] = Extent_original[0][1]+1e-10
    elif Study_area[0][1] == Extent_original[1][1]:
        Study_area[0][1] = Extent_original[1][1]-1e-10
      
    
    if Study_area[1][1] == Extent_original[0][1]:
        Study_area[1][1] = Extent_original[0][1]+1e-10
    elif Study_area[1][1] == Extent_original[1][1]:
        Study_area[1][1] = Extent_original[1][1]-1e-10
    
##-----------------------------------------------------------------------------
    I=np.array([i for i in range(round((Study_area[0][1]+pixel_size/2-np.round(Extent_original[0][1],6))/pixel_size)-1,round((Study_area[1][1]+pixel_size/2-np.round(Extent_original[0][1],6))/pixel_size))])
    J=np.array([i for i in range(round((Study_area[0][0]+pixel_size/2-np.round(Extent_original[0][0],6))/pixel_size)-1,round((Study_area[1][0]+pixel_size/2-np.round(Extent_original[0][0],6))/pixel_size))])
    return I,J
    
  
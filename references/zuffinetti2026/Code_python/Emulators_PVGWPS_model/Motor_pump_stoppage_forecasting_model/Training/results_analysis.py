# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 18:03:34 2025

@author: guillaume
"""
import numpy as np
import time

def testing_GBC(X_test, model):
# Get the results of the gradient boosting classifier with the testing dataset

#Input ------------------------------------------------------------------------
    #X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    #model: trained emulator model; format: model
    
# Output ----------------------------------------------------------------------
    #y_pred: results of the gradient boosting classifier when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
 #-----------------------------------------------------------------------------       
    
    start = time.time()  
    y_pred = model.predict(X_test) 
    end = time.time()
    print(end - start) 
    return y_pred


# -----------------------------------------------------------------------------
def testing_RFC(X_test, model):
# Get the results of the random forest classifier with the testing dataset

#Input ------------------------------------------------------------------------
    #X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    #model: trained emulator model; format: model
    
# Output ----------------------------------------------------------------------
    #y_pred: results of the gradient boosting classifier when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
 #-----------------------------------------------------------------------------       
    start = time.time()  
    y_pred = model.predict(X_test) 
    end = time.time()
    print(end - start)    
    return y_pred


# -----------------------------------------------------------------------------
def testing_MLP(model, X_test):
# Get the results of the MLP with the testing dataset

#Input ------------------------------------------------------------------------
    #X_test: input dataset for testing; format: 2D torch.type in shape ((1-train_ratio*Number of pixel studied)*number of features)
    #model: trained emulator model; format: model
    
# Output ----------------------------------------------------------------------
    #y_pred: results of the MLP when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
 #-----------------------------------------------------------------------------    
    start = time.time()
    y_eval = model.forward(X_test)
    y_pred = np.round(y_eval.detach().numpy())
    end=time.time()
    print(end-start)
    return y_pred



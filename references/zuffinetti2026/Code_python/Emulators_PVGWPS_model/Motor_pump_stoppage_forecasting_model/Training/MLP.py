# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 12:32:51 2025

@author: guillaume
"""

import numpy as np
import os
from data_cleaning import initial_data_cleaning, Normalization, final_input_data_processing_before_training_pytorch
from plot_results import plot_confusion_matrixes, distribution_stoppage_duration_when_error_pytorch
from pytorch_modules import MultiLayerPerceptron
from results_analysis import testing_MLP
import dill as pickle
# Hyper parameters ------------------------------------------------------------
pathway = "/home/calculs/zuffinetti_gui/Code_python" #path to the folder containing all the codes
fz = 20 #font size for plots; format: float
random_state = 1 #fixed random seed to ensure reproducibility; format: integer
np.random.seed(random_state)

train_ratio = 0.7 #percentage of data used for training, the rest being used for testing; must be between 0 and 1; unit: (-)
learning_rate = 0.01 #learning rate for the backpropagation when training the MLP; format: float
num_epochs = 1500 #Number fo epochs when training the MLP; format: integer
nb_neurons_l1 = 50 #number of neurons in the first hidden layer of the MLP; format: integer
nb_neurons_l2 = 50 #number of neurons in the second hidden layer of the MLP; format: integer
nb_neurons_l3 = 50 #number of neurons in the third hidden layer of the MLP; format: integer
interval_Hbs = "0_300m_0"

# Loading data-----------------------------------------------------------------
os.chdir(f"{pathway}/Input_data")

"""Irradiance; unit = W/m2"""
    
with open('Africa/Array_data/Gpv.txt', 'r') as f:
    shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
    array_2d = np.loadtxt(f)
    G_Africa = np.flip(array_2d.reshape(shape),0)
    
with open('IGB/Array_data/Gpv.txt', 'r') as f:
    shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
    array_2d = np.loadtxt(f)
    G_IGB = np.flip(array_2d.reshape(shape),0)
    
"""Temperature; unit = °C"""
    
with open('Africa/Array_data/Temp.txt', 'r') as f:
    shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
    array_2d = np.loadtxt(f)
    Temp_Africa = np.flip(array_2d.reshape(shape),0)
    
with open('IGB/Array_data/Temp.txt', 'r') as f:
    shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
    array_2d = np.loadtxt(f)
    Temp_IGB = np.flip(array_2d.reshape(shape),0)

os.chdir(f"{pathway}/Input_data/data_augmentation")  
"""static water depth; unit = m"""
Hbs_Africa = np.flip(np.loadtxt('Africa/Array_data/Hbs_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
Hbs_IGB = np.flip(np.loadtxt('IGB/Array_data/Hbs_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""saturated thickness; unit = m"""
Hst_Africa = np.flip(np.loadtxt('Africa/Array_data/Hst_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
Hst_IGB = np.flip(np.loadtxt('IGB/Array_data/Hst_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""depth of the motor-pump; unit = m"""
Hmp_Africa = np.flip(np.loadtxt('Africa/Array_data/Hmp_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
Hmp_IGB = np.flip(np.loadtxt('IGB/Array_data/Hmp_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""transmissivity; unit = m2/s"""
T_Africa = np.flip(np.loadtxt('Africa/Array_data/Transmissivity_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
T_IGB = np.flip(np.loadtxt('IGB/Array_data/Transmissivity_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""storativity/specific yield; between 0 and 1; unit = (-)"""
S_Africa = np.flip(np.loadtxt('Africa/Array_data/Specific_yield_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
S_IGB = np.flip(np.loadtxt('IGB/Array_data/Specific_yield_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""borehole radius; unit = m"""
rb_Africa = np.flip(np.loadtxt('Africa/Array_data/Rb_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
rb_IGB = np.flip(np.loadtxt('IGB/Array_data/Rb_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""minimum starting power of the motor-pump; Optional when pumping_system = 'Generic'; unit = W"""
Pmp0_Africa = np.flip(np.loadtxt('Africa/Array_data/Pmp0_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
Pmp0_IGB = np.flip(np.loadtxt('IGB/Array_data/Pmp0_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""PV modules loss coefficient; Optional when pumping_system = 'Generic'; unit = -/°C"""
gamma_Africa = np.flip(np.loadtxt('Africa/Array_data/Gamma_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
gamma_IGB = np.flip(np.loadtxt('IGB/Array_data/Gamma_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""Nominal Operating cell temperature; Optional when pumping_system = 'Generic'; unit = °C"""
NOCT_Africa = np.flip(np.loadtxt('Africa/Array_data/NOCT_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
NOCT_IGB = np.flip(np.loadtxt('IGB/Array_data/NOCT_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""Junction losses; unit = s2/m5"""
K_Africa = np.flip(np.loadtxt('Africa/Array_data/K_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
K_IGB = np.flip(np.loadtxt('IGB/Array_data/K_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""borehole losses; unit = m2/s5"""
beta_Africa = np.flip(np.loadtxt('Africa/Array_data/Beta_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
beta_IGB = np.flip(np.loadtxt('IGB/Array_data/Beta_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""Linear pipe losses; unit = m2/s6"""
nu_Africa = np.flip(np.loadtxt('Africa/Array_data/Vu_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
nu_IGB = np.flip(np.loadtxt('IGB/Array_data/Vu_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""motor-pump efficiency; between 0 and 1; unit = (-)"""
eta_Africa = np.flip(np.loadtxt('Africa/Array_data/Eta_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
eta_IGB = np.flip(np.loadtxt('IGB/Array_data/Eta_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

"""Installed power; unit = W"""
Ppeak_Africa = np.flip(np.loadtxt('Africa/Array_data/Ppeak_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)
Ppeak_IGB = np.flip(np.loadtxt('IGB/Array_data/Ppeak_'+interval_Hbs+'.txt', dtype=float),0).reshape(-1,1)

os.chdir(f"{pathway}/Results_GWPS_models/data_augmentation")
"""Number of minutes the motor-pump had to stop; unit = min"""
Nb_min_arret_pompe_Africa = np.loadtxt('Africa/min_arret_pompe_'+interval_Hbs+'.txt', dtype=float).reshape(-1,1)
Nb_min_arret_pompe_IGB = np.loadtxt('IGB/min_arret_pompe_'+interval_Hbs+'.txt', dtype=float).reshape(-1,1)



os.chdir(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Training")
# Data cleaning ---------------------------------------------------------------
P, P_max, P_mean, Wc, lamb, Hmp, Hbs, Hst, T, S, Pmp0, rb, gamma,NOCT, nu, K, beta, Binary_arret_pompe, Nb_min_arret_pompe = initial_data_cleaning(
                                                                                                                                             G_Africa,G_IGB,  
                                                                                                                                             Temp_Africa,Temp_IGB,
                                                                                                                                             Hbs_Africa,Hbs_IGB,                                                                                                                                             
                                                                                                                                             Hst_Africa,Hst_IGB,                                                                                                                        
                                                                                                                                             Hmp_Africa,Hmp_IGB,
                                                                                                                                             T_Africa,T_IGB,
                                                                                                                                             S_Africa,S_IGB,
                                                                                                                                             rb_Africa,rb_IGB,                         
                                                                                                                                             Pmp0_Africa,Pmp0_IGB,                                                                                                                                             
                                                                                                                                             gamma_Africa,gamma_IGB, 
                                                                                                                                             NOCT_Africa,NOCT_IGB,
                                                                                                                                             K_Africa,K_IGB,                                                                                                                                             
                                                                                                                                             beta_Africa,beta_IGB,                                                                                                                                             
                                                                                                                                             nu_Africa,nu_IGB,                                                                                                                                            
                                                                                                                                             eta_Africa,eta_IGB,                                                                                                                                            
                                                                                                                                             Ppeak_Africa,Ppeak_IGB,                                                                                                                                            
                                                                                                                                             Nb_min_arret_pompe_Africa,Nb_min_arret_pompe_IGB                                                                                                                                             
                                                                                                                                                                                                                                                                                         
                                                                                                                                             ) #it removes the NaN values and put the data in the good format for the Random Forest Regressor to use them
del G_Africa,G_IGB,Temp_Africa,Temp_IGB,Hbs_Africa,Hbs_IGB,Hst_Africa,Hst_IGB,Hmp_Africa,Hmp_IGB,T_Africa,T_IGB,S_Africa,S_IGB,rb_Africa,rb_IGB,Pmp0_Africa,Pmp0_IGB,gamma_Africa,gamma_IGB,NOCT_Africa,NOCT_IGB,K_Africa,K_IGB,beta_Africa,beta_IGB,nu_Africa,nu_IGB,eta_Africa,eta_IGB,Ppeak_Africa,Ppeak_IGB,Nb_min_arret_pompe_Africa,Nb_min_arret_pompe_IGB
print('Finish data loading')
# Normalisation ---------------------------------------------------------------
features_dictionnaire = {'H$_{b,s}$':Hbs, 'W$_{c}$':Wc, '$\lambda$':lamb, 'T':T,'H$_{mp}$-H$_{b,s}$':Hmp, 'S$_{y}$':S, 'P$_{mp0}$':Pmp0, '$\nu$':nu, 'K':K, '$\beta$':beta, 'H$_{st}$':Hst, 'r$_{b}$':rb, 'P$_{max}$':P_max,'P$_{mean}$':P_mean, 'Binary_arret_pompe':Binary_arret_pompe, 'Nb_min_arret_pompe':Nb_min_arret_pompe}
scaler_dictionnaire, features_scaled_dictionnaire = Normalization(features_dictionnaire) #normalization of the features to unbiased the training process; scaler_dictionnaire contains the normalization parameters; features_scaled_dictionnaire contains the normalized features

# Creation of training and testing datasets -----------------------------------
feature_names = ['P$_{max}$',
                 # 'P$_{mean}$',
                 'H$_{b,s}$',
                 'T',
                 'H$_{mp}$-H$_{b,s}$',
                 #'S$_{y}$',
                 'W$_{c}$',
                 '$\lambda$',
                 'H$_{st}$',
                 #'r$_{b}$',
                 # 'P$_{mp0}$',
                 #'$\nu$',
                 #'K',
                 #'$\beta$'
                 ] # feature_names contains the features we want the emulator to train with

output_names = ['Binary_arret_pompe'] #outputs of the emulator

X, y, X_train, X_test, y_train, y_test = final_input_data_processing_before_training_pytorch(feature_names, output_names,features_scaled_dictionnaire, train_ratio, random_state) # X and y are the inputs and the output respectively; each is then split in 2 to have a dataset for training and a dataset for testing

# Training of MLP -------------------------------------------------------------
model = MultiLayerPerceptron(X_train,y_train,nb_neurons_l1, nb_neurons_l2,nb_neurons_l3, learning_rate, num_epochs)

# Testing the model and plot the confusion matrixes ---------------------------
y_pred = testing_MLP(model, X_test)
plot_confusion_matrixes(y_test.detach().numpy(),y_pred)

#Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop
final_figure = f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Figure/MLP_"+interval_Hbs+'_'
Nb_min_erreur = distribution_stoppage_duration_when_error_pytorch(X, X_test, features_dictionnaire, y_pred, y_test, fz,final_figure) #Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop; unit: minute; format: list
print(np.quantile(Nb_min_erreur,0.5))
# Saving the model and the scaler_dictionnaire for future usage ---------------
with open(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Trained_model/MLP_"+interval_Hbs+".pkl", 'wb') as f:
    pickle.dump(model, f)
    
with open(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Trained_model/scaler_dictionnaire_MLP_"+interval_Hbs+".pkl", 'wb') as f:
    pickle.dump(scaler_dictionnaire, f)
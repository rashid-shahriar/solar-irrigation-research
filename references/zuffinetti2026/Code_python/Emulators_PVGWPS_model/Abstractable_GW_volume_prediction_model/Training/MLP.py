# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 15:33:09 2025

@author: guillaume
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 14:10:26 2025

@author: guillaume
"""

import numpy as np
import os
from data_cleaning import initial_data_cleaning, Normalization, final_input_data_processing_before_training_pytorch
from Machine_learning_models import MultiLayerPerceptron_Quantile
from plot_results import plot_R2_distribution, plot_results_for_studied_pixel
from results_analysis import get_test_and_eval_MLP, error_quantification
import dill as pickle


# Hyper parameters ------------------------------------------------------------
pathway = "/home/calculs/zuffinetti_gui/Code_python" #path to the folder containing all the codes
fz = 20 #font size for plots; format: integer
random_state = 42 #fixed random seed to ensure reproducibility; format: integer
np.random.seed(random_state)
interval_confiance = 95

train_ratio = 0.7 #percentage of data used for training, the rest being used for testing; must be between 0 and 1; unit: (-)
num_epochs = 1000 #Number fo epochs when training the MLP; format: integer
nb_neurons_l1 = 50 #number of neurons in the first hidden layer of the MLP; format: integer
nb_neurons_l2 = 50 #number of neurons in the second hidden layer of the MLP; format: integer
nb_neurons_l3 = 50 #number of neurons in the third hidden layer of the MLP; format: integer
nb_neurons_l4 = 50 #number of neurons in the fourth hidden layer of the MLP; format: integer
learning_rate = 0.01 #learning rate for the backpropagation when training the MLP; format: float

ranges = ["0_10m_0","10_20m_0","20_30m_0","30_40m_0","40_50m_0","50_100m_0","100_300m_0"]

for interval_Hbs in ranges:
    print(interval_Hbs)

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
    
    
    """Flow rate; unit = m3/s"""
    with open('Africa/Q_'+interval_Hbs+'.txt', 'r') as f:
        shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
        array_2d = np.loadtxt(f)
        q_Africa = array_2d.reshape(shape)
        
    with open('IGB/Q_'+interval_Hbs+'.txt', 'r') as f:
        shape = tuple(map(int, f.readline().strip()[1:-1].split(',')))
        array_2d = np.loadtxt(f)
        q_IGB = array_2d.reshape(shape)
    
    
    
    os.chdir(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Training")
    # Data cleaning ---------------------------------------------------------------
    P,Q_hourly, P_max, P_mean, Wc, lamb, Hmp, Hbs, Hst, T, S, Pmp0, rb, gamma,NOCT, nu, K, beta, R2, Nb_min_arret_pompe, a_reg, b_reg = initial_data_cleaning(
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
                                                                                                                                                 Nb_min_arret_pompe_Africa,Nb_min_arret_pompe_IGB,
                                                                                                                                                 q_Africa,q_IGB
                                                                                                                                                                                                                                                                                             
                                                                                                                                                 ) #it removes the NaN values and put the data in the good format for the Random Forest Regressor to use them
    del G_Africa,G_IGB,q_Africa,q_IGB,Temp_Africa,Temp_IGB,Hbs_Africa,Hbs_IGB,Hst_Africa,Hst_IGB,Hmp_Africa,Hmp_IGB,T_Africa,T_IGB,S_Africa,S_IGB,rb_Africa,rb_IGB,Pmp0_Africa,Pmp0_IGB,gamma_Africa,gamma_IGB,NOCT_Africa,NOCT_IGB,K_Africa,K_IGB,beta_Africa,beta_IGB,nu_Africa,nu_IGB,eta_Africa,eta_IGB,Ppeak_Africa,Ppeak_IGB,Nb_min_arret_pompe_Africa,Nb_min_arret_pompe_IGB
    print('Finish data loading')
    print(np.quantile(R2,0.1)) # to actually see the linear relationship between the power supply and flow rate time-series
    
    final_figure = f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Figure/MLP_"+interval_Hbs+'_'
    plot_R2_distribution(R2,fz,final_figure) # to actually see the linear relationship between the power supply and flow rate time-series
    
    # Normalisation ---------------------------------------------------------------
    features_dictionnaire = {'H$_{b,s}$':Hbs, 'W$_{c}$':Wc, '$\lambda$':lamb, 'T':T,'H$_{mp}$-H$_{b,s}$':Hmp, 'S$_{y}$':S, 'P$_{mp0}$':Pmp0, '$\nu$':nu, 'K':K, '$\beta$':beta, 'H$_{st}$':Hst, 'r$_{b}$':rb, 'P$_{max}$':P_max,'P$_{mean}$':P_mean, 'a_reg': a_reg, 'b_reg':b_reg}
    scaler_dictionnaire, features_scaled_dictionnaire = Normalization(features_dictionnaire) #normalization of the features to unbiased the training process; scaler_dictionnaire contains the normalization parameters; features_scaled_dictionnaire contains the normalized features
    
    # Creation of training and testing datasets -----------------------------------
    feature_names = ['P$_{max}$',
                     'P$_{mean}$',
                     'H$_{b,s}$',
                     'T',
                     'H$_{mp}$-H$_{b,s}$',
                     #'S$_{y}$',
                     'W$_{c}$',
                     '$\lambda$',
                     'H$_{st}$',
                     #'r$_{b}$',
                     'P$_{mp0}$',
                     #'$\nu$',
                     #'K',
                     #'$\beta$'
                     ] # feature_names contains the features we want the emulator to train with
    
    output_names = ['a_reg','b_reg'] #outputs of the emulator
    X, y, X_train, X_test, y_train, y_test = final_input_data_processing_before_training_pytorch(feature_names, output_names,features_scaled_dictionnaire, train_ratio, random_state) # X and y are the inputs and the output respectively; each is then split in 2 to have a dataset for training and a dataset for testing
    
    
    # Training of Gradient Boosting Regressor -----------------------------------------
    model_dictionnaire = MultiLayerPerceptron_Quantile(X_train, y_train,nb_neurons_l1,nb_neurons_l2,nb_neurons_l3,nb_neurons_l4, interval_confiance, learning_rate,num_epochs) #dictionnary containing 3 trained MLP for the 3 quantiles ('median', 'lower bound', and 'upper bound') in order to plot the median and the interval of confiance of the prediction; format: dictionnary
    
    # Get the flow rate time series corresponding to the testing dataset and the flow rate time series predicted by the Gradient Boosting Regressor
    Q_test, Q_eval = get_test_and_eval_MLP(X,X_test, P, Q_hourly, scaler_dictionnaire, model_dictionnaire, interval_confiance)
    
    
    # Quantifying the errors ------------------------------------------------------
    R2, NRMSE = error_quantification(Q_eval,Q_test)
    
    # Visualisation of results ----------------------------------------------------
    studied_pixel = 100 #which pixel you want to see; must be an integer between 0 and Q_eval.shape[0]
    plot_results_for_studied_pixel(studied_pixel, Q_test, Q_eval)
    
    # Saving the model and the scaler_dictionnaire for future usage ---------------
    with open(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Trained_model/MLP_{interval_Hbs}.pkl", 'wb') as f:
        pickle.dump(model_dictionnaire, f)
        
    with open(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Trained_model/scaler_dictionnaire_MLP_{interval_Hbs}.pkl", 'wb') as f:
        pickle.dump(scaler_dictionnaire, f)
    

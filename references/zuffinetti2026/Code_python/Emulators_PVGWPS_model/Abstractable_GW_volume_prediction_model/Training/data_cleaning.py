# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 16:34:17 2025

@author: guillaume
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch as torch

def initial_data_cleaning(
                                                                                                                                             G_Africa,G_IGB,
                                                                                                                                             Temp_Africa, Temp_IGB,
                                                                                                                                             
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
                                                                                                                                             
                                                                                                                                             q_Africa,q_IGB,
                                                                                                                                             
                                                                                                                                             ):
 # Inputs ---------------------------------------------------------------------
     # G_IGB, G_Africa: irradiance of the PV modules across the IGB and Africa respectively; unit: W/m2; format: 3D numpy array
     # all the other inputs: input location-dependent data and design parameters for the PVGWPS physics-based model from the data_augmentation datasets across the IGb and Africa respectively; format: 2D numpy array

# Outputs ---------------------------------------------------------------------
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # Q_hourly: hourly abstractable groundwater volume time-series; unit: m3/h; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # P_max : Maximum power supplied across the year; unit: W; format: 2D numpy array in shape (Number of pixel studied*1)
    # P_mean : Mean power supplied across the year; unit: W; format: 2D numpy array in shape (Number of pixel studied*1)
    # Wc: Well function coefficient; unit: s-1; format: 2D numpy array in shape (Number of pixel studied*1)
    #lamb: Quadratic losses; unit: m2/s5; format: 2D numpy array in shape (Number of pixel studied*1) 
    #Hmp: Adjusted motor-pump depth (= initial motor-pump depth minus the static water level); unit: m; format: 2D numpy array in shape (Number of pixel studied*1)
    #Hbs: Static water level; unit: m; format: 2D numpy array in shape (Number of pixel studied*1)
    #Hst: Saturated thickness; unit: m; format: 2D numpy array in shape (Number of pixel studied*1)
    #T: Transmissivity; unit: m2/s; format: 2D numpy array in shape (Number of pixel studied*1)
    #S: Specific yield; must be between 0 and 1; unit: (-); format: 2D numpy array in shape (Number of pixel studied*1)
    #Pmp0: Minimum starting power of the motor-pump; unit: W; format: 2D numpy array in shape (Number of pixel studied*1)
    #rb: Borehole radius; unit: m; format: 2D numpy array in shape (Number of pixel studied*1)  
    #nu: linear Pipes losses; unit: m2/s6; format: 2D numpy array in shape (Number of pixel studied*1)
    #K: Junction losses; unit: m2/s5; format: 2D numpy array in shape (Number of pixel studied*1)
    #beta: Borehole losses; unit: m2/s5; format: 2D numpy array in shape (Number of pixel studied*1)
    #Nb_min_arret_pompe: Number of minutes the motor-pump stops during the simulation period using the physics-based model; unit: minute; format: 2D numpy array in shape (Number of pixel studied*1)
 
# ----------------------------------------------------------------------------   
    #the data for Africa and IGB are reshaped in columns arrays and stack together to obtain single column datasets
    #the positions of the nan for each dataset is also memorized to delete the pixels with nan as the emulators cannot handle nan values
    Hbs = np.vstack((Hbs_Africa,
                     Hbs_IGB
                     ),dtype = np.float32)
    nan_positions_Hbs = np.isnan(Hbs)
    del Hbs_Africa,Hbs_IGB
    
    Hst = np.vstack((Hst_Africa,
                     Hst_IGB
                    
                     ),dtype = np.float32)
    nan_positions_Hst = np.isnan(Hst)
    del Hst_Africa,Hst_IGB
    
    Hmp = np.vstack((Hmp_Africa,
                     Hmp_IGB
                     ),dtype = np.float32)
    nan_positions_Hmp = np.isnan(Hmp)
    del Hmp_Africa,Hmp_IGB
    
    T = np.vstack((T_Africa,
                   T_IGB
                   ),dtype = np.float32)
    nan_positions_T = np.isnan(T)
    del T_Africa,T_IGB
    
    S = np.vstack((S_Africa,
                   S_IGB

                   ),dtype = np.float32)
    nan_positions_S = np.isnan(S)
    del S_Africa,S_IGB
    
    rb = np.vstack((rb_Africa,
                    rb_IGB

                    ),dtype = np.float32)
    nan_positions_rb = np.isnan(rb)
    del rb_Africa,rb_IGB
    
    Pmp0 = np.vstack((Pmp0_Africa,
                      Pmp0_IGB

                      ),dtype = np.float32)
    nan_positions_Pmp0 = np.isnan(Pmp0)
    del Pmp0_Africa,Pmp0_IGB
    
    gamma = np.vstack((gamma_Africa,
                     gamma_IGB
 
                     ),dtype = np.float32)
    nan_positions_gamma = np.isnan(gamma)
    del gamma_Africa,gamma_IGB
    
    NOCT = np.vstack((NOCT_Africa,
                     NOCT_IGB
 
                     ),dtype = np.float32)
    nan_positions_NOCT = np.isnan(NOCT)
    del NOCT_Africa,NOCT_IGB
    
    K = np.vstack((K_Africa,
                   K_IGB

                   ),dtype = np.float32)
    nan_positions_K = np.isnan(K)
    del K_Africa,K_IGB
    
    beta = np.vstack((beta_Africa,
                      beta_IGB

                      ),dtype = np.float32)
    nan_positions_beta = np.isnan(beta)
    del beta_Africa,beta_IGB
    
    nu = np.vstack((nu_Africa,
                    nu_IGB

                    ),dtype = np.float32)
    nan_positions_nu = np.isnan(nu)
    del nu_Africa,nu_IGB
    
    eta = np.vstack((eta_Africa,
                     eta_IGB
                     ),dtype = np.float32)
    nan_positions_eta = np.isnan(eta)
    del eta_Africa,eta_IGB
    
    Ppeak = np.vstack((Ppeak_Africa,
                       Ppeak_IGB

                       ), dtype = np.float32)
    nan_positions_Ppeak = np.isnan(Ppeak)
    del Ppeak_Africa,Ppeak_IGB
   
    
    Gpv_Africa = G_Africa.reshape(int(G_Africa.shape[0]*G_Africa.shape[1]),int(G_Africa.shape[2]))
    Gpv_IGB = G_IGB.reshape(int(G_IGB.shape[0]*G_IGB.shape[1]),int(G_IGB.shape[2]))    
    G_PV = np.vstack((Gpv_Africa[:,:np.min([Gpv_Africa.shape[1],Gpv_IGB.shape[1]])],
                      Gpv_IGB[:,:np.min([Gpv_Africa.shape[1],Gpv_IGB.shape[1]])]
                      ),
                      dtype = np.float32)
    
    Temperature_Africa = Temp_Africa.reshape(int(Temp_Africa.shape[0]*Temp_Africa.shape[1]),int(Temp_Africa.shape[2]))
    Temperature_IGB = G_IGB.reshape(int(Temp_IGB.shape[0]*Temp_IGB.shape[1]),int(Temp_IGB.shape[2]))    
    Temp = np.vstack((Temperature_Africa[:,:np.min([Temperature_Africa.shape[1],Temperature_IGB.shape[1]])],
                      Temperature_IGB[:,:np.min([Temperature_Africa.shape[1],Temperature_IGB.shape[1]])]
                      ),
                      dtype = np.float32)
    
    
    G_PV[(G_PV * Ppeak.reshape(-1,1) * (1 +gamma.reshape(-1,1)*(Temp+((NOCT.reshape(-1,1)-20)/800)*G_PV -25))/1000)<Pmp0] = 0 
    
    
    nan_positions_Gpv = np.expand_dims(np.isnan(G_PV).any(axis=1),axis = 1) 
    nan_positions_Temp = np.expand_dims(np.isnan(Temp).any(axis=1),axis = 1)
    del Gpv_Africa,Gpv_IGB, G_Africa, G_IGB,Temperature_Africa,Temperature_IGB, Temp_Africa, Temp_IGB
    
    
    
    Nb_min_arret_pompe = np.vstack((Nb_min_arret_pompe_Africa,
                                    Nb_min_arret_pompe_IGB

                                    ),dtype = np.float32)
    nan_positions_Nb_min_arret_pompe = np.isnan(Nb_min_arret_pompe)
    del Nb_min_arret_pompe_Africa,Nb_min_arret_pompe_IGB
    
    Q_Africa = q_Africa.reshape(int(q_Africa.shape[0]*q_Africa.shape[1]),int(q_Africa.shape[2]))
    Q_IGB = q_IGB.reshape(int(q_IGB.shape[0]*q_IGB.shape[1]),int(q_IGB.shape[2]))    
    Q = np.vstack((Q_Africa[:,:np.min([Q_Africa.shape[1],Q_IGB.shape[1]])],
                      Q_IGB[:,:np.min([Q_Africa.shape[1],Q_IGB.shape[1]])]
                      ),
                      dtype = np.float32)
    nan_positions_Q = np.expand_dims(np.isnan(Q).any(axis=1),axis = 1)
    

# The positions of all the pixels containing at least one NaN are memorized in "nan_positions" and are then deleted in each dataset
    nan_positions = np.logical_or.reduce((nan_positions_Gpv,nan_positions_Q,nan_positions_Temp,nan_positions_Hbs,nan_positions_Hst,nan_positions_Hmp,nan_positions_T,nan_positions_S,nan_positions_rb,nan_positions_Pmp0,nan_positions_gamma,nan_positions_NOCT,nan_positions_K,nan_positions_beta,nan_positions_nu,nan_positions_eta,nan_positions_Ppeak,nan_positions_Nb_min_arret_pompe))
    G_PV = np.delete(G_PV, nan_positions.squeeze(), axis=0)
    Q= np.delete(Q, nan_positions.squeeze(), axis=0)
    Temp = np.delete(Temp, nan_positions.squeeze(), axis=0)
    Hbs = Hbs[~nan_positions]
    Hst = Hst[~nan_positions]
    Hmp = Hmp[~nan_positions]
    T = T[~nan_positions]
    S = S[~nan_positions]
    rb = rb[~nan_positions]
    Pmp0 = Pmp0[~nan_positions]
    gamma = gamma[~nan_positions]
    NOCT = NOCT[~nan_positions]
    K = K[~nan_positions]
    beta = beta[~nan_positions]
    nu = nu[~nan_positions]
    eta = eta[~nan_positions]
    Ppeak = Ppeak[~nan_positions]
    Nb_min_arret_pompe = Nb_min_arret_pompe[~nan_positions]



# The number of pixels where the motor-pump is not stopping is reduced to have approximately the same number of pixels where the motor-pump stops and where it does not, to unbiased the training of the emulators
    Binary_arret_pompe = (np.array(Nb_min_arret_pompe) > 0).astype(int)
    indices_to_remove = np.where((Nb_min_arret_pompe[:] > 0)|(np.max(G_PV,1)==0))[0]


    G_PV = np.delete(G_PV, indices_to_remove, axis=0)
    Q = np.delete(Q, indices_to_remove, axis=0)
    Temp = np.delete(Temp, indices_to_remove, axis=0)
    Hbs = np.delete(Hbs, indices_to_remove, axis = 0)
    Hst = np.delete(Hst, indices_to_remove, axis = 0)
    Hmp = np.delete(Hmp, indices_to_remove, axis = 0)
    T = np.delete(T, indices_to_remove, axis = 0)
    S = np.delete(S, indices_to_remove, axis = 0)
    Ppeak = np.delete(Ppeak, indices_to_remove, axis = 0)
    Pmp0 = np.delete(Pmp0, indices_to_remove, axis = 0)
    rb = np.delete(rb, indices_to_remove, axis = 0)
    gamma = np.delete(gamma, indices_to_remove, axis = 0)
    NOCT = np.delete(NOCT, indices_to_remove, axis = 0)
    eta = np.delete(eta, indices_to_remove, axis = 0)
    beta = np.delete(beta, indices_to_remove, axis = 0)
    nu = np.delete(nu, indices_to_remove, axis = 0)
    K = np.delete(K, indices_to_remove, axis = 0)
    Nb_min_arret_pompe = np.delete(Nb_min_arret_pompe, indices_to_remove, axis = 0)
    Binary_arret_pompe = np.delete(Binary_arret_pompe, indices_to_remove, axis = 0)
    
# the macro parameters are built to limit the number of features in the emulators and facilitate their training
    P = np.expand_dims(eta.reshape(-1,1)*(G_PV * Ppeak.reshape(-1,1) * (1 +gamma.reshape(-1,1)*(Temp+((NOCT.reshape(-1,1)-20)/800)*G_PV -25))/1000),axis = 2)
    del G_PV , Temp
    Q_hourly = 3600*np.expand_dims(Q, axis = 2) #Q_mean is in m3/day
    del Q
    P_max = np.max(P,1)
    P_mean = np.mean(P,1)
    Wc = T/(S*(rb**2)) # Well function coefficient
    lamb = nu*Hmp + K + beta # Quadratic losses
    Hmp = Hmp - Hbs #adjusted motor-pump depth
    
    
# the coefficients of the nonlinear regression between the power supply and flow rate time-series are calculated
    from scipy.optimize import curve_fit

    def power_func(P, a, b):
        return a * P**b
    
    R2 = []
    a_reg = []
    b_reg = []

    
    for numero_pixel_etudie in range(int(np.array(Hbs).shape[0])):
        P_pixel = P[numero_pixel_etudie].reshape(-1)
        Q_pixel = Q_hourly[numero_pixel_etudie].reshape(-1)

        popt, _ = curve_fit(power_func, P_pixel, Q_pixel, p0=[1, 1], maxfev=10000)
        a, b = popt
        Q_pred = power_func(P_pixel, a, b)

        R2.append(r2_score(Q_pixel, Q_pred))
        a_reg.append(a)
        b_reg.append(b)



      
    return P,Q_hourly, P_max, P_mean, Wc, lamb, Hmp, Hbs, Hst, T, S, Pmp0, rb, gamma,NOCT, nu, K, beta, R2, Nb_min_arret_pompe, np.expand_dims(np.array(a_reg),axis=1), np.expand_dims(np.array(b_reg),axis=1)

#------------------------------------------------------------------------------ 
def Normalization(features_dictionnaire):
# Each feature is normalized. The normalization parameters are stored in scaler_dictionnaire and the normalized features are stored in feature_scaled_dictionnaire
 
# Inputs ---------------------------------------------------------------------
     # features_dictionnaire: dictionnary containing all the features; format: dictionnary
# Outputs ---------------------------------------------------------------------
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # features_scaled_dictionnaire: dictionnary containing the normalized features; format: dictionnary
#------------------------------------------------------------------------------
    scaler_dictionnaire = {}
    features_scaled_dictionnaire = {}
    
    for features, data in features_dictionnaire.items():
      scaler_dictionnaire[features] = MinMaxScaler()
      data_reshaped = data.reshape(-1, 1)
      features_scaled_dictionnaire[features] = scaler_dictionnaire[features].fit_transform(data_reshaped)
      
    return scaler_dictionnaire, features_scaled_dictionnaire

#------------------------------------------------------------------------------
def final_input_data_processing_before_training(feature_names, output_names,features_scaled_dictionnaire, train_ratio,randome_state):
# The final input and output datasets are built and split into training and testing datasets 
 
# Inputs ---------------------------------------------------------------------
     # feature_names: list containing the name of every feature used for training the emulator; format: list of string
     # output_names: list containing the name of the outputs of the emulators; format: list of string
     # features_scaled_dictionnaire: dictionnary containing the normalized features; format: dictionnary
     # train_ratio: #percentage of data used for training, the rest being used for testing; must be between 0 and 1; unit: (-)
# Outputs ---------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features)
    # y: output dataset; format: 2D list in shape (Number of pixel studied*number of outputs)
    # X_train: input dataset for training; format: 2D list in shape ((train_ratio*Number of pixel studied)*number of features)
    # y_train: output dataset for training; format: 2D list in shape ((train_ratio*Number of pixel studied)*number of outputs)
    # X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # y_test: output dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
#------------------------------------------------------------------------------
    X = np.concatenate(
        [features_scaled_dictionnaire[name] for name in feature_names if name in features_scaled_dictionnaire],
        axis=-1
    )

    y = np.concatenate(
        [features_scaled_dictionnaire[name] for name in output_names],
        axis=-1
    )
# Train Test Split ------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 1-train_ratio,random_state = randome_state)
    
    return X, y, X_train, X_test, y_train, y_test

#------------------------------------------------------------------------------
def final_input_data_processing_before_training_pytorch(feature_names, output_names,features_scaled_dictionnaire, train_ratio, random_state):
# The final input and output datasets are built and split into training and testing datasets. The final dataset are in appropriate format for pytorch library
 
# Inputs ---------------------------------------------------------------------
     # feature_names: list containing the name of every feature used for training the emulator; format: list of string
     # output_names: list containing the name of the outputs of the emulators; format: list of string
     # features_scaled_dictionnaire: dictionnary containing the normalized features; format: dictionnary
     # train_ratio: percentage of data used for training, the rest being used for testing; must be between 0 and 1; unit: (-)
     # random_state: fixed random seed to ensure reproducibility; format: integer 
# Outputs ---------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features)
    # y: output dataset; format: 2D binary list in shape (Number of pixel studied*number of outputs)
    # X_train: input dataset for training; format: 2D tensor in shape ((train_ratio*Number of pixel studied)*number of features)
    # y_train: output dataset for training; format: 2D binary tensor in shape ((train_ratio*Number of pixel studied)*number of outputs)
    # X_test: input dataset for testing; format: 2D tensor in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # y_test: output dataset for testing; format: 2D binary tensor in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
#------------------------------------------------------------------------------    
    
    X = np.concatenate(
        [features_scaled_dictionnaire[name] for name in feature_names if name in features_scaled_dictionnaire],
        axis=-1
    )

    y = np.concatenate(
        [features_scaled_dictionnaire[name] for name in output_names],
        axis=-1
    )
# Train Test Split ------------------------------------------------------------
    
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1-train_ratio, random_state=random_state)
    
    # Convert in pytorch tensor
    X_train = torch.tensor(X_tr, dtype=torch.float32).float()
    y_train = torch.tensor(y_tr, dtype=torch.float32).float()
    X_test = torch.tensor(X_te, dtype=torch.float32).float()
    y_test = torch.tensor(y_te, dtype=torch.float32).float()
    
    return X, y, X_train, X_test, y_train, y_test
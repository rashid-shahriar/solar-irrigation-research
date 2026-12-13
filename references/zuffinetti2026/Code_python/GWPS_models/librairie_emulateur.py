# -*- coding: utf-8 -*-
"""
Created on Thu Jan 30 11:51:24 2025

@author: guillaume
"""

import numpy as np
import dill as pickle
import time
from scipy.stats import norm
import re
from sklearn.metrics import root_mean_squared_error, r2_score


def first_cleaning(Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp):

#   the data are reshaped in columns arrays and stack together to obtain single column datasets
#   the positions of the nan for each dataset is also memorized to delete the pixels with nan as the emulators cannot handle nan values   
  
# Inputs ---------------------------------------------------------------------
     # Gpv: irradiance of the PV modules; unit: W/m2; format: 3D numpy array (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)
     # all the other inputs: input location-dependent data and design parameters; format: 2D numpy array (Nbr_of_latitude*Nbr_of_longitude)

# Outputs ---------------------------------------------------------------------
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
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
    #nan_positions: locations without data; unit: (-) ; format: 2D numpy array in shape (Number of pixel studied*1)
 
# ----------------------------------------------------------------------------   

    
    Hbs = Hbs_mat.reshape(-1,1)
    nan_positions_Hbs = np.isnan(Hbs)    
    
    Hst = Hst_mat.reshape(-1,1)
    nan_positions_Hst = np.isnan(Hst)    
    
    Hmp = Hmp_mat.reshape(-1,1)
    nan_positions_Hmp = np.isnan(Hmp)    
    
    T = T_mat.reshape(-1,1)
    nan_positions_T = np.isnan(T)    
    
    S = S_mat.reshape(-1,1)
    nan_positions_S = np.isnan(S)    
    
    rb = rb_mat.reshape(-1,1)
    nan_positions_rb = np.isnan(rb)    
    
    Pmp0 = Pmp0_mat.reshape(-1,1)
    nan_positions_Pmp0 = np.isnan(Pmp0)    
    
    gamma = gamma_mat.reshape(-1,1)
    nan_positions_gamma = np.isnan(gamma)  
    
    NOCT = NOCT_mat.reshape(-1,1)
    nan_positions_NOCT = np.isnan(NOCT)
    
    K = K_mat.reshape(-1,1)
    nan_positions_K = np.isnan(K)    
    
    beta = beta_mat.reshape(-1,1)
    nan_positions_beta = np.isnan(beta)    
    
    vu = vu_mat.reshape(-1,1)
    nan_positions_vu = np.isnan(vu)    
    
    eta = eta_mat.reshape(-1,1)
    nan_positions_eta = np.isnan(eta)    
    
    Ppeak = Ppeak_mat.reshape(-1,1)
    nan_positions_Ppeak = np.isnan(Ppeak) 
    
    G_PV = Gpv.reshape(-1, Gpv.shape[-1])
    Temp = temp.reshape(-1, temp.shape[-1]) 
    
    G_PV[(G_PV * Ppeak.reshape(-1,1) * (1 +gamma.reshape(-1,1)*(Temp+((NOCT.reshape(-1,1)-20)/800)*G_PV-25))/1000)<Pmp0] = 0  
    nan_positions_G_PV = np.expand_dims(np.isnan(G_PV).any(axis=1),axis = 1) 
    nan_positions_Temp = np.expand_dims(np.isnan(Temp).any(axis=1),axis = 1)

    
# The positions of all the pixels containing at least one NaN are memorized in "nan_positions" and are then deleted in each dataset
    nan_positions = np.logical_or.reduce((nan_positions_G_PV,nan_positions_Temp,nan_positions_Hbs,nan_positions_Hst,nan_positions_Hmp,nan_positions_T,nan_positions_S,nan_positions_rb,nan_positions_Pmp0,nan_positions_NOCT,nan_positions_gamma,nan_positions_K,nan_positions_beta,nan_positions_vu,nan_positions_eta,nan_positions_Ppeak))
    if np.array(nan_positions).any():
        G_PV = np.delete(G_PV, nan_positions.squeeze(), axis=0)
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
        vu = vu[~nan_positions]
        eta = eta[~nan_positions]
        Ppeak = Ppeak[~nan_positions]
    
# the macro parameters are built to limit the number of features in the emulators and facilitate their training
    P = np.expand_dims(eta.reshape(-1,1)*(G_PV * Ppeak.reshape(-1,1) * (1 +gamma.reshape(-1,1)*(Temp+((NOCT.reshape(-1,1)-20)/800)*G_PV-25))/1000),axis = 2)
    P_max = np.nanmax(P,1)
    P_mean = np.nanmean(P,1)
    Wc = T/(S*(rb**2)) # Well function coefficient
    lamb = vu*Hmp + K + beta # Quadratic losses
    Hmp = Hmp - Hbs #adjusted motor-pump depth

    return P, P_max, P_mean,Wc, lamb, Hmp, Hbs, Hst, T, S, Pmp0, rb, vu, K, beta,nan_positions


def Normalization_classifier(pathway, Classifier,features_dictionnaire):
# Each feature is normalized. The normalization parameters are stored in scaler_dictionnaire and the normalized features are stored in feature_scaled_dictionnaire

# Inputs --------------------------------------------------------------------- 
    # pathway : path to the "Code python folder"; unit: string
    # Classifier : name of the classifier used; unit: string     
    # features_dictionnaire: dictionnary containing all the features; format: dictionnary
# Outputs ---------------------------------------------------------------------
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # features_scaled_dictionnaire: dictionnary containing the normalized features; format: dictionnary
#------------------------------------------------------------------------------
    
    with open(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Trained_model/scaler_dictionnaire_{Classifier}_0_300m_0.pkl", 'rb') as f:
        scaler_dictionnaire = pickle.load(f)
    features_scaled_dictionnaire = {}
    
    for features, data in features_dictionnaire.items():
      data_reshaped = data.reshape(-1, 1)
      features_scaled_dictionnaire[features] = scaler_dictionnaire[features].transform(data_reshaped)
    
    return scaler_dictionnaire, features_scaled_dictionnaire



def Normalization_regressor(pathway, Regressor,features_dictionnaire):
# Each feature is normalized. The normalization parameters are stored in scaler_dictionnaire and the normalized features are stored in feature_scaled_dictionnaire
 
# Inputs ---------------------------------------------------------------------
    # pathway : path to the "Code python folder"; unit: string
    # Regressor : name of the regressor used; unit: string     
    # features_dictionnaire: dictionnary containing all the features; format: dictionnary
# Outputs ---------------------------------------------------------------------
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # features_scaled_dictionnaire: dictionnary containing the normalized features; format: dictionnary
#------------------------------------------------------------------------------
    

    with open(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Trained_model/scaler_dictionnaire_{Regressor}.pkl", 'rb') as f:
        scaler_dictionnaire = pickle.load(f)
    features_scaled_dictionnaire = {}
    
    for features, data in features_dictionnaire.items():
      data_reshaped = data.reshape(-1, 1)
      features_scaled_dictionnaire[features] = scaler_dictionnaire[features].transform(data_reshaped)
    
    return scaler_dictionnaire, features_scaled_dictionnaire



def finalization_input_data_regressor(pathway, features_scaled_dictionnaire_regressor):
# The final input dataset for regression is built is built 
 
# Inputs ---------------------------------------------------------------------
     # features_scaled_dictionnaire_regressor: dictionnary containing the normalized features for regression; format: dictionnary
     # pathway : path to the "Code python folder"; unit: string
     
# Outputs ---------------------------------------------------------------------
    # X_regressor: input dataset for regression; format: 2D list in shape (Number of pixel studied*number of features)

    feature_names_regressor = ['P$_{max}$',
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
    
    X_regressor = np.concatenate(
        [features_scaled_dictionnaire_regressor[name] for name in feature_names_regressor if name in features_scaled_dictionnaire_regressor],
        axis=-1
    )
    
    return X_regressor


def finalization_input_data_classifier(pathway, features_scaled_dictionnaire_classifier):
# The final input dataset for classification is built is built 
 
# Inputs ---------------------------------------------------------------------
     # features_scaled_dictionnaire_regressor: dictionnary containing the normalized features for regression; format: dictionnary
     # pathway : path to the "Code python folder"; unit: string
     
# Outputs ---------------------------------------------------------------------
    # X_regressor: input dataset for classification; format: 2D list in shape (Number of pixel studied*number of features)   
    
    feature_names_classifier = ['P$_{max}$',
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
    
    X_classifier = np.concatenate(
        [features_scaled_dictionnaire_classifier[name] for name in feature_names_classifier if name in features_scaled_dictionnaire_classifier],
        axis=-1
    )
    
    return X_classifier






def Emulator_model_classifier(pathway, Classifier,X_classifier,nan_positions,Hbs_mat):
#Build a binary map of 1 if the PVGWPS is likely to stop at each location and 0 if not. 3 different classifiers can be used

# Input -----------------------------------------------------------------------
    # pathway : path to the "Code python folder"; unit: string    
    # Classifier : name of the classifier used; unit: string
    # X_classifier: input dataset for classification; format: 2D list in shape (Number of pixel studied*number of features)
    #nan_positions: locations without data; unit: (-) ; format: 2D numpy array in shape (Number of pixel studied*1)
    # Hbs_mat = static water depth between the ground level to the saturated zone; format = np.array of size len(I)xlen(J); unit = m

# Output ----------------------------------------------------------------------
    # Binary: binary map of 1 if the PVGWPS is likely to stop at each location and 0 if not; format = same size as Hbs_mat; unit = (-)
#------------------------------------------------------------------------------ 
    

    if 'GBC' in Classifier or 'RFC' in Classifier:
        with open(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Trained_model/{Classifier}_0_300m_0.pkl", 'rb') as f:
            model = pickle.load(f)
        
        y_pred = model.predict(X_classifier)
        Binary = np.empty([(Hbs_mat.reshape(-1,1)).shape[0]])
        Binary.fill(np.nan)  # Remplit tout avec NaN par défaut
        Binary[~nan_positions.squeeze()] = y_pred
        Binary = Binary.reshape((Hbs_mat.shape[0], Hbs_mat.shape[1]))
        
        return Binary
    
    elif "MLP" in Classifier:
        with open(f"{pathway}/Emulators_PVGWPS_model/Motor_pump_stoppage_forecasting_model/Trained_model/{Classifier}_0_300m_0.pkl", 'rb') as f:
            model = pickle.load(f)
        y_eval = model.forward(X_classifier)
        y_pred = np.round(y_eval.detach().numpy())
        Binary = np.empty([(Hbs_mat.reshape(-1,1)).shape[0]])
        Binary.fill(np.nan)  # Remplit tout avec NaN par défaut
        Binary[~nan_positions.squeeze()] = y_pred
        Binary = Binary.reshape((Hbs_mat.shape[0], Hbs_mat.shape[1]))
        
        return Binary
    
    else: 
        raise ValueError('The specified classifier is not available: classifier should be a string containing the terms "RFC", "GBC" or "MLP"')
    
    
    
def Emulator_model_regressor(pathway, Regressor, X_regressor,scaler_dictionnaire_regressor,P):
#Extract the flow rate time series corresponding to the testing dataset and calculate the flow rate time-series corresponding to the power law coefficient parameters predicted by the Regressor. It also calculates the interval of confiance of the prediction

# Input -----------------------------------------------------------------------
    # pathway : path to the "Code python folder"; unit: string    
    # Regressor : name of the regressor used; unit: string
    # X_regressor: input dataset for regression; format: 2D list in shape (Number of pixel studied*number of features)
    # scaler_dictionnaire_regressor: dictionnary containing the normalization parameters for each feature; format: dictionnary 
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)

# Output ----------------------------------------------------------------------
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the power law coefficient parameters predicted by the Regressor and the interval of confiance of the prediction; unit: m3/day; format: dictionnary of 3 3D numpy array in shape (Number of pixel studied*number of time_step*1)

#------------------------------------------------------------------------------ 
     
    interval_confiance = 95
    
    if 'RFR' in Regressor:
        with open(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Trained_model/{Regressor}.pkl", 'rb') as f:
            model = pickle.load(f)
            
        
        
        # Get the prediction of each tree in the forest
        all_tree_predictions = np.array([tree.predict(X_regressor) for tree in model.estimators_])

        # We separate the 2 outputs predictions
        y_pred_mean_target1 = np.mean(all_tree_predictions[:, :, 0], axis=0)  # Mean of the predictions for 1st output
        y_pred_mean_target2 = np.mean(all_tree_predictions[:, :, 1], axis=0)  # Mean of the predictions for 2nd output

        # Calculer l'écart-type des prédictions pour chaque cible
        y_pred_std_target1 = np.std(all_tree_predictions[:, :, 0], axis=0)  # Standard deviation of the predictions for the 1st output
        y_pred_std_target2 = np.std(all_tree_predictions[:, :, 1], axis=0)  # Standard deviation for 2nd output

        # Build Interval of confiance
        Z = norm.ppf(1 - (100 - interval_confiance) / 200)  # Z = 1.96 for 95% Interval of confiance with the normal law

        # Calculate the bounds of the interval of confiance for each output
        y_pred_lower_target1 = y_pred_mean_target1 - Z * (y_pred_std_target1 / np.sqrt(len(model.estimators_)))
        y_pred_upper_target1 = y_pred_mean_target1 + Z * (y_pred_std_target1 / np.sqrt(len(model.estimators_)))

        y_pred_lower_target2 = y_pred_mean_target2 - Z * (y_pred_std_target2 / np.sqrt(len(model.estimators_)))
        y_pred_upper_target2 = y_pred_mean_target2 + Z * (y_pred_std_target2 / np.sqrt(len(model.estimators_)))

        #Final calculation of the flow rate time series for the mean results and the interval of confiance
        Q_lb = scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_lower_target1).reshape(-1,1))*P.squeeze()**scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_lower_target2).reshape(-1,1))
        Q_ub = scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_upper_target1).reshape(-1,1))*P.squeeze()**scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_upper_target2).reshape(-1,1))
        Q_mean = scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_mean_target1).reshape(-1,1))*P.squeeze()**scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_mean_target2).reshape(-1,1))
        
        a_reg_eval_unscaled ={'median': scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_mean_target1).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_lower_target1).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_upper_target1).reshape(-1,1)) }
        b_reg_eval_unscaled = {'median': scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_mean_target2).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_lower_target2).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_upper_target2).reshape(-1,1)) }
        Q_eval = {'lower bound': Q_lb, 'median': Q_mean, 'upper bound': Q_ub}
        return Q_eval,a_reg_eval_unscaled,b_reg_eval_unscaled
        
    elif 'GBR' in Regressor:
        with open(f"{pathway}/Emulators_PVGWPS_model/Abstractable_GW_volume_prediction_model/Trained_model/{Regressor}.pkl", 'rb') as f:
            model_dictionnaire = pickle.load(f)
            
        Q_eval = {}
        for quantile, models in model_dictionnaire.items():
          # Prediction
          y_eval = models.predict(X_regressor)
          a_reg_eval_unscaled = scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_eval.T)[0].reshape(-1,1))
          b_reg_eval_unscaled =scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_eval.T)[1].reshape(-1,1))
          Q_eval[quantile] = a_reg_eval_unscaled*P.squeeze()**b_reg_eval_unscaled
          
        a_reg_eval_unscaled ={'median': scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_mean_target1).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_lower_target1).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_upper_target1).reshape(-1,1)) }
        b_reg_eval_unscaled = {'median': scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_mean_target2).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_lower_target2).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_upper_target2).reshape(-1,1)) }
      
        return Q_eval,a_reg_eval_unscaled,b_reg_eval_unscaled
    
    elif 'MLP' in Regressor:
        
        Q_eval = {}
        for quantile, models in model_dictionnaire.items():
          # Prediction
          y_eval = models.forward(X_regressor)
          a_reg_eval_unscaled = scaler_dictionnaire_regressor['a_reg'].inverse_transform((y_eval.T).detach().numpy()[0].reshape(-1,1))
          b_reg_eval_unscaled =scaler_dictionnaire_regressor['b_reg'].inverse_transform((y_eval.T).detach().numpy()[1].reshape(-1,1))
          Q_eval[quantile] = a_reg_eval_unscaled*P.squeeze()**b_reg_eval_unscaled
        
        a_reg_eval_unscaled ={'median': scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_mean_target1).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_lower_target1).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['a_reg'].inverse_transform(np.array(y_pred_upper_target1).reshape(-1,1)) }
        b_reg_eval_unscaled = {'median': scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_mean_target2).reshape(-1,1)),'lower bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_lower_target2).reshape(-1,1)),'upper bound':scaler_dictionnaire_regressor['b_reg'].inverse_transform(np.array(y_pred_upper_target2).reshape(-1,1)) }
      
        return Q_eval,a_reg_eval_unscaled,b_reg_eval_unscaled
    
    else: 
        raise ValueError('The specified regressor is not available: regressor should be a string containing the terms "RFR", "GBR" or "MLP"')
    
    
    
def Emulateur_complet(pathway, Regressor,Classifier, Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp):
# macro function which Combines in a single function the classifier and the regressor to obtain the final flow rate time series as a map

# Input data ------------------------------------------------------------------
    # pathway : path to the "Code python folder"; unit: string    
    # Regressor : name of the regressor used; unit: string
    # Classifier : name of the classifier used; unit: string
    # Gpv: irradiance of the PV modules; unit: W/m2; format: 3D numpy array (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)
    # all the other inputs: input location-dependent data and design parameters; format: 2D numpy array (Nbr_of_latitude*Nbr_of_longitude)
    
# Output ----------------------------------------------------------------------
    #Q_eval: dictionnary containing the flow rate time-series and the interval of confiance of the prediction; unit: m3/day; format: dictionnary of 3 3D numpy array in shape (shape of Hbs_mat * nb_of_time_step)

#------------------------------------------------------------------------------ 
 
    
    print('start data cleaning')
    P, P_max, P_mean,Wc, lamb, Hmp, Hbs, Hst, T, S, Pmp0, rb, vu, K, beta,nan_positions = first_cleaning(Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat,K_mat,vu_mat,beta_mat,eta_mat,Ppeak_mat, Pmp0_mat,gamma_mat,NOCT_mat, Gpv,temp) #put the input data in the appropriate format
    features_dictionnaire = {'H$_{b,s}$':Hbs, 'W$_{c}$':Wc, '$\lambda$':lamb, 'T':T,'H$_{mp}$-H$_{b,s}$':Hmp, 'S$_{y}$':S, 'P$_{mp0}$':Pmp0, '$\nu$':vu, 'K':K, '$\beta$':beta, 'H$_{st}$':Hst, 'r$_{b}$':rb, 'P$_{max}$':P_max, 'P$_{mean}$':P_mean} # create the features dictionnary
    print('finish data cleaning')
    # features_dictionnaire = {'H$_{b,s}$':np.array([[6.5+7.6]]), 'W$_{c}$':np.array([[3.75]]), '$\lambda$':np.array([[5.48e6]]), 'T':np.array([[4.2e-4]]),'H$_{mp}$-H$_{b,s}$':np.array([[30-6.5]]), 'S$_{y}$':np.array([[3.7e-2]]), 'P$_{mp0}$':np.array([[80]]), 'H$_{st}$':np.array([[50]]), 'r$_{b}$':np.array([[0.055]]), 'P$_{max}$':np.array([[283.87558]]), 'P$_{mean}$':np.array([[49.49454]])} # create the features dictionnary
    # print(features_dictionnaire)
    
    
    print('Start emulating')

    
    print("The time used for classifier is given below")
    start = time.time()
    # Classification to know if the PVGWPS is likely to stop or not at each location
    scaler_dictionnaire_classifier, features_scaled_dictionnaire_classifier = Normalization_classifier(pathway, Classifier,features_dictionnaire)
    X_classifier = finalization_input_data_classifier(pathway, features_scaled_dictionnaire_classifier)    
    
    Binary = Emulator_model_classifier(pathway, Classifier,X_classifier,nan_positions,Hbs_mat)
    print(time.time() - start)
    
    # Regression to obtain the flow rate time series if the PVGWPS is not likely to stop
    
    dist = ['0_10m_0','10_20m_0','20_30m_0','30_40m_0','40_50m_0','50_100m_0','100_300m_0'] # for robustness
    # dist = ['0_300m_0'] # for robustness
    Q_eval = {
        'lower bound': np.empty((P.shape[0], P.shape[1])),
        'median': np.empty((P.shape[0], P.shape[1])),
        'upper bound': np.empty((P.shape[0], P.shape[1]))
    }
    for key in Q_eval.keys():
        Q_eval[key].fill(np.nan)
        
    print("The time used for regressor is given below")
    start = time.time()
    
    for distance in range(len(dist)):
        mask = (Hbs > int(re.search(r'(.*?)_', dist[distance]).group(1))) & (Hbs<=int(re.search(r'_(.*?)m', dist[distance]).group(1)))  # Condition à appliquer
        if np.any(mask == True):
            feature_dictionnaire_copy = {key: value[mask] for key, value in features_dictionnaire.items()}
            
            scaler_dictionnaire_regressor, features_scaled_dictionnaire_regressor = Normalization_regressor(pathway, Regressor+'_'+dist[distance],feature_dictionnaire_copy)
            X_regressor = finalization_input_data_regressor(pathway, features_scaled_dictionnaire_regressor)    
            results,a_reg_eval_unscaled,b_reg_eval_unscaled = Emulator_model_regressor(pathway, Regressor+'_'+dist[distance], X_regressor,scaler_dictionnaire_regressor,P[mask.flatten()])
            # print(a_reg_eval_unscaled,b_reg_eval_unscaled)
            for key in Q_eval.keys():
                Q_eval[key][mask.flatten()] = results[key]
    
    
    
    # Precompute shapes and masks once
    n_rows = Hbs_mat.shape[0]
    n_cols = Hbs_mat.shape[1]
    n_p = P.shape[1]
    
    valid_mask = ~nan_positions.squeeze()
    binary_mask = (Binary == 1)
    total_size = n_rows * n_cols
    
    for features, data in Q_eval.items():
        # Directly create the Q array in final shape
        Q = np.full((n_rows, n_cols, n_p), np.nan)
    
        # Fill only valid positions
        flat_Q = Q.reshape(total_size, n_p)
        flat_Q[valid_mask] = data  # assuming data matches number of valid positions
    
        # Apply Binary mask once — vectorized and in place
        Q[binary_mask] = -1/24
    
        # Store result back
        Q_eval[features] = Q
    print(time.time()-start)
    

       
    
        
    return Q_eval


def erreur_quantification(Q_test,Q_eval):
#Quantify the errors of the emulator by calculation the R2, and the Normalized root mean squared error

# Input -----------------------------------------------------------------------
    #Q_test: flow rate time series corresponding to the physics-based dataset; unit: m3/day; format:3D numpy array in shape (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the emulator; unit: m3/day; format: dictionnary of 3 3D numpy array in shape (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)

# Output ----------------------------------------------------------------------
    # NRMSE: Normalized Root Mean Square Error; unit: m3/day; format: float
    # R2: coefficient of correlation; is between -inf and 1; unit: (-); format: float

#------------------------------------------------------------------------------
    Q_eval[Q_eval<0] = np.nan    
    Q_test = Q_test
    non_nan_indices = np.invert(np.isnan(Q_eval.flatten()))
    Q_test = Q_test.flatten()[non_nan_indices]
    Q_eval = Q_eval.flatten()[non_nan_indices]

    RMSE = root_mean_squared_error(Q_test,Q_eval)
    R2 = r2_score(Q_test,Q_eval)
    print(f'R2: {R2}')
    NRMSE = 100*RMSE/np.mean(Q_test[Q_test>0])
    print(f'NRMSE: {NRMSE}%')

    
    return R2, NRMSE




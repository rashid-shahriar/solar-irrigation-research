# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 18:03:34 2025

@author: guillaume
"""
import numpy as np
from scipy.stats import norm
import time
from sklearn.metrics import root_mean_squared_error, r2_score


def get_test_and_eval_RFR(X,X_test, P, Q_hourly, scaler_dictionnaire, model, interval_confiance):
#Extract the flow rate time series corresponding to the testing dataset and calculate the flow rate time-series corresponding to the linear coefficient parameters predicted by the Random Forest Regressor. It also calculates the interval of confiance of the prediction

# Input -----------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features)
    # X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # Q_hourly: hourly abstractable groundwater volume time-series; unit: m3/hour; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # model: trained Random Forest Regressor; format: model
    # interval_confiance: # interval of confiance for the evaluation of the random forest regressor; must be between 0 and 100; unit: %
    
# Output ----------------------------------------------------------------------
    #Q_test: flow rate time series corresponding to the testing dataset; unit: m3/day; format:3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the linear coefficient parameters predicted by the Random Forest Regressor and the interval of confiance of the prediction; unit: m3/day; format: dictionnary of 3 3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)

#------------------------------------------------------------------------------ 
    
    original_array = np.array(X.T[1].T).reshape(-1,1)
    test_array = np.array(X_test.T[1].T).reshape(-1,1)
    # Convertir les arrays en listes pour la recherche d'indices
    original_list = original_array.flatten().tolist()
    test_list = test_array.flatten().tolist()
    # Trouver les indices des valeurs de test dans l'array original
    test_indices = [original_list.index(val) for val in test_list]
    Q_test = np.array([Q_hourly.squeeze()[indice] for indice in test_indices])
    P_test = np.array([P.squeeze()[indice] for indice in test_indices])
    

    start = time.time()
    print("The time used to execute this is given below")
    # Get the prediction of each tree in the forest
    all_tree_predictions = np.array([tree.predict(X_test) for tree in model.estimators_])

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
    Q_lb = scaler_dictionnaire['a_reg'].inverse_transform(np.array(y_pred_lower_target1).reshape(-1,1))*P_test**(scaler_dictionnaire['b_reg'].inverse_transform(np.array(y_pred_lower_target2).reshape(-1,1)))
    Q_ub = scaler_dictionnaire['a_reg'].inverse_transform(np.array(y_pred_upper_target1).reshape(-1,1))*P_test**(scaler_dictionnaire['b_reg'].inverse_transform(np.array(y_pred_upper_target2).reshape(-1,1)))
    Q_mean = scaler_dictionnaire['a_reg'].inverse_transform(np.array(y_pred_mean_target1).reshape(-1,1))*P_test**(scaler_dictionnaire['b_reg'].inverse_transform(np.array(y_pred_mean_target2).reshape(-1,1)))

    Q_eval = {'lower bound': Q_lb, 'median': Q_mean, 'upper bound': Q_ub}

    end = time.time()
    print(end - start)
    
    return Q_test, Q_eval

#------------------------------------------------------------------------------
def get_test_and_eval_GBR(X,X_test, P, Q_hourly, scaler_dictionnaire, model_dictionnaire, interval_confiance):
#Extract the flow rate time series corresponding to the testing dataset and calculate the flow rate time-series corresponding to the linear coefficient parameters predicted by the Random Forest Regressor. It also calculates the interval of confiance of the prediction

# Input -----------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features)
    # X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # Q_hourly: hourly abstractable groundwater volume time-series; unit: m3/h; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # model_dictionnaire: dictionnary containing 3 trained GradientBoostingRegressor for the 3 quantiles ('median', 'lower bound', and 'upper bound'); format: dictionnary
    # interval_confiance: # interval of confiance for the evaluation of the random forest regressor; must be between 0 and 100; unit: %
    
# Output ----------------------------------------------------------------------
    #Q_test: flow rate time series corresponding to the testing dataset; unit: m3/day; format:3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the linear coefficient parameters predicted by the 3 Gradient Boosting Regressors corresponding to each quantile ('median', 'lower bound', 'upper bound'); unit: m3/day; format: dictionnary of 3 3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)

#------------------------------------------------------------------------------ 
    
    #Extraction of flow rate and power supply time-series corresponding to testing datasets
    original_array = np.array(X.T[1].T).reshape(-1,1)
    test_array = np.array(X_test.T[1].T).reshape(-1,1)
    # Convert into list to find the index
    original_list = original_array.flatten().tolist()
    test_list = test_array.flatten().tolist()
    # Find the index of the testing data in the original data
    test_indices = [original_list.index(val) for val in test_list]
    Q_test = np.array([Q_hourly.squeeze()[indice] for indice in test_indices])
    P_test = np.array([P.squeeze()[indice] for indice in test_indices])

    start = time.time()
    print("The time used to execute this is given below")
    Q_eval = {}
    for quantile, models in model_dictionnaire.items():
      # Prediction
      y_eval = models.predict(X_test)
      a_reg_eval_unscaled = scaler_dictionnaire['a_reg'].inverse_transform(np.array(y_eval.T)[0].reshape(-1,1))
      b_reg_eval_unscaled =scaler_dictionnaire['b_reg'].inverse_transform(np.array(y_eval.T)[1].reshape(-1,1))
      Q_eval[quantile] = a_reg_eval_unscaled*P_test**b_reg_eval_unscaled
    
    end = time.time()
    print(end - start)
    
    return Q_test, Q_eval

# -----------------------------------------------------------------------------
def get_test_and_eval_MLP(X,X_test, P, Q_hourly, scaler_dictionnaire, model_dictionnaire, interval_confiance):
#Extract the flow rate time series corresponding to the testing dataset and calculate the flow rate time-series corresponding to the linear coefficient parameters predicted by the Random Forest Regressor. It also calculates the interval of confiance of the prediction

# Input -----------------------------------------------------------------------
    # X: input dataset; format: 2D tensor in shape (Number of pixel studied*number of features)
    # X_test: input dataset for testing; format: 2D tensor in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # P: Power supply time-series; unit: W; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # Q_hourly: hourly abstractable groundwater volume time-series; unit: m3/day; format: 3D numpy array in shape (Number of pixel studied*number of time_step*1)
    # scaler_dictionnaire: dictionnary containing the normalization parameters for each feature; format: dictionnary
    # model_dictionnaire: dictionnary containing 3 trained GradientBoostingRegressor for the 3 quantiles ('median', 'lower bound', and 'upper bound'); format: dictionnary
    # interval_confiance: # interval of confiance for the evaluation of the random forest regressor; must be between 0 and 100; unit: %
    
# Output ----------------------------------------------------------------------
    #Q_test: flow rate time series corresponding to the testing dataset; unit: m3/day; format:3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the linear coefficient parameters predicted by the 3 Gradient Boosting Regressors corresponding to each quantile ('median', 'lower bound', 'upper bound'); unit: m3/day; format: dictionnary of 3 3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)

#------------------------------------------------------------------------------ 
    
    #Extraction of flow rate and power supply time-series corresponding to testing datasets
    original_array = np.array(X.T[1].T).reshape(-1,1)
    test_array = np.array(X_test.T[1].T).reshape(-1,1)
    # Convert into list to find the index
    original_list = original_array.flatten().tolist()
    test_list = test_array.flatten().tolist()
    # Find the index of the testing data in the original data
    test_indices = [original_list.index(val) for val in test_list]
    Q_test = np.array([Q_hourly.squeeze()[indice] for indice in test_indices])
    P_test = np.array([P.squeeze()[indice] for indice in test_indices])

    start = time.time()
    print("The time used to execute this is given below")
    Q_eval = {}
    for quantile, models in model_dictionnaire.items():
      print(quantile)
      # Prediction
      y_eval = models.forward(X_test)
      a_reg_eval_unscaled = scaler_dictionnaire['a_reg'].inverse_transform((y_eval.T).detach().numpy()[0].reshape(-1,1))
      b_reg_eval_unscaled =scaler_dictionnaire['b_reg'].inverse_transform((y_eval.T).detach().numpy()[1].reshape(-1,1))
      Q_eval[quantile] = a_reg_eval_unscaled*P_test**b_reg_eval_unscaled
    
    end = time.time()
    print(end - start)
    
    return Q_test, Q_eval

# -----------------------------------------------------------------------------
def error_quantification(Q_eval,Q_test):
#Quantify the errors of the emulator by calculation the R2, and the Normalized root mean squared error

# Input -----------------------------------------------------------------------
    #Q_test: flow rate time series corresponding to the physics-based dataset; unit: m3/day; format:3D numpy array in shape (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the emulator; unit: m3/day; format: dictionnary of 3 3D numpy array in shape (Nbr_of_latitude*Nbr_of_longitude*number_of_time_step)

# Output ----------------------------------------------------------------------
    # NRMSE: Normalized Root Mean Square Error; unit: m3/day; format: float
    # R2: coefficient of correlation; is between -inf and 1; unit: (-); format: float

#------------------------------------------------------------------------------
    Q_eval = Q_eval['median']    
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
    

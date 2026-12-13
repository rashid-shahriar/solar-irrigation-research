# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 17:02:19 2025

@author: guillaume
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_R2_distribution(R2,fz,final_figure):
# Plot the R2 distribution of the linear relationship between the power supply and the flow rate time-series to actually see the linear relationship 

#Input ------------------------------------------------------------------------
    # R2: list of the R2 of the linear relationship between the power supply and the flow rate time-series; unit: (-); format: list of length Number_pixel_studied
    #fz : font size for the plot; format: integer
    #final figure: path where to save the figure; format: string
#------------------------------------------------------------------------------
    
    plt.figure(figsize=(14, 7))
    plt.rcParams["font.family"] = 'sans-serif'
    sns.histplot(R2, bins=50, kde=True)
    final_figure = final_figure+"r2distribution.png" 
    # Add labels
    #plt.title('Distribution of motor-pump stoppage probability when the prediction is wrong')
    plt.xlabel('Value', fontsize = fz)
    plt.ylabel('Occurence', fontsize = fz)
    plt.yticks(fontsize=fz)
    plt.xticks(fontsize=fz)
    plt.savefig(final_figure)
    plt.show()


#------------------------------------------------------------------------------    
def plot_importance(model, feature_names,fz,final_figure):
# Plot the importance of each feature in the training of the emulator

#Input ------------------------------------------------------------------------
    #model: trained emulator model; format: model
    # feature_names: list containing the name of every feature used for training the emulator; format: list of string
    #fz : font size for the plot; format: integer
    #final figure: path where to save the figure; format: string
    
# -----------------------------------------------------------------------------
    importances = model.feature_importances_


    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })

    # Calculate the importance of each feature in the training
    importance_df = importance_df.sort_values(by='Importance', ascending=False)

    # Plot the barchart
    final_figure = final_figure+"importance.png" 
    plt.figure(figsize=(14, 7))
    plt.rcParams['font.family'] = 'sans-serif'
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
    plt.xlabel('Importance', fontsize = fz)
    plt.yticks(fontsize=fz)
    plt.xticks(fontsize=fz)
    #plt.title('Importance des caractéristiques dans le modèle Random Forest')
    plt.gca().invert_yaxis()
    plt.savefig(final_figure)
    plt.show()
    

# -----------------------------------------------------------------------------
def plot_results_for_studied_pixel(studied_pixel, Q_test, Q_eval):
#Plot the flow rate time-series for one pixel. On the same graph is plotted: the time-series given by the physics-based model, the time-series estimated by the Random Forest Regressor and the interval of confiance of the Random Forest Regressor

# Input -----------------------------------------------------------------------
    # studied_pixel: pixel we want to see; must be an integer between 0 and Q_eval.shape[0]; format: integer
    #Q_test: flow rate time series corresponding to the testing dataset; unit: m3/day; format:3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the linear coefficient parameters predicted by the Random Forest Regressor and the interval of confiance of the prediction; unit: m3/day; format: dictionnary of 3 3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)

#Output -----------------------------------------------------------------------
    #plot of: the time-series given by the physics-based model, the time-series estimated by the emulator and the interval of confiance of the emulator 
# -----------------------------------------------------------------------------    
    
    Q_t =Q_test.flatten()[366*24*(studied_pixel-1):366*24*(studied_pixel)]
    Q_m = np.array(Q_eval['median']).flatten()[366*24*(studied_pixel-1):366*24*(studied_pixel)]
    Q_ub =np.array(Q_eval['upper bound']).flatten()[366*24*(studied_pixel-1):366*24*(studied_pixel)]
    Q_lb = np.array(Q_eval['lower bound']).flatten()[366*24*(studied_pixel-1):366*24*(studied_pixel)]

    plt.figure(figsize=(14, 7))
    plt.rcParams["font.family"] = 'sans-serif'
    plt.plot(Q_t, label='Physics-based')
    plt.plot(Q_m, label='Emulator', linestyle='--')
    plt.plot(Q_lb, color ='grey', linestyle='-')
    plt.plot(Q_ub,color = 'grey', linestyle='-')
    plt.fill_between(list(range(0,len(Q_ub))),Q_lb,Q_ub, color = 'lightgrey', alpha = 0.5)
    plt.xlabel('Hours')
    plt.ylabel('Flow rate (m3/hour)')
    plt.legend()
    plt.grid(True)
    plt.show()
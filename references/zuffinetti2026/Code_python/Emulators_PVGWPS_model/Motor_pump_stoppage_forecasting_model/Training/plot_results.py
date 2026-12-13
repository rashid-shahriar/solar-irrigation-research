# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 17:02:19 2025

@author: guillaume
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def plot_importance(model, feature_names,fz,final_figure):
# Plot the importance of each feature in the training of the emulator

#Input ------------------------------------------------------------------------
    #model: trained emulator model; format: model
    # feature_names: list containing the name of every feature used for training the emulator; format: list of string
    #fz : font size for the plot; format: integer
    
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
    
# ----------------------------------------------------------------------------   
def plot_confusion_matrixes(y_test,y_pred):
# plot the confusion matrixes

# Input -----------------------------------------------------------------------
    #y_pred: results of the gradient boosting classifier when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    # y_test: output dataset for testing; format: 2D list binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    
# -----------------------------------------------------------------------------
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# -----------------------------------------------------------------------------    
def distribution_stoppage_duration_when_error(X, X_test, features_dictionnaire, y_pred, y_test, fz,final_figure):
# Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop

# Input -----------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features) 
    # X_test: input dataset for testing; format: 2D list in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # features_dictionnaire: dictionnary containing all the features; format: dictionnary
    #y_pred: results of the emulator when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    # y_test: output dataset for testing; format: 2D list binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    # fz: font size for plots; format: integer
    
# Output ----------------------------------------------------------------------
    # Nb_min_erreur: Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop; unit: minute; format: list
    
# -----------------------------------------------------------------------------

    original_array = np.array(X.T[1].T).reshape(-1,1)
    test_array = np.array(X_test.T[1].T).reshape(-1,1)
    # Convertir les arrays en listes pour la recherche d'indices
    original_list = original_array.flatten().tolist()
    test_list = test_array.flatten().tolist()
    # Trouver les indices des valeurs de test dans l'array original
    test_indices = [original_list.index(val) for val in test_list]
    Nb_min_arret_pompe_test = np.array([features_dictionnaire['Nb_min_arret_pompe'].squeeze()[indice] for indice in test_indices])
    Nb_min_erreur = Nb_min_arret_pompe_test[np.where(y_pred<y_test.squeeze())[0]]/1000

    final_figure = final_figure+"stoppage_duration_when_error.png" 
    plt.figure(figsize=(14, 7))
    plt.rcParams['font.family'] = 'sans-serif'
    sns.histplot(Nb_min_erreur, bins=50, kde=True)

    # Ajouter des labels
    #plt.title('Distribution of motor-pump stoppage duration when the prediction is wrong')
    plt.xlabel(r'Values (10$^{3}$ min)', fontsize = fz)
    plt.ylabel('Occurence', fontsize = fz)
    plt.yticks(fontsize=fz)
    plt.xticks(fontsize=fz)

    # Afficher le graphique
    plt.show()
    
    return Nb_min_erreur

# -----------------------------------------------------------------------------
def distribution_stoppage_duration_when_error_pytorch(X, X_test, features_dictionnaire, y_pred, y_test, fz,final_figure):
# Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop

# Input -----------------------------------------------------------------------
    # X: input dataset; format: 2D list in shape (Number of pixel studied*number of features) 
    # X_test: input dataset for testing; format: 2D tensor in shape ((1-train_ratio*Number of pixel studied)*number of features)
    # features_dictionnaire: dictionnary containing all the features; format: dictionnary
    #y_pred: results of the emulator when the testing dataset is applied; format: 2D numpy array binary in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    # y_test: output dataset for testing; format: 2D binary tensor in shape ((1-train_ratio*Number of pixel studied)*number of outputs)
    # fz: font size for plots; format: integer
    
# Output ----------------------------------------------------------------------
    # Nb_min_erreur: Distribution of the total stoppage duration over the year when then model predicts no stoppage, but the physics-based model indicates there should be a stop; unit: minute; format: list
    
# -----------------------------------------------------------------------------
    
    X_te = X_test.detach().numpy()
    #extraction des debits et puissances tests
    original_array = np.array(X.T[1].T).reshape(-1,1)
    test_array = np.array(X_te.T[1].T).reshape(-1,1)
    # Convertir les arrays en listes pour la recherche d'indices
    original_list = original_array.flatten().tolist()
    test_list = test_array.flatten().tolist()
    # Trouver les indices des valeurs de test dans l'array original
    test_indices = [original_list.index(val) for val in test_list]
    Nb_min_arret_pompe_test = np.array([features_dictionnaire['Nb_min_arret_pompe'].squeeze()[indice] for indice in test_indices])
    Nb_min_erreur = Nb_min_arret_pompe_test[np.where(y_pred<y_test.detach().numpy())[0]]/1000
    
    final_figure = final_figure+"stoppage_duration_when_error.png" 
    plt.figure(figsize=(14, 7))
    plt.rcParams['font.family'] = 'sans-serif'

    sns.histplot(Nb_min_erreur, bins=50, kde=True)

    # Ajouter des labels
    #plt.title('Distribution of motor-pump stoppage duration when the prediction is wrong')
    plt.xlabel(r'Values (10$^{3}$ min)', fontsize = fz)
    plt.ylabel('Occurence', fontsize = fz)
    plt.yticks(fontsize=fz)
    plt.xticks(fontsize=fz)

    # Afficher le graphique
    plt.show()
    
    return Nb_min_erreur



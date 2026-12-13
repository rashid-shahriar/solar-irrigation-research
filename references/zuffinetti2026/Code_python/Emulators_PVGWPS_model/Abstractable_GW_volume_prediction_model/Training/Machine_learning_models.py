# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 14:53:58 2025

@author: guillaume
"""
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def GradientBoosting_Quantile(X_train, y_train,n_trees, interval_confiance, random_state):
# Train GradientBoostingRegressor using the quantile loss function for 3 different quantiles ('median', 'lower bound', and 'upper bound') depending on the chosen interval of confiance

# Input -----------------------------------------------------------------------
    # X_train: input dataset for training; format: 2D list in shape ((train_ratio*Number of pixel studied)*number of features)
    # y_train: output dataset for training; format: 2D list in shape ((train_ratio*Number of pixel studied)*number of outputs)
    # n_trees: #number of trees in the Gradient Boosting; format: integer
    # interval_confiance: interval of confiance for the evaluation of the GBR; must be between 0 and 100; unit: %
    # random_state: fixed random seed to ensure reproducibility; format: integer
    
# Output ----------------------------------------------------------------------
    # model_dictionnaire: dictionnary containing 3 trained GradientBoostingRegressor for the 3 quantiles ('median', 'lower bound', and 'upper bound'); format: dictionnary
    
# -----------------------------------------------------------------------------
    model_dictionnaire = {'median': 0.5, 'lower bound':(100-interval_confiance)/200, 'upper bound':1-(100-interval_confiance)/200}
    for cle, valeur in model_dictionnaire.items():
        quantile = model_dictionnaire[cle]
        # Initialisation of Gradient Boosting
        base_model = GradientBoostingRegressor(loss = 'quantile', n_estimators=n_trees, random_state=random_state, alpha =quantile)
        # Use of MultiOutputRegressor to handle the 2 outputs
        model = MultiOutputRegressor(base_model)
        # Training the model
        model.fit(X_train, y_train)
        model_dictionnaire[cle] = model
        
    return model_dictionnaire

# -----------------------------------------------------------------------------
def MultiLayerPerceptron_Quantile(X_train, y_train,nb_neurons_l1,nb_neurons_l2,nb_neurons_l3,nb_neurons_l4, interval_confiance, learning_rate,num_epochs):
# Train MultiLayerPerceptron using the quantile loss function for 3 different quantiles ('median', 'lower bound', and 'upper bound') depending on the chosen interval of confiance
 
# Input -----------------------------------------------------------------------
    # X_train: input dataset for training; format: 2D tensor in shape ((train_ratio*Number of pixel studied)*number of features)
    # y_train: output dataset for training; format: 2D binary tensor in shape ((train_ratio*Number of pixel studied)*number of outputs) 
    # nb_neurons_l1,2,3,4: number of neurons in each hidden layer of the MLP; format: integer
    # interval_confiance : interval of confiance for the evaluation of the MLP; must be between 0 and 100; unit: %
    # learning_rate :learning rate for the backpropagation when training the MLP; format: float
    #num_epochs : Number fo epochs when training the MLP; format: integer 

# Output ----------------------------------------------------------------------
    # model_dictionnaire : dictionnary containing 3 trained MLP for the 3 quantiles ('median', 'lower bound', and 'upper bound') in order to plot the median and the interval of confiance of the prediction; format: dictionnary
    
#------------------------------------------------------------------------------

    # Create the QuantileLoss function
    class QuantileLoss(nn.Module):
        def __init__(self, quantile):
            super(QuantileLoss, self).__init__()
            self.quantile = quantile
    
        def forward(self, y_pred, y_true):
            error = y_true - y_pred  # Calculer l'erreur élément par élément
            return torch.mean(torch.max(self.quantile * error, (self.quantile - 1) * error))


    # Define the MLP
    class FirstNN(nn.Module):
        def __init__(self, in_features = X_train.shape[1], h1 =nb_neurons_l1, h2=nb_neurons_l2, h3=nb_neurons_l3,h4=nb_neurons_l4,out_features = y_train.shape[1]):
            #Connecting each layer
            super().__init__()
            self.fc1 = nn.Linear(in_features,h1)
            self.fc2 = nn.Linear(h1,h2)
            self.fc3 = nn.Linear(h2,h3)
            self.fc4 = nn.Linear(h3,h4)
            self.out = nn.Linear(h4,out_features)
    
        def forward(self, x):
            #define the activation function 
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            x = F.relu(self.fc4(x))
            x = self.out(x)
    
            return x


    model_dictionnaire = {'median': 0.5, 'lower bound':(100-interval_confiance)/200, 'upper bound':1-(100-interval_confiance)/200}
    for cle, valeur in model_dictionnaire.items():
        # Create the MLP for each quantile
        model = FirstNN()
        quantile = model_dictionnaire[cle]
        print(f'Quantile: {100*quantile}%')
        # Define the loss function and the optimizer
        criterion = QuantileLoss(quantile=quantile)  # define the loss function
        optimizer = torch.optim.Adam(model.parameters(), learning_rate)
        
        # Train the model
        losses = []
        for i in range(num_epochs):
            # Go forward and get a prediction
            y_pred = model.forward(X_train)
            # Measure the loss
            loss = criterion(y_pred,y_train)
            losses.append(loss.detach().numpy())
            # print every 100 epoch
            if i % 100 == 0:
                print(f'Epoch [{i+1}/{num_epochs}], Loss: {loss.item()}')
            #Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model_dictionnaire[cle] = model
        
    return model_dictionnaire
    

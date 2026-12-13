# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 12:45:57 2025

@author: guillaume
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def MultiLayerPerceptron(X_train,y_train,nb_neurons_l1, nb_neurons_l2,nb_neurons_l3, learning_rate, num_epochs):
# Build the MultiLayerPerceptron model for classification using the BCELoss loss function and the Adam optimizer

# Input -----------------------------------------------------------------------
    # X_train: input dataset for training; format: 2D pytorch list in shape ((train_ratio*Number of pixel studied)*number of features)
    # y_train: output dataset for training; format: 2D pytorch binary list in shape ((train_ratio*Number of pixel studied)*number of outputs)
    # nb_neurons_l1,2 and 3: number of neurons in each hidden layer of the MLP; format: integer
    # learning_rate: learning rate for the backpropagation when training the MLP; format: float
    # num_epochs: Number fo epochs when training the MLP; format: integer
    
# Output ----------------------------------------------------------------------
    # model: trained MLP; format: model
    
#------------------------------------------------------------------------------    
    # Define the MLP
    class MLP(nn.Module):
        def __init__(self, in_features = X_train.shape[1], h1 =nb_neurons_l1, h2=nb_neurons_l2, h3=nb_neurons_l3, out_features = y_train.shape[1]):
            #Connecting each layer
            super(MLP, self).__init__()
            self.fc1 = nn.Linear(in_features,h1)
            self.fc2 = nn.Linear(h1,h2)
            self.fc3 = nn.Linear(h2,h3)
            self.fc4 = nn.Linear(h3,out_features)

        def forward(self, x):
            #define the activation function 
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            x = torch.sigmoid(self.fc4(x)) #the last activation function for classification is typically a sigmoid
            return x
        
    # Create the MLP
    model = MLP()

    # Define the loss function and the optimizer
    criterion = nn.BCELoss()  # typical loss function for binary classification problem
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training the model
    for epoch in range(num_epochs):
        # Forward pass
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        
        # Backward pass and optimisation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item()}')
            
    return model
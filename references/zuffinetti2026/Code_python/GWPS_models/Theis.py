import numpy as np
from scipy.special import expn
from numpy.polynomial.polynomial import Polynomial


def Theis(Hbs_mat, Hst_mat, Hmp_mat, T_mat, S_mat, rb_mat, beta_mat, P_mat, lambda_mat,time_step, Nbrmin, ii, jj, dt):

## Theis 
# gives the pumping flow rate profiles by simulating the drawdown with the solution from the Theis equation assuming an unsteady flow rates (Bear, 1979)
# It also gives the number of minutes the motor-pump has to stop during the simulation period due to the water level reaching the motor-pump

#------------------------------------------------------------------------------
# Input data:

# Hbs_mat = static water depth between the ground level to the saturated zone; format = np.array of size len(I)xlen(J); unit = m
# Hst_mat = saturated thickness of the aquifer; format = np.array of size len(I)xlen(J)); unit = m
# Hmp_mat = motor-pump depth between the ground level to the motor-pump; format = np.array of size len(I)xlen(J); unit = m
# T_mat = aquifer transmissivity; format = np.array of size len(I)xlen(J); unit = m2/s
# S_mat = storativity/specific yield; between 0 and 1; format = np.array of size len(I)xlen(J); unit = (-)
# rb_mat = borehole radius; format = np.array of size len(I)xlen(J); unit = m
# beta_mat = borehole losses coefficient; format = np.array of size len(I)xlen(J); unit = s2/m5
# P_mat = Power supply time serie; format = np.array of size len(I)xlen(J)x(Nbr_jour_etudie*24*60/time_step); unit = W
# lambda_mat = quadratic losses coefficient; format = np.array of size len(I)xlen(J); unit = s2/m5
#time_step = temporal resolution of irradiance data; unit = min
#Nbr_jour_etudies = Number of Pumping days considered for the simulation; unit = day
# I = COnsidered lines in the input data matrixes of the study area; which corresponds to the latitude; format = np.array of shape I.shape[0]
# J = COnsidered columns in the input data matrixes of the study area; which corresponds to the longitude; format = np.array of shape J.shape[0]
#dt = shutdown time when the motor-pump stop due to the water level reaching the motor-pump; unit = min


#------------------------------------------------------------------------------
# Output data

# Q_final = pumping flow rate time series, format = np.array of size len(I)xlen(J)x(Nbr_jour_etudie*24*60/time_step); unit = m3/s
# Nbrmin_arret_final = number of minutes the motor-pump has to stop during the simulation period due to the water level reaching the motor-pump, format: np.array of size len(I)xlen(J); unit = min

#------------------------------------------------------------------------------

    l = np.nan  # Variable for the shutdown of the pump
    # Extract pixel data
    rb = rb_mat[ii, jj]
    Hbs = Hbs_mat[ii, jj]
    Hst = Hst_mat[ii, jj]
    T = T_mat[ii, jj]
    S = S_mat[ii, jj]
    beta = beta_mat[ii, jj]
    Hmp = Hmp_mat[ii, jj]
    lam = lambda_mat[ii, jj]
    
    if (
        np.isnan(Hst) or np.isnan(Hbs) or np.isnan(T) or np.isnan(S) or
        np.isnan(rb) or np.isnan(P_mat[ii, jj, :]).any() or np.isnan(beta) or
        np.isnan(Hmp) or np.isnan(lam)
    ):
        Q = np.full((Nbrmin // time_step), np.nan)
        Hb = np.full((Nbrmin // time_step), np.nan)
        Nbrmin_arret_pompe = np.nan
    else:
        
        Q = []
        Hb = []
        Nbrmin_arret_pompe = 0
        well_functionR = []
        
        def funR(x):
            return np.exp(-(rb**2) * S / (4 * T * x)) / x
        
        for t in range(Nbrmin // time_step):
            
            # Power supply at time t
            if t > l and t < l + (dt / time_step):
                P_loop = 0
            else:
                P_loop = P_mat[ii, jj, t]
                l = np.nan
            
            if t == 0:
                well_functionR.append(
                    (expn(1,(rb**2) * S / (4 * T * (60 * time_step * (t+1)))))/ (4 * np.pi * T)
                    )
            else:
                well_functionR.append(
                    (expn(1,(rb**2) * S / (4 * T * (60 * time_step * (t+1)))) - expn(1,(rb**2) * S / (4 * T * (60 * time_step * (t)))))/ (4 * np.pi * T)
                    )
                    
            somme = sum(
                Q[n] * well_functionR[t - n] for n in range(t)
            ) if t > 0 else 0
            # if t > 0:
            #     Q_interm = np.array(Q)
            #     well_functionR_interm = np.array(well_functionR)
            #     somme_all = np.convolve(Q_interm, well_functionR_interm, mode='full')
    
            #     somme = somme_all[t]
            # else:
            #     somme = 0
        
            if P_loop == 0:
                Q.append(0)
            else:
                coeffs = [-P_loop / (1000 * 9.81),(Hbs + somme),well_functionR[0],lam]
                roots = Polynomial(coeffs).roots()
                valid_roots = [r.real for r in roots if np.isreal(r) and r.real >= 0]
                if valid_roots:
                    if len(valid_roots) == 1:
                        Q.append(valid_roots[0])
                    elif len(valid_roots)>1:
                        raise ValueError('More than 1 physical solutions for Q') #Never happens
                else:
                    Q.append(0)
                    l = t
                    Nbrmin_arret_pompe += dt
        
                Hbd = somme + Q[t] * well_functionR[0] + beta * Q[t] ** 2
                if not valid_roots or Hbd + Hbs > Hmp:
                    Q[-1] = 0
                    l = t
                    Nbrmin_arret_pompe += dt
            Hb.append(somme + Q[t] * well_functionR[0] + beta * Q[t] ** 2 + Hbs)
    
    
    
    return Q, Nbrmin_arret_pompe,Hb
    


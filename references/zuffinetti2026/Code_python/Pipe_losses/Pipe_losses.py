import numpy as np
from scipy.optimize import fsolve, curve_fit



# Variables ------------------------------------------------------------------
D = 0.03#0.052 #Pipes diameter, in meter
epsilon = 0 #Pipes roughness, in meter

# Parameters ------------------------------------------------------------------
rho = 1000  # kg/m^3
g = 9.81  # m/s^2
visc = 1e-6  # m^2/s

# Function definitions --------------------------------------------------------
def Pipe_losses_fun(D, L, epsilon, Q_pump):
    v_water = Q_pump / (np.pi * (D / 2) ** 2)  # m/s
    Re = v_water * D / visc  # Reynolds number

    if Re <= 3000:
        f = 64 / Re
    else:
        def colebrook(f):
            return -2*np.log(((epsilon/D)/3.7)+(2.51/(Re*np.sqrt(f))))-(1/np.sqrt(f))

        f_initial_guess = 1e-3
        f = fsolve(colebrook, f_initial_guess)[0]

    H_friction = f * (L * v_water**2) / (2 * D * g)
    k1b = 1.5  # Munson value for the 90° threaded elbow
    kk = k1b  # Expansion neglected
    H_fittings = kk * (v_water**2 / (2 * g))
    K = 8 * kk / (np.pi**2 * g * D**4)

    return H_friction, H_fittings, Re, K

def createFit(Q_pump_val2, L_val2, H_friction):
    def model(x, a):
        Q, L = x
        return a * Q**2 * L

    popt, pcov = curve_fit(model, (Q_pump_val2, L_val2), H_friction, p0=[0.72])
    a = popt[0]

    # Goodness of fit calculation
    residuals = H_friction - model((Q_pump_val2, L_val2), a)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((H_friction - np.mean(H_friction))**2)
    r_squared = 1 - (ss_res / ss_tot)

    fitresult = {'a': a}
    gof = {'rsquare': r_squared}


    return fitresult, gof

def compute_nrmse(y, f, c=True):
    if not np.all(np.shape(y) == np.shape(f)):
        raise ValueError("Y and F must be the same size")
    
    # Remove NaN values
    valid = ~np.isnan(y) & ~np.isnan(f)
    y = y[valid]
    f = f[valid]

    if c:
        r2 = max(0, 1 - np.sum((y - f)**2) / np.sum((y - np.mean(y))**2))
    else:
        r2 = 1 - np.sum((y - f)**2) / np.sum(y**2)
        if r2 < 0:
            print("Consider adding a constant term to your model")
            r2 = 0

    nrmse = np.sqrt(np.sum((y - f)**2) / np.sum(y**2))
    n = len(y)
    nrmse2 = np.sqrt(np.sum((y - f)**2) / n) / np.max(y)

    return r2, nrmse, nrmse2

# Q and L varying to find K et nu by fitting ----------------------------------
N = 50
Q_pump_val = np.linspace(1e-6, 5e-3, N)
L_val = np.linspace(10, 500, N)
Q_pump_val2, L_val2 = np.meshgrid(Q_pump_val, L_val)
Q_pump_val2 = Q_pump_val2.flatten()
L_val2 = L_val2.flatten()

H_friction = []
H_fittings = []
Re = []
K = []

for i in range(len(Q_pump_val2)):
    Q_pump = Q_pump_val2[i]
    L = L_val2[i]
    hf, hfittings, re, k = Pipe_losses_fun(D, L, epsilon, Q_pump)
    H_friction.append(hf)
    H_fittings.append(hfittings)
    Re.append(re)
    K.append(k)

H_friction = np.array(H_friction)
H_fittings = np.array(H_fittings)

fitresult, gof = createFit(Q_pump_val2, L_val2, H_friction)
vu = fitresult['a']
R2 = gof['rsquare']
H_friction_recomputed = vu * Q_pump_val2**2 * L_val2
diff = np.abs(H_friction - H_friction_recomputed)
max_diff_index = np.argmax(diff)


_, _, nrmse2 = compute_nrmse(H_friction, H_friction_recomputed)
nrmse2 = nrmse2 * 100  # Results of nrmse2 are given in the article

# Displaying results ----------------------------------------------------------

print(f"K (for Junction losses coefficient): {np.round(K[0])} m-5 s2")
print(f"vu (for Linear pipe coefficient): {np.round(vu)} m-6 s2")

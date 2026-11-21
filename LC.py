import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
###Defining the varactor diode characterisitcs as in the paper Soliton Waves in Lossy Nonlinear Transmission Lines[...] by Sekulic

###Physical characteristics:
alpha = -0.25 #V^-1
beta= 0.0196 #V^-2
v_bias= 3#the bias voltage, changes the capacitor's operating point
N=200 #number of cells, in this case the first and last ones are the same
V_peak= 1#V, the maximum value of our pulse
V_max= 15#V, the maximum voltage allowed by the varactor
a=(alpha + 3*beta*v_bias)* V_peak/(1+2*alpha*v_bias+3*beta*v_bias**2)
b=beta*V_peak**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

#For the first iteration, we consider the case where alpha<0 and beta >0
#if beta <= 0 or alpha >= 0 :
#    raise ValueError ('Beta must be positive and alpha must be negative')

###Voltage limits defined for the operating intervals:
V_minus = - (alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)
V_plus=  (-alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)

def initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0):
    #For the first iteration, we consider the case where alpha<0 and beta >0
    if beta <= 0 or alpha >= 0 :
        raise ValueError ('Beta must be positive and alpha must be negative')
    #We use the convention that the varactor diode is reverse biased if the bias voltage is positive

    if v_bias < 0:
        raise ValueError ('The bias voltage v_bias must be positive in order to reverse bias the diode')

    #Voltage limits defined for the operating intervals:
    V_minus = - (alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)
    V_plus=  (-alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)

    #Reconstructing the dimensional voltage, in case we check for an all zero case
    v= state_vector0[:N] * V_peak

    #Valid intervals: for now we will use strict inequalities
    lower_interval = ((v >= - v_bias) & (v < V_minus - v_bias))
    upper_interval = ((v > V_plus - v_bias) & (v < V_max - v_bias))

    #first checking if all values are in a valid interval
    valid = lower_interval | upper_interval

    if not np.all(valid):
        invalid_nodes = np.where (~valid)[0]

        raise ValueError(f'Invalid voltage at nodes: {invalid_nodes}')

    #Once we know that all values are in a valid interval, we check if they are in the same interval:
    intervals = np.where (lower_interval, 0, 1) #we return 0 for the lower interval, 1 for the upper interval
    if not np.all(intervals == intervals[0]):
        raise ValueError (f'Initial voltages belong to different (valid) capacitance intervals')

    return int(intervals[0])

###For the first iteration we will consider periodic boundary conditions
###We use dimensionless quantities

###Initial state of the system:
v0=np.zeros(N)
i0=np.zeros(N)
state_vector0=np.concatenate((v0,i0)) #vector that holds all v and i's at a certain time

#Making sure that the peak voltage is actually obtained:
if np.max(v0) != 1:
    V_peak = V_peak * np.max(v0)

a=(alpha + 3*beta*v_bias)* V_peak/(1+2*alpha*v_bias+3*beta*v_bias**2)
b=beta*V_peak**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

#using the initial check
interval = initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0)



def time_derivatives (t,state_vector): #returns a vector that gives the time derivatives of the state_vector components at time t
    v=state_vector[:N]
    i=state_vector[N:]

    v_time_derivated = (np.roll(i,1)-i)/(1+2*a*v+3*b*v**2)
    i_time_derivated = v - (np.roll(v,-1))

    return np.concatenate((v_time_derivated, i_time_derivated))

###the dimensionless time is considered the number (or fraction) of capacitor time constants
t_start=0.0
t_end=20
t_eval = np.linspace(t_start, t_end, 500) #times at which the solution is stored

sol=solve_ivp (time_derivatives, (t_start, t_end), state_vector0, method='DOP853', t_eval=t_eval,  rtol=1e-8,
    atol=1e-10) # a convergence test is needed for determining the sufficient rtol and atol values

n=np.arange (N)
#we want to graph the equilibrium profile at t=0
v_values = sol.y[:N,:]

plt.plot (n, v_values[:,0])
plt.xlabel("Node index")
plt.ylabel("Dimensionless voltage")
plt.title("Voltage perturbation distribution at initial time")
plt.grid()
plt.show()

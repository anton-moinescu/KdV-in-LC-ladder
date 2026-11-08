import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
###Defining the varactor diode characterisitcs as in the paper Soliton Waves in Lossy Nonlinear Transmission Lines[...] by Sekulic

alpha = -0.25 #V^-1
beta= 0.0196 #V^-2
V_max= 1#defined as the peak voltage
v_bias= 3#the bias voltage, changes the capacitor's operating point
a=(alpha + 3*beta*v_bias)* V_max/(1+2*alpha*v_bias+3*beta*v_bias**2)
b=beta*V_max**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

if (V_max>v_bias):
    print ("The peak voltage is too high, it must be lower than the bias voltage")

###For the first iteration we will consider periodic boundary conditions
###We use dimensionless quantities

N=200 #number of cells, in this case the first and last ones are the same
v0=np.zeros(N)
i0=np.zeros(N)
state_vector0=np.concatenate((v0,i0)) #vector that holds all v and i's at a certain time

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

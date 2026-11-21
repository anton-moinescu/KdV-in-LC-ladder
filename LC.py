import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
###Defining the varactor diode characterisitcs as in the paper Soliton Waves in Lossy Nonlinear Transmission Lines[...] by Sekulic

###Physical characteristics:
alpha = -0.25 #V^-1
beta= 0.0196 #V^-2
v_bias= 3#V the bias voltage, changes the capacitor's operating point
#v_bias=0
N=200 #number of cells, in this case the first and last ones are the same
V_peak= 0.001#V, the maximum value of our pulse
V_max= 15#V, the maximum voltage allowed by the varactor

###We use dimensionless quantities
###Simulation characterisitics:
###the dimensionless time is considered the number (or fraction) of capacitor time constants
t_start=0.0
t_end=200
t_eval = np.linspace(t_start, t_end, 500) #times at which the solution is stored

#For the first iteration, we consider the case where alpha<0 and beta >0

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
        raise ValueError ('Initial voltages belong to different (valid) capacitance intervals')

    return int(intervals[0])

#solve_ivp requires a function for the time derivatives of 2 arguments: time and the state vector
#in order to avoid global variables, inside solve_ivp we will call a function that returns that time derivative function of 2 arguments
#the function defines a, b and N for the time derivative function
def make_time_derivatives (alpha, beta, v_bias, V_peak, N):
    a=(alpha + 3*beta*v_bias)* V_peak/(1+2*alpha*v_bias+3*beta*v_bias**2)
    b=beta*V_peak**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

    def time_derivatives(t, state_vector):
        v=state_vector[:N]
        i=state_vector[N:]

        v_time_derivated = (np.roll(i,1)-i)/(1+2*a*v+3*b*v**2)
        i_time_derivated = v - (np.roll(v,-1))

        return np.concatenate((v_time_derivated, i_time_derivated))

    return time_derivatives
#function that generates a right moving sine wave for both the voltage and current, in the linear approximation
#the voltage amplitude is supposed to be 1 in adminesional quantities, and it must be equal to the current amplitude
def sinusoidal_state_lin_approx (m, N): #m is the integer from which k results, 0< m < N/2
    if not (0<m<N/2) or type(m) is not int:
        raise ValueError ('m must be an integer between 0 and N/2, excluding the limits')
    v0 = np.zeros(N)
    i0 = np.zeros(N)
    n = np.arange(N)
    k = 2 * np.pi * m /N
    v0 = np.cos (k*n)
    i0 = np.cos (k*(n+1/2))
    return np.concatenate ((v0,i0))

def solution (alpha, beta, v_bias, V_peak, N, t_start, t_end, t_eval, state_vector0):
    return solve_ivp (make_time_derivatives(alpha, beta, v_bias, V_peak, N), (t_start, t_end), state_vector0, method='DOP853', t_eval=t_eval,  rtol=1e-8, atol=1e-10)

def plot_voltage_position_time(sol, N): #sol must be the return of a solve_ivp call

    v_values = sol.y[:N, :]
    #node and time coordinates
    n = np.arange(N)
    t = sol.t
    #coordinate grids
    t_grid, n_grid= np.meshgrid(t, n) # we must put them in this order to match the dimensions of v_values

    # Create the figure and 3D axes
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the voltage surface
    surface = ax.plot_surface(
        n_grid,
        t_grid,
        v_values,
        cmap='viridis',
        edgecolor='none'
    )

    # Axis labels
    ax.set_xlabel('Node index n')
    ax.set_ylabel('Dimensionless time')
    ax.set_zlabel('Dimensionless voltage')

    ax.set_title('Voltage time evolution')

    # Add a color bar
    fig.colorbar(surface, ax=ax, label='Voltage')

    plt.show()

def plot_current_position_time(sol, N): #sol must be the return of a solve_ivp call

    i_values = sol.y[N:, :]
    #node and time coordinates
    n = np.arange(N) + 0.5 # the currents are palced between nodes
    t = sol.t
    #coordinate grids
    t_grid, n_grid= np.meshgrid(t, n) # we must put them in this order to match the dimensions of v_values

    # Create the figure and 3D axes
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the voltage surface
    surface = ax.plot_surface(
        n_grid,
        t_grid,
        i_values,
        cmap='viridis',
        edgecolor='none'
    )

    # Axis labels
    ax.set_xlabel('Node index n')
    ax.set_ylabel('Dimensionless time')
    ax.set_zlabel('Dimensionless current')

    ax.set_title('Current time evolution')

    # Add a color bar
    fig.colorbar(surface, ax=ax, label='Current')

    plt.show()



###For the first iteration we will consider periodic boundary conditions


###Initial state of the system:
m=1
state_vector0=sinusoidal_state_lin_approx(m,N) #vector that holds all v and i's at a certain time

#Making sure that the peak voltage is actually obtained:
if np.max(state_vector0[:N]) != 1:
    V_peak = V_peak * np.max(v0)

#using the initial check
interval = initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0)



#sol=solve_ivp (make_time_derivatives(alpha, beta, v_bias, V_peak, N), (t_start, t_end), state_vector0, method='DOP853', t_eval=t_eval,  rtol=1e-8,
#    atol=1e-10) # a convergence test is needed for determining the sufficient rtol and atol values

sol = solution (alpha, beta, v_bias, V_peak, N, t_start, t_end, t_eval, state_vector0)

###Checking if the integration was completed
if not sol.success:
    raise RuntimeError(sol.message)

n=np.arange (N)
v_values = sol.y[:N,:]

#observing how the voltage of a the middle node changes in time

#plt.plot (t_eval, v_values[int (N/2),:])
#plt.xlabel("time")
#plt.ylabel(f"Adimensional voltage")
#plt.title (f"time evolution of the {int (N/2)}th node in the m = {m} sinusoidal mode")
#plt.grid()
#plt.show()
#plt.plot (n, v_values[:,0])
#plt.xlabel("Node index")
#plt.ylabel("Dimensionless voltage")
#plt.title("Voltage perturbation distribution at initial time")
#plt.grid()
#plt.show()

voltage_plot = plot_voltage_position_time(sol, N)
current_plot = plot_current_position_time(sol, N)

import math
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#####
###FUNCTIONS NECESSARY FOR GETTING THE SOLUTION
###THE INITIAL DISTRIBUTION IS CHECKED TO MAKE SURE C > 0 WHEN CALLING THE SOLUTION FUNCTION


#check function for the capacitance in the initial distribution, in the case when we suppose alpha<0 and beta >0
def initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0):
    #For the first iteration, we consider the case where alpha<0 and beta >0
    if beta <= 0 or alpha >= 0 :
        raise ValueError ('Beta must be positive and alpha must be negative')
    #We use the convention that the varactor diode is reverse biased if the bias voltage is positive
    #We also suppose that we have 2 voltage intervals, thus the discriminant must be larger than 0:
    if (alpha**2 - 3*beta <= 0) :
        raise ValueError ('alpha**2 - 3*beta must be larger than 0')

    if v_bias < 0:
        raise ValueError ('The bias voltage v_bias must be positive in order to reverse bias the diode')

    #Voltage limits defined for the operating intervals:
    V_minus = - (alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)
    V_plus=  (-alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)

    if len (state_vector0) % 2 != 0:
        raise ValueError ("The state vector was not correctly genereated: it must have an even length")
    N =state_vector0.shape[0] // 2
    #Reconstructing the dimensional voltage, in case we check for an all zero case
    v= state_vector0[:N] * V_peak

    #Valid intervals: for now we will use strict inequalities
    lower_interval = ((v >= - v_bias) & (v < min (V_minus, V_max) - v_bias))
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


### we need a function to check that we remained in the initial interval
### instead of checking for the condition on each node, we search for the node that is closest to failing the condition and see if it does
### the function gives solve_ivp a function that checks when the difference between that closest node and the limit is 0
### an exception case must be made fot the case when v - v_bias = 0 (when the lower boundary of the lower interval is reached), when we are still in a physical state
def make_interval_check_event (alpha, beta, v_bias, V_peak, V_max ,interval):

    ### the voltage boundaries are in dimensional quantities
    V_minus = - (alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)
    V_plus=  (-alpha + np.sqrt (alpha**2 - 3*beta)) / (3*beta)

    if (interval == 0): #lower interval case
        lower_boundary = -v_bias
        upper_boundary = min (V_minus, V_max) - v_bias

    if (interval == 1): #upper interval case
        lower_boundary = V_plus - v_bias
        upper_boundary = V_max - v_bias


    def interval_check_event (t, state_vector):
        N = state_vector.shape [0] //2 ### we are assuming periodic boundary conditions
        v = state_vector [:N]
        ###Reconstructing the dimensional voltage signal:
        v = v * V_peak

        lower_distance = np.min (v) - lower_boundary
        upper_distance = upper_boundary - np.max (v)

        return min (lower_distance, upper_distance)

    interval_check_event.terminal = True ### stopping the integration if interval_check_event returns 0 or lower
    interval_check_event.direction = -1 ### going from a positive distance to a negative distance

    return interval_check_event

### the adimensional voltage is obtained by substracting the bias and divinding by the peak voltage
### we thus want the maximum value of our adimensional voltage to be 1
### we consider that the given peak voltage is the true one, so we have to adjust the voltage such that it's maximum value is 1
### we consider that there is no additional bias voltage that was not accounted for (to do later):
#def voltage_adjusting (state_vector0, N):
#    if (np.max (abs (state_vector0[:N])) != 0 ):
#        if (np.max (abs (state_vector0[:N])) != 1):
#            state_vector0 = state_vector0 /  np.max( abs(state_vector0[:N]))
#    else:
#        state_vector0[:N] = np.zeros (len (state_vector0[:N]))

#    return state_vector0 ###DO WE NEED TO ADJUST THE CURRENT ALSO?s


def total_energy (alpha, beta, v_bias, V_peak, state_vector): #in dimensionless units, state_vector can be stationary (at 1 moment) or time dependent (meaning the time evolution)
    a=(alpha + 3*beta*v_bias)* V_peak/(1+2*alpha*v_bias+3*beta*v_bias**2)
    b=beta*V_peak**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

    N = state_vector.shape [0] //2

    v = state_vector [:N]
    i = state_vector [N:]

    energy = np.sum (v**2 /2 + 2 * a * v**3 / 3 + 3* b * v**4 / 4 + i**2 / 2, axis = 0)

    if energy[0] != 0:
        relative_error = (energy - energy[0]) / abs(energy[0])
    else:
        relative_error = energy - energy[0]

    return energy , relative_error





#solve_ivp requires a function for the time derivatives of 2 arguments: time and the state vector
#in order to avoid global variables, inside solve_ivp we will call a function that returns that time derivative function of 2 arguments
#the function defines a, b and N for the time derivative function
def make_time_derivatives (alpha, beta, v_bias, V_peak):
    a=(alpha + 3*beta*v_bias)* V_peak/(1+2*alpha*v_bias+3*beta*v_bias**2)
    b=beta*V_peak**2/(1+2*alpha*v_bias+3*beta*v_bias**2)

    def time_derivatives(t, state_vector):

        N=state_vector.shape[0]//2
        v=state_vector[:N]
        i=state_vector[N:]

        v_time_derivated = (np.roll(i,1)-i)/(1+2*a*v+3*b*v**2)
        i_time_derivated = v - (np.roll(v,-1))

        return np.concatenate((v_time_derivated, i_time_derivated))

    return time_derivatives

def ivp_tol_conv_test (alpha, beta, v_bias, V_peak, t_start, t_end, t_eval, state_vector0, V_max, rtol_min, rtol_max, atol_min, atol_max, resolution_factor):

    rtol_values_number =  int (round (np.log10(rtol_max / rtol_min)) * resolution_factor)  + 1
    print (rtol_values_number)
    rtol_values = np.geomspace (rtol_min, rtol_max, rtol_values_number)

    atol_values_number =  int (round (np.log10(atol_max / atol_min)) * resolution_factor)  + 1
    print (atol_values_number)
    atol_values = np.geomspace (atol_min, atol_max, atol_values_number)
    print (len (atol_values))

    max_energy_rel_errors = np.zeros ((len (rtol_values), len (atol_values)))
    #print (max_energy_rel_errors)

    for i in range (0, len (rtol_values)):
        for j in range (0, len (atol_values)):
           sol = solution (alpha, beta, v_bias, V_peak, t_start, t_end, t_eval, state_vector0, V_max, rtol_values [i], atol_values [j])
           energy , relative_error =  total_energy (alpha, beta, v_bias, V_peak, sol.y)
           max_energy_rel_errors[i,j] = np.max( np.abs(relative_error))

    #Plotting a heatmap of the maximum relative errors of the energy for each atol and rtol value

    fig = plt.figure(figsize=(14, 6))

    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1, 1, 0.05],
        wspace=0.3
    )

    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1])
    ]

    cax = fig.add_subplot(gs[0, 2])


    #We want a common color scale for both plots
    vmin = np.nanmin(max_energy_rel_errors)
    vmax = np.nanmax(max_energy_rel_errors)

    #linear plot with equally spaced cells, labelled by actual tolerances

    x_indices = np.arange(len(atol_values))
    y_indices = np.arange(len(rtol_values))

    mesh_linear = axes[0].pcolormesh(
        x_indices,
        y_indices,
        max_energy_rel_errors,
        shading='nearest',
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )

    axes[0].set_xticks(x_indices)
    axes[0].set_yticks(y_indices)

    axes[0].set_xticklabels(
        [f'{value:.0e}' for value in atol_values],
        rotation=45,
        ha='right'
    )

    axes[0].set_yticklabels(
        [f'{value:.0e}' for value in rtol_values]
    )

    axes[0].set_xlim(-0.5, len(atol_values) - 0.5)
    axes[0].set_ylim(-0.5, len(rtol_values) - 0.5)

    axes[0].set_xlabel('atol values')
    axes[0].set_ylabel('rtol values')
    axes[0].set_title('Equal-sized cells (indexed axes)')

    #logarithmic scale
    mesh_log = axes[1].pcolormesh(
        atol_values,
        rtol_values,
        max_energy_rel_errors,
        shading='nearest',
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )

    axes[1].set_xscale('log')
    axes[1].set_yscale('log')

    axes[1].set_xlim(atol_values.min(), atol_values.max())
    axes[1].set_ylim(rtol_values.min(), rtol_values.max())

    axes[1].set_xlabel('atol values')
    axes[1].set_ylabel('rtol values')
    axes[1].set_title('Logarithmic scale')


    #Colorbar in its own axis
    fig.colorbar(
        mesh_log,
        cax=cax,
        label='Maximum energy relative error'
    )


    # Display plot
    plt.show()






def solution (alpha, beta, v_bias, V_peak, t_start, t_end, t_eval, state_vector0, V_max, rtol, atol):
    #Making sure that the peak voltage is actually obtained:
    if (V_peak < 0):
        raise ValueError ("The peak voltage must be positive (even if we want a hole-like signal)")
    ### in the first versions, we request that the voltage is normalised, such that the maximum voltage corresponds to the peak voltage
    ### we also suppose that there is no bias voltage that we have not accounted for (and thus remained in the dimensionless voltage)
    N = state_vector0.shape[0] // 2
    if (np.max (abs (state_vector0[:N]) ) == 0):
        V_peak = 0
    elif (np.max (abs (state_vector0[:N])) != 1):
        raise ValueError ("The voltage must be normalised such that the maximum voltage is 1")

#    if np.max(state_vector0[:N]) != 1:
#        V_peak = V_peak * np.max(state_vector0[:N]) #we change the peak voltage to be the real peak
#        if (np.max (state_vector0[:N]) != 0):
#            state_vector0 = state_vector0 / np.max (state_vector[:N])
#        else:
#            state_vector0 = np.zeros (len (state))
    #checking the C > 0 condition:
    initial_interval = initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0) #must make a check that runs during the integration
    interval_check_event = make_interval_check_event (alpha, beta, v_bias, V_peak, V_max, initial_interval)
    sol = solve_ivp (make_time_derivatives(alpha, beta, v_bias, V_peak), (t_start, t_end), state_vector0, method='DOP853', t_eval=t_eval, rtol = rtol, atol = atol, events = interval_check_event)

    if not sol.success:
        raise RuntimeError(sol.message)

    if sol.status == 1: #in case the system reached the boundary of the initial interval
        print("The positive capacitance limit was reached at:",
            sol.t_events[0])

    return sol

#####

#FOURIER FUNCTIONS
#we want a fft function that can analyse both the current and voltage distributions, either at one moment or multiple moments
#we first define a function that checks just one spatial mode
def single_mode_spatial_fft (values, m): #values must be a vector of the form of sol[:N,]: N values for voltage / current, at different times
    N = values.shape[0]

    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise ValueError("m must be an integer")

    if not (0 <= m <= N):
        raise ValueError("m must be between 0 and N-1, including the limits")

    values_fourier = np.fft.fft (values, axis = 0) / N
    mode = values_fourier[m]

    return mode


# we want now a function that checks for all modes, and returns the coefficients
def complete_spatial_fft (values): #values must be a vector of the form of sol[:N,]: N values for voltage / current, at different times
    N = values.shape[0]
    fft_components = np.fft.fft(values, axis=0)/N
    comp_amplitudes = np.abs (fft_components)

    if values.ndim == 1:
        comp_phases = np.angle (fft_components)
    if values.ndim == 2:
        comp_phases = np.unwrap (np.angle(fft_components), axis = 1) #unwrap lets the phase grow with time without angle-like periodicity

    k_values = 2*np.pi*np.fft.fftfreq(N, d=1) #we will use wavenumbers k to graph the fourier transform


    return fft_components, comp_amplitudes, comp_phases, k_values



#especially when plotting, we want to focus on the region of k space that contains k values above a certain relative limit
def k_amplitude_selection (amplitudes, rel_limit):

    if amplitudes.ndim != 2:
        raise ValueError("amplitudes must be a 2D array of the form (modes, times)")

    if not (0 <= rel_limit < 1):
        raise ValueError("rel_limit must be in the [0,1) interval")

    individual_max_amplitudes = np.max (amplitudes, axis=1) #for each k value, we search the maximum value of the amplitude in time
    max_amplitude = np.max (individual_max_amplitudes) #the maximum amplitude of the k values, use to determine the absolute limit under which we ignore the amplitudes
    relevant_modes =  individual_max_amplitudes > rel_limit * max_amplitude
    return relevant_modes





#####
###Initial distribution functions

###Sinusoidal right moving wave, equilibrium solution for the linear approximation
def sinusoidal_state_lin_approx (m, N): #m is the integer from which k results, 0< m < N/2
#    if not (0<m<N/2) or type(m) is not int:
#        raise ValueError ('m must be an integer between 0 and N/2, excluding the limits')
    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise ValueError("m must be an integer")

    if not (0 < m < N/2):
        raise ValueError("m must be between 0 and N/2, excluding the limits")
    v0 = np.zeros(N)
    i0 = np.zeros(N)
    n = np.arange(N)
    k = 2 * np.pi * m /N
    v0 = np.cos (k*n)
    i0 = np.cos (k*(n+1/2))
    return np.concatenate ((v0,i0))





#####

#####LINEAR DIAGNOSTIC FUNCTIONS
#We want to investigate when the sinusoidal mode is no longer a valid solution (when the linear approximation is broken)

#Function for the evolution of the ratio of generated harmonics and the orginial harmonic
def linear_fft_coefs_ratios (initial_harmonic, sol):

    N = sol.y.shape[0] // 2
    t = sol.t

    voltage_vals = sol.y [:N,:]
    current_vals = sol.y [N:,:]

    voltage_amplitudes = np.abs ( np.fft.fft(voltage_vals, axis=0) / N )
    current_amplitudes = np.abs ( np.fft.fft(current_vals, axis=0) / N )

    #greatest common divider:
    g = math.gcd (N, initial_harmonic)

    #maximum order of independent harmonic modes generated, excluding the Niquist mode:
    H_max = (N // g - 1) // 2

    #orders of the higher harmonics generated by nonlinearity:
    harmonic_orders = np.arange (2, H_max + 1)

    #nonlinearities cause the appearace of modes of higher order than m0, that are exact multiples of it
    mode_indices = (harmonic_orders * initial_harmonic) % N
    conjugated_mode_indices = (-mode_indices) % N

    fundamental_conjugated_index = -(initial_harmonic) % N

    #Choosing for each pair of mode - conjugated mode only one representative
    pair_indices = np.minimum ( mode_indices, conjugated_mode_indices )

    #Checking for the Niquist mode
    if (N//g) % 2 == 0:

        nyquist_index = N // 2

        pair_indices = np.append(pair_indices, nyquist_index)

    #Ordering by modes m
    sort_order = np.argsort (pair_indices)
    pair_indices = pair_indices[sort_order]

    # Corresponding conjugate indices
    pair_conjugated_indices = (-pair_indices) % N

    #If the Niquist mode exists:
    self_conjugated = (pair_indices == pair_conjugated_indices)

    #We are interested in how the ratio between each generated harmonic coefficient pair and the fundamental pair evolves in time
    voltage_fundamental_pair = np.sqrt( (voltage_amplitudes [initial_harmonic, :])**2 + (voltage_amplitudes [fundamental_conjugated_index, :])**2 )
    current_fundamental_pair = np.sqrt( (current_amplitudes [initial_harmonic, :])**2 + (current_amplitudes [fundamental_conjugated_index, :])**2 )

    voltage_upper_harmonics_pairs_values = np.sqrt( (voltage_amplitudes[pair_indices, :])**2 + (voltage_amplitudes[pair_conjugated_indices, :])**2)
    current_upper_harmonics_pairs_values = np.sqrt( (current_amplitudes[pair_indices, :])**2 + (current_amplitudes[pair_conjugated_indices, :])**2)

    #If the Niquist mode exists:
    self_conjugated = (pair_indices == pair_conjugated_indices)

    voltage_upper_harmonics_pairs_values[self_conjugated, :] = voltage_amplitudes[pair_indices[self_conjugated], :]
    current_upper_harmonics_pairs_values[self_conjugated, :] = current_amplitudes[pair_indices[self_conjugated], :]

    #Ratios
    voltage_ratios = voltage_upper_harmonics_pairs_values / voltage_fundamental_pair[None, :]
    current_ratios = current_upper_harmonics_pairs_values / current_fundamental_pair[None, :]

    return voltage_ratios, current_ratios, pair_indices


#A quantity analogous to Total Harmonic Distorsion (THD) is introduced, for both the voltage and current
#As the capacitor is the nonlinear element, the more relevant quantity will be the harmonic distorsion of the voltage

def spatial_harmonic_distorsion (initial_harmonic, sol):

    voltage_ratios, current_ratios, pair_indices = linear_fft_coefs_ratios (initial_harmonic, sol)

    voltage_SHD = np.sqrt (np.sum (voltage_ratios ** 2, axis = 0))
    current_SHD = np.sqrt (np.sum (current_ratios ** 2, axis = 0))

    return voltage_SHD, current_SHD




#####


###Plotting functions

def spatial_harmonic_distorsion_plot (initial_harmonic, sol):

    voltage_SHD, current_SHD = spatial_harmonic_distorsion (initial_harmonic, sol)

    time = sol.t

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(time, voltage_SHD)

    axes[0].set_xlabel('Non-dimensional time')
    axes[0].set_ylabel('SHD')
    axes[0].set_title('Voltage spatial harmonic distorsion')
    axes[0].grid()


    axes[1].plot(time, current_SHD)

    axes[1].set_xlabel('Non-dimensional time')
    axes[1].set_ylabel('SHD')
    axes[1].set_title('Current spatial harmonic distorsion')
    axes[1].grid()

    plt.tight_layout()
    plt.show()



def linear_fft_ratios_heatmap (initial_harmonic, sol):

    voltage_ratios, current_ratios, pair_indices = linear_fft_coefs_ratios (initial_harmonic, sol)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    mesh_v = axes[0].pcolormesh(
        pair_indices,
        sol.t,
        voltage_ratios.T,
        shading='nearest'
    )

    axes[0].set_ylabel('Dimensionless time')
    axes[0].set_xlabel('FFT mode index')
    axes[0].set_title('Voltage harmonic ratios')

    fig.colorbar(mesh_v, ax=axes[0], label='Voltage fourier coefficients ratios')


    mesh_i = axes[1].pcolormesh(
        pair_indices,
        sol.t,
        current_ratios.T,
        shading='nearest'
    )

    axes[1].set_ylabel('Dimensionless time')
    axes[1].set_xlabel('FFT mode index')
    axes[1].set_title('Current harmonic ratios')

    fig.colorbar(mesh_i, ax=axes[1], label='Current fourier coefficients ratios')

    plt.tight_layout()
    plt.show()


def linear_fft_max_ratios_plot (initial_harmonic, sol):

    voltage_ratios, current_ratios, pair_indices = linear_fft_coefs_ratios (initial_harmonic, sol)
    max_voltage_ratios = np.max (voltage_ratios, axis = 1)
    max_current_ratios = np.max (current_ratios, axis = 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].stem(pair_indices, max_voltage_ratios)

    axes[0].set_xlabel('FFT mode index')
    axes[0].set_ylabel('Maximum voltage coefficient ratio')
    axes[0].set_title('Maximum voltage harmonic ratios')
    axes[0].grid()


    axes[1].stem(pair_indices, max_current_ratios)

    axes[1].set_xlabel('FFT mode index m')
    axes[1].set_ylabel('Maximum current coefficient ratio')
    axes[1].set_title('Maximum current harmonic ratios')
    axes[1].grid()

    plt.tight_layout()
    plt.show()

#function for graphing the system's energy and energy relative deviation time evolution
def energy_plots (alpha, beta, v_bias, V_peak, sol):

    N = sol.y.shape [0]//2
    t = sol.t

    energy, relative_error = total_energy (alpha, beta, v_bias, V_peak, sol.y)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    #Energy plot
    axes[0].plot(t, energy)
    axes[0].set_xlabel("Dimensionless time")
    axes[0].set_ylabel("Dimensionless energy")
    axes[0].set_title("Energy evolution")
    axes[0].grid(True)

    # Relative energy error plot
    axes[1].plot(t, relative_error)
    axes[1].set_xlabel("Dimensionless time")
    axes[1].set_ylabel("Relative energy deviation")
    axes[1].set_title("Energy conservation error")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    return max (relative_error)





def complete_spatial_fft_surface_graph (values, sol, rel_limit):

    components, amplitudes, phases, k_vals = complete_spatial_fft (values)
    t=sol.t

    N= values.shape[0]
    coefficient_index = np.arange (0, N)

    k_plot = np.fft.fftshift(k_vals) #k_vals are returned in the order of the index, we want them centered around 0
    amplitudes_plot = np.fft.fftshift(amplitudes, axes=0) #we must also change the orders of the amplitude array


    #modifying the k axis in order to include only the relevant modes
    relevant_modes = k_amplitude_selection (amplitudes_plot, rel_limit)
    relevant_k = k_plot [relevant_modes]

    #determining the limits on the k axis
    k_max_allowed = np.max ( np.abs (k_plot))
    k_spacing = 2 * np.pi / N # interval between 2 consecutive k values
    #making sure that the new k axis doesn't exceed the previous k values, and that it includes some space around the selected k interval
    #as well as making sure that if the relevant_k interval is too narrow, we make it larger
    abs_k_limit = min (k_max_allowed, max (1.2 * np.max (abs(relevant_k)), 0.75 * k_spacing ))

    #extracting the k interval we want to plot
    selected_modes = np.abs (k_plot) <= abs_k_limit
    selected_k = k_plot [selected_modes]
    selected_amplitudes = amplitudes_plot [selected_modes,:]

    t_grid, k_grid = np.meshgrid (t, selected_k)

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')

    surface = ax.plot_surface(
        k_grid,
        t_grid,
        selected_amplitudes,
        cmap='viridis',
        edgecolor='none',
        rstride=1, #disabling the downsampling
        cstride=1
    )
    ax.set_xlim(-abs_k_limit, abs_k_limit)

    # Axis labels
    ax.set_xlabel('Wavenumber k')
    ax.set_ylabel('Dimensionless time')
    ax.set_zlabel('Coefficient amplitude')

    ax.set_title('Spatial Fourier time evolution')

    # Add a color bar
    fig.colorbar(surface, ax=ax, label='Fourier Coefficient Amplitude')

    plt.show()





#a better plot than the 3D graphs is a heatmap for the spatial fft
def complete_spatial_fft_heatmap (values, sol, rel_limit):
    components, amplitudes, phases, k_vals = complete_spatial_fft (values)
    t=sol.t

    N= values.shape[0]
    coefficient_index = np.arange (0, N)

    k_plot = np.fft.fftshift(k_vals) #k_vals are returned in the order of the index, we want them centered around 0
    amplitudes_plot = np.fft.fftshift(amplitudes, axes=0) #we must also change the orders of the amplitude array


    #modifying the k axis in order to include only the relevant modes
    relevant_modes = k_amplitude_selection (amplitudes_plot, rel_limit)
    relevant_k = k_plot [relevant_modes]

    #determining the limits on the k axis
    k_max_allowed = np.max ( np.abs (k_plot))
    k_spacing = 2 * np.pi / N # interval between 2 consecutive k values
    #making sure that the new k axis doesn't exceed the previous k values, and that it includes some space around the selected k interval
    #as well as making sure that if the relevant_k interval is too narrow, we make it larger
    abs_k_limit = min (k_max_allowed, max (1.2 * np.max (abs(relevant_k)), 0.75 * k_spacing ))

    #extracting the k interval we want to plot
    selected_modes = np.abs (k_plot) <= abs_k_limit
    selected_k = k_plot [selected_modes]
    selected_amplitudes = amplitudes_plot [selected_modes,:]

    fig, ax = plt.subplots(figsize=(11, 7))

    mesh = ax.pcolormesh(
        selected_k,
        t,
        selected_amplitudes.T, #we take the transpose to keep k on x and t on y
        shading='nearest',
        cmap='viridis'
    )

    # Labels
    ax.set_ylabel('Dimensionless time')
    ax.set_xlabel('Wave number k')
    ax.set_title('Spatial Fourier amplitude evolution')

    # Color bar
    fig.colorbar(mesh, ax=ax, label='Fourier Coefficient Amplitude')

    plt.show()



#The surface graph function doesn't ilustrate the discrete nature of Fourier components, so we need a bar plot instead
def complete_spatial_fft_bar_graph (values, sol, rel_limit):
    components, amplitudes, phases, k_vals = complete_spatial_fft (values)
    t=sol.t

    N= values.shape[0]
    coefficient_index = np.arange (0, N)

    k_plot = np.fft.fftshift(k_vals) #k_vals are returned in the order of the index, we want them centered around 0
    amplitudes_plot = np.fft.fftshift(amplitudes, axes=0) #we must also change the orders of the amplitude array


    #modifying the k axis in order to include only the relevant modes
    relevant_modes = k_amplitude_selection (amplitudes_plot, rel_limit)
    relevant_k = k_plot [relevant_modes]

    #determining the limits on the k axis
    k_max_allowed = np.max ( np.abs (k_plot))
    k_spacing = 2 * np.pi / N # interval between 2 consecutive k values
    #making sure that the new k axis doesn't exceed the previous k values, and that it includes some space around the selected k interval
    #as well as making sure that if the relevant_k interval is too narrow, we make it larger
    abs_k_limit = min (k_max_allowed, max (1.2 * np.max (abs(relevant_k)), 0.75 * k_spacing ))

    #extracting the k interval we want to plot
    selected_modes = np.abs (k_plot) <= abs_k_limit
    selected_k = k_plot [selected_modes]
    selected_amplitudes = amplitudes_plot [selected_modes,:]

    t_grid, k_grid = np.meshgrid (t, selected_k)

    #we are plotting a bar graph, we need to make sure the bars do not overlap
    #width of each bar
    dk = 2*np.pi/N #interval between 2 k values
    dt = np.min(np.diff(t)) #smallest time interval

    #we want a small separation between each bar, in order to evidentiate the discrete nature of the fft
    bar_width_k = 0.2*dk
    bar_width_t = 0.8*dt

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')

    surface = ax.bar3d(
    (k_grid - bar_width_k/2).ravel(),
    (t_grid - bar_width_t/2).ravel(),
    np.zeros_like(selected_amplitudes).ravel(),
    bar_width_k,
    bar_width_t,
    selected_amplitudes.ravel(),
    shade=True
    )


    ax.set_xlim(-abs_k_limit, abs_k_limit)

    # Axis labels
    ax.set_xlabel('Wavenumber k')
    ax.set_ylabel('Dimensionless time')
    ax.set_zlabel('Coefficient amplitude')

    ax.set_title('Spatial Fourier time evolution')

    # Add a color bar
    fig.colorbar(surface, ax=ax, label='Fourier Coefficient Amplitude')

    plt.show()





def plot_voltage_position_time(sol): #sol must be the return of a solve_ivp call\
    N = sol.y.shape[0]//2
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




def plot_current_position_time(sol): #sol must be the return of a solve_ivp call
    N= sol.y.shape[0]//2
    i_values = sol.y[N:, :]
    #node and time coordinates
    n = np.arange(N) + 0.5 # the currents are placed between nodes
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
#####

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import LC_functions as LC

###Physical characteristics:
alpha = -0.25 #V^-1
beta= 0.0196 #V^-2
v_bias= 0.5#V the bias voltage, changes the capacitor's operating point
N=200 #number of cells, assuming periodic BCs
V_peak= 0.001#V, the peak value of our pulse
V_max= 15#V, the maximum voltage allowed by the varactor

###We use dimensionless quantities
###Simulation characterisitics:
###the dimensionless time is considered the number (or fraction) of capacitor time constants
t_start=0.0
t_end=6400
t_eval = np.linspace(t_start, t_end, 500) #times at which the solution is stored

m= 3

if __name__ == "__main__":

    state_vector0= LC.sinusoidal_state_lin_approx (m, N)
    interval = LC.initial_check (alpha, beta, v_bias, V_peak, V_max, state_vector0)
    sol = LC.solution (alpha, beta, v_bias, V_peak, t_start, t_end, t_eval, state_vector0, V_max, 1e-8, 1e-10)
    #voltage_plot = LC.plot_voltage_position_time(sol)
    #current_plot = LC.plot_current_position_time(sol)

    #testing the single_mode_spatial_fft function for the initial distribution
    #initial_voltage_fft_mode=LC.single_mode_spatial_fft (state_vector0[:N], m)
    #initial_voltage_fft_mode_amplitude= np.abs (initial_voltage_fft_mode)
    #print (initial_voltage_fft_mode_amplitude)
    #print (np.angle (initial_voltage_fft_mode))


    #sol_voltage_fft_single_mode = LC.single_mode_spatial_fft (sol.y[:N,:], m)
    #sol_voltage_fft_single_mode_amplitude = np.abs (sol_voltage_fft_single_mode)
    #plt.plot (t_eval, sol_voltage_fft_single_mode_amplitude, "o")
    #plt.xlabel ("time")
    #plt.ylabel (f"value of the m={m} mode Fourier coefficient")
    #plt.show()

    #testing the full fft and graphing LC_functions
    #voltage_spatial_fft_surface_graph = LC.complete_spatial_fft_surface_graph (sol.y[:N,:], sol, 1e-3)
    #voltage_spatial_fft_bar_graph = LC.complete_spatial_fft_bar_graph (sol.y[:N,:], sol, 1e-3)
    voltage_spatial_fft_heatmap = LC.complete_spatial_fft_heatmap (sol.y[:N,:], sol, 1e-3)

    #testing the energy conservation plots
    #max_energy_relative_deviation = LC.energy_plots (alpha, beta, v_bias, V_peak, sol)
    #print (max_energy_relative_deviation)

    #conv_test = LC.ivp_tol_conv_test (alpha, beta, v_bias, V_peak, t_start, t_end, t_eval, state_vector0, V_max, 1e-12, 1e-7, 1e-12 , 1e-7, 3)

    #testing the fourier coefficients ratio for the linear case plots
    ratio_plot = LC.linear_fft_ratios_heatmap (m, sol)

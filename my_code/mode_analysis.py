import ecdtools
import numpy as np
#import matplotlib as plt
import matplotlib.pyplot as plt

import sys

file_path = 'test/ibis/hct1g08.ibs'
model_name = 'HCT1G08_OUTN_50'
component_name = '74HCT1G08_GW'

#file_path = 'test/ibis/xlx.ibs'
#model_name = 'HCT1G08_OUTN_50'
#component_name = '74HCT1G08_GW'


# Pullup and Pulldown data may need to adjusted by subtracting the clamp data if the output has clamps. 
# This is because the clamp data is gathered when the output is at high impedance. However, the pullup and pulldown data is gathered with the clamps still there.
# Therefore, the equations should not take this into account twice. This function performs the adjustment

# Plot function with two plots organised horizontally
def plot(table1, table2, xlabel, ylabel, title1, title2):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    
    line1 = ax1.plot(table1[:,0], table1[:,1], label='Typ')
    line2 = ax1.plot(table1[:,0], table1[:,2], label='Min')
    line3 = ax1.plot(table1[:,0], table1[:,3], label='Max')
    ax1.legend()
    ax1.grid(color='0.9')
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title1)
    
    line1 = ax2.plot(table2[:,0], table2[:,1], label='Typ')
    line2 = ax2.plot(table2[:,0], table2[:,2], label='Min')
    line3 = ax2.plot(table2[:,0], table2[:,3], label='Max')
    ax2.legend()
    ax2.grid(color='0.9')
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(ylabel)
    ax2.set_title(title2)
    
    fig.tight_layout(w_pad=5, h_pad=2)

    plt.show()

# Plot function with two plots organised horizontally
def plot_k_params(table1, table2, xlabel, ylabel, title1, title2):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    
    line1 = ax1.plot(table1[:,0], table1[:,1], label='Ku')
    line2 = ax1.plot(table1[:,0], table1[:,2], label='Kd')
    ax1.legend()
    ax1.grid(color='0.9')
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title1)
    
    line1 = ax2.plot(table2[:,0], table2[:,1], label='Ku')
    line2 = ax2.plot(table2[:,0], table2[:,2], label='Kd')
    ax2.legend()
    ax2.grid(color='0.9')
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(ylabel)
    ax2.set_title(title2)
    
    fig.tight_layout(w_pad=5, h_pad=2)

    plt.show()
    
def adjust_device_data(device_table, clamp_table):
    # device_table = pullup or pulldown table
    # clamp_table = power_clamp or gnd_clamp table
    array_size = np.shape(device_table[:,0])[0] # Get size of the table data
    table_adj = np.zeros([array_size, 4])  # Create an empty table with the same size as the device table
    table_adj[:,0] = device_table[:,0]; # populate the first column of the new adjusted table with the voltage in the device table 
    
    # Subtract the clamp data via interpolation for the typical(1), minimum(2) and maximum(3)
    # Adjusted_Array = Device_Table_Current - interpolation(x, fx, fy). 
    # The interpolation finds the y value for the function y = f(x), described by arrays fx and fy at the point x.
    table_adj[:,1] = device_table[:,1] - np.interp(table_adj[:,0], clamp_table[:,0], clamp_table[:,1])
    table_adj[:,2] = device_table[:,2] - np.interp(table_adj[:,0], clamp_table[:,0], clamp_table[:,2])
    table_adj[:,3] = device_table[:,3] - np.interp(table_adj[:,0], clamp_table[:,0], clamp_table[:,3])
    
    return table_adj



ibs=ecdtools.ibis.load_file(file_path, transform=True)
print(ibs.component_names)
print(ibs.model_names)
print(ibs.model_selector_names)

model=ibs.get_model_by_name(model_name)
component=ibs.get_component_by_name(component_name)

# Get the pacakge parasitics R_pkg, L_pkg, C_pkg
# The package parasitics are related to component. This model has two components
r_pkg = component.package.r_pkg
l_pkg = component.package.l_pkg
c_pkg = component.package.c_pkg

print(f'R_pkg = Typ: {r_pkg.typical}, Min: {r_pkg.minimum}, Max: {r_pkg.maximum}')
print(f'L_pkg = Typ: {l_pkg.typical}, Min: {l_pkg.minimum}, Max: {l_pkg.maximum}')
print(f'C_pkg = Typ: {c_pkg.typical}, Min: {c_pkg.minimum}, Max: {c_pkg.maximum}')

# Get the die capacitance of the output model
c_comp = model.c_comp
print(f'C_comp = Typ: {c_comp.typical}, Min: {c_comp.minimum}, Max: {c_comp.maximum}')

# Get the Voltage Range
voltage_range = model.voltage_range
print(f'Voltage Range = Typ: {voltage_range.typical}, Min: {voltage_range.minimum}, Max: {voltage_range.maximum}')

# Get the Pullup and Pulldown Data - These are list of tuples.
# Each list contains a tuple of 4 values: Voltage, I_typ, I_min, I_max
print(f'Pullup Table First Value: {model.pullup[0]}')
print(f'Pulldown Table First Value: {model.pulldown[0]}')
pullup_table = np.asarray(model.pullup, dtype='float64')
pulldown_table = np.asarray(model.pulldown, dtype='float64')

# Get the Transient Waveforms (Rising and Falling)
print(f'Number of Rising Waveforms = {len(model.rising_waveforms)}')
print(f'Number of Falling Waveforms = {len(model.falling_waveforms)}')

print()

rising_waveforms = []
# Rising Waveforms
for i, waveform in enumerate(model.rising_waveforms, start=0):
    v_fixture = waveform.v_fixture
    print(f'Rising Waveform {i}: R_fixture={waveform.r_fixture}, V_fixture = Typ:{v_fixture.typical} Min:{v_fixture.minimum} Max:{v_fixture.maximum}')
    rising_waveforms.append(np.asarray(model.rising_waveforms[i].table.samples, dtype='float64'))

falling_waveforms = []
# Falling Waveforms
for i, waveform in enumerate(model.falling_waveforms, start=0):
    v_fixture = waveform.v_fixture
    print(f'Falling Waveform {i}: R_fixture={waveform.r_fixture}, V_fixture = Typ:{v_fixture.typical} Min:{v_fixture.minimum} Max:{v_fixture.maximum}')
    falling_waveforms.append(np.asarray(model.falling_waveforms[i].table.samples, dtype='float64'))

# For this output pin model, there are no clamps so the following statements return None
model.gnd_clamp
model.power_clamp

# !!! workaround for HCT1G08 only
# Lets use the input clamps in place for the output clamps as an example
input_model = ibs.get_model_by_name('HCT1G08_IN_50')
gnd_clamp = np.asarray(input_model.gnd_clamp, dtype='float64')
pwr_clamp = np.asarray(input_model.power_clamp, dtype='float64')

# Adjusting pullup Data with the power clamp data 
pullup_table_adj = adjust_device_data(pullup_table, pwr_clamp)

# Adjusting pulldown data with the ground clamp data 
pulldown_table_adj = adjust_device_data(pulldown_table, gnd_clamp)

#Rising Waveforms
waveform = model.rising_waveforms
plot(rising_waveforms[0], rising_waveforms[1], xlabel='Time(s)', ylabel='Voltage(V)', 
     title1=f'Rising Waveform\n R_fixture={waveform[0].r_fixture}\n V_fixture typ={waveform[0].v_fixture.typical}\n V_fixture min={waveform[0].v_fixture.minimum}\n V_fixture max={waveform[0].v_fixture.maximum}', 
     title2=f'Rising Waveform\n R_fixture={waveform[0].r_fixture}\n V_fixture typ={waveform[1].v_fixture.typical}\n V_fixture min={waveform[1].v_fixture.minimum}\nV_fixture max={waveform[1].v_fixture.maximum}')



#Function to solve the K-parameters
def solve_k_params(w1, w1_vfix, w1_rfix, w2, w2_vfix, w2_rfix, corner='Typical'):
    
    # w1 is the numpy array of the rising/falling waveform with corresponding v_fixture (w1_vfix) and r_fixutre (w1_rfix)
    # w2 is the numpy array of the second rising/falling waveform with its corresponding v_fixture (w1_vfix) and r_fixutre (w1_rfix)
    # the corner is a string value of either 'Typical', 'Minimum' or 'Maximum'. This defines, which corner to use for the given w1 and w2 data
    
    # Define some constants to help with readability
    TIME = 0
    VOLTAGE = 0
    
    if corner == 'Minimum':
        CORNER_INDEX = 2
        vcc = float(voltage_range.minimum)
        c_comp_tmp = float(c_comp.minimum)
    
    elif corner == 'Maximum':
        CORNER_INDEX = 3
        vcc = float(voltage_range.maximum)
        c_comp_tmp = float(c_comp.maximum)
    
    else: # Default case is the Typical Corner
        CORNER_INDEX = 1
        vcc = float(voltage_range.typical)
        c_comp_tmp = float(c_comp.typical)
    
    
    # Resample and combine the time waveforms
    time = np.concatenate((w1[:,TIME], w2[:,TIME]))
    time = np.sort(time)
    time = np.unique(time)
    array_size = np.shape(time)[0]
    
    # Resampling the pullup, pulldown, power and ground clamp waveforms to the new time series 
    # Waveform 1
    vt1 = np.interp(time, w1[:,TIME], w1[:,CORNER_INDEX])
    i_pu1 = np.interp(vt1, np.flip(vcc - pullup_table[:,VOLTAGE]), np.flip(pullup_table[:,CORNER_INDEX]))
    i_pd1 = np.interp(vt1, pulldown_table[:,VOLTAGE], pulldown_table[:,CORNER_INDEX])
    i_pc1 = np.interp(vt1, np.flip(vcc - pwr_clamp[:,VOLTAGE]),  np.flip(pwr_clamp[:,CORNER_INDEX]))
    i_gc1 = np.interp(vt1, gnd_clamp[:,VOLTAGE], gnd_clamp[:,CORNER_INDEX])    
    i_out1 = (w1_vfix - vt1)/w1_rfix

    # Waveform 2
    vt2 = np.interp(time, w2[:,TIME], w2[:,CORNER_INDEX])
    i_pu2 = np.interp(vt2, np.flip(vcc - pullup_table[:,VOLTAGE]), np.flip(pullup_table[:,CORNER_INDEX]))
    i_pd2 = np.interp(vt2, pulldown_table[:,VOLTAGE], pulldown_table[:,CORNER_INDEX])
    i_pc2 = np.interp(vt2, np.flip(vcc - pwr_clamp[:,VOLTAGE]),  np.flip(pwr_clamp[:,CORNER_INDEX]))
    i_gc2 = np.interp(vt2, gnd_clamp[:,VOLTAGE], gnd_clamp[:,CORNER_INDEX])
    i_out2 = (w2_vfix - vt2)/w2_rfix    

    # Compensating for the current through the die capacitance (c_comp)
    dv1 = np.diff(vt1)
    dv2 = np.diff(vt2)
    dt = np.diff(time)
    i_c_comp1 = c_comp_tmp * np.divide(dv1, dt)
    i_c_comp2 = c_comp_tmp * np.divide(dv2, dt)
    i_c_comp1 = np.append(i_c_comp1, i_c_comp1[-1])
    i_c_comp2 = np.append(i_c_comp2, i_c_comp2[-1])

    # Solve for k_u and kd parameters
    i1 = i_gc1 + i_pc1 + i_out1 - i_c_comp1
    i2 = i_gc2 + i_pc2 + i_out2 - i_c_comp2

    k_u = np.zeros([array_size, 1])
    k_d = np.zeros([array_size, 1])

    for n in range(0, array_size):
        A = np.array([[i_pu1[n], i_pd1[n]],[i_pu2[n], i_pd2[n]]])    
        B = np.array([i1[n], i2[n]])
        X = np.linalg.solve(A, B)
        k_u[n] = X[0]
        k_d[n] = X[1]
    
    # Limit the values of K_paramters to between 0 and 1
    k_u = np.clip(k_u, 0, 1)
    k_d = np.clip(k_d, 0, 1)
    
    k = np.column_stack((time, k_u))
    k = np.column_stack((k, k_d))
    return k

# Derivative function
def differentiate(y, x):
    # piecewise derivative of y with respect to x
    # y and x are both numpy arrays
    # returned array is made to equal the same length as original x and y arrays
    dy = np.diff(y)
    dx = np.diff(x)    
    dy_dx = np.divide(dy, dx)
    
    return np.append(dy_dx, dy_dx[-1])

# Compress k_param function
def compress_k_param(k_param):
    # compresses the k_parameter waveform i.e. remove any samples that do not change in value
    # this allows the waveform to be input into the spice subcircuit to allow the stimulus with a high frequency setting
    # k_param is the numpy array from the solve_k_params
    
    # Differentiate the ku and kd waveforms with respect to time
    d_k = np.zeros([np.shape(k_param)[0], 3])
    d_k[:,0] = k_param[:,0] # column 0 is the time
    d_k[:,1] = differentiate(k_param[:,1], k_param[:,0]) # column 1 is the Ku paramter
    d_k[:,2] = differentiate(k_param[:,2], k_param[:,0]) # column 2 is the Kd paramter
    
    # Extract samples that have a non-zero derivative for the Ku and Kd parameters
    c1 = (d_k[:,1] == 0)
    c2 = (d_k[:,2] == 0)
    zero_condition = np.logical_and(c1, c2)
    nonzero_condition = np.logical_not(zero_condition)
    print(len(zero_condition))

    k_cmp = np.extract(nonzero_condition, k_param[:,0])
    print(len(k_cmp))
    k_cmp = np.column_stack((k_cmp, np.extract(nonzero_condition, k_param[:,1])))
    k_cmp = np.column_stack((k_cmp, np.extract(nonzero_condition, k_param[:,2])))
    
    return k_cmp

v_fix1 = float(model.rising_waveforms[0].v_fixture.typical)
v_fix2 = float(model.rising_waveforms[1].v_fixture.typical)
r_fix1 = float(model.rising_waveforms[0].r_fixture)
r_fix2 = float(model.rising_waveforms[1].r_fixture)
kr = solve_k_params(rising_waveforms[0], v_fix1, r_fix1, rising_waveforms[1], v_fix2, r_fix2, corner='Typical')

v_fix1 = float(model.falling_waveforms[0].v_fixture.typical)
v_fix2 = float(model.falling_waveforms[1].v_fixture.typical)
r_fix1 = float(model.falling_waveforms[0].r_fixture)
r_fix2 = float(model.falling_waveforms[1].r_fixture)
kf = solve_k_params(falling_waveforms[0], v_fix1, r_fix1, falling_waveforms[1], v_fix2, r_fix2, corner='Typical')

# Compressing the waveforms
kr_compressed = compress_k_param(kr)
kf_compressed = compress_k_param(kf)

plot_k_params(kr, kf, 'time(s)', 'K-Param', 'Rising Edge', 'Falling Edge')
plot_k_params(kr_compressed, kf_compressed, 'time(s)', 'K-Param', 'Rising Edge Compressed', 'Falling Edge Compressed')

print(kr_compressed[0:3])
print(kr_compressed[50:])
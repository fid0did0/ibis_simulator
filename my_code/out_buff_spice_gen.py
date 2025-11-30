import ecdtools
import numpy as np
import sys
import matplotlib.pyplot as plt

file_path = 'test/ibis/hct1g08.ibs'
model_name = 'HCT1G08_OUTN_50'
component_name = '74HCT1G08_GW'
osc_freq=200 #Mhz
osc_duty=0.5

ibs=ecdtools.ibis.load_file(file_path, transform=True)
print(ibs.component_names)
print(ibs.model_selector_names)
print(ibs.model_names)

model=ibs.get_model_by_name(model_name)
component=ibs.get_component_by_name(component_name)


# Utils function

def convert_iv_table_to_str(voltage, current): 
    str = f' {voltage[0]},{current[0]},'
    for i in range(1, len(voltage)-1): 
        str = str + f' {voltage[i]},{current[i]},'
    str = str + f' {voltage[-1]},{current[-1]}'
    return str

def create_edge_waveform_pwl(time, k_param):
    str = f'0, {k_param[0]}'
    for i in range(1, len(time)): 
        str = str + f', {time[i]}, {k_param[i]}'
    return str

def create_balanced_osc_waveform_pwl(t_r, k_r, t_f, k_f, xr, xf, pull_up=1, osc_freq=100, duty=0.5):
    start_r_time=xr-duty/osc_freq/2000000
    end_r_time=0
    end_r_idx=0
    end_r_val=0
    start_f_time=0
    start_f_idx=0
    start_f_val=0
    end_f_time=0
    adjust_start_r_time=0
    for i in range(0, 15): 
        start_r_time=start_r_time+adjust_start_r_time
        if (start_r_time<=0):
            start_r_time=0
            start_r_idx=0
            start_r_val=k_r[0]
        else:
            start_r_idx=np.where(t_r>start_r_time)
            start_r_idx=start_r_idx[0][0]
            dx=t_r[start_r_idx]-t_r[start_r_idx-1]
            dy=k_r[start_r_idx]-k_r[start_r_idx-1]
            dy_dx=dy/dx
            dx=start_r_time-t_r[start_r_idx-1]
            dy=dx*dy_dx
            start_r_val=k_r[start_r_idx-1]+dy

        end_r_time=start_r_time+duty/osc_freq/1000000
        end_r_idx=np.where(t_r<end_r_time)
        end_r_idx=end_r_idx[0][-1]
        dx=end_r_time-t_r[end_r_idx]
        dy=dx*(k_r[end_r_idx+1]-k_r[end_r_idx])/(t_r[end_r_idx+1]-t_r[end_r_idx])
        end_r_val=k_r[end_r_idx]+dy

        if (start_r_time==t_r[start_r_idx]):
            bwfrm_t = np.concatenate((t_r[start_r_idx:end_r_idx], [end_r_time]))
            bwfrm_val = np.concatenate((k_r[start_r_idx:end_r_idx], [end_r_val]))
        else:
            bwfrm_t = np.array([start_r_time])
            bwfrm_val = np.array([start_r_val])
            bwfrm_t = np.concatenate((bwfrm_t, t_r[start_r_idx:end_r_idx]))
            bwfrm_val = np.concatenate((bwfrm_val, k_r[start_r_idx:end_r_idx]))
            bwfrm_t = np.concatenate((bwfrm_t, [end_r_time]))
            bwfrm_val = np.concatenate((bwfrm_val, [end_r_val]))

        start_f_val=end_r_val
        if pull_up:
            start_f_idx=np.where(k_f>start_f_val)
        else:
            start_f_idx=np.where(k_f<start_f_val)
        start_f_idx=start_f_idx[0][-1]+1
        dx=t_f[start_f_idx]-t_f[start_f_idx-1]
        dy=k_f[start_f_idx]-k_f[start_f_idx-1]
        dy_dx=dy/dx
        dy=start_f_val-k_f[start_f_idx-1]
        dx=dy/dy_dx
        start_f_time=t_f[start_f_idx-1]+dx
        end_f_time=start_f_time+(1-duty)/osc_freq/1000000
        end_f_idx=np.where(t_f<end_f_time)
        end_f_idx=end_f_idx[0][-1]
        dx=t_f[end_f_idx+1]-t_f[end_f_idx]
        dy=k_f[end_f_idx+1]-k_f[end_f_idx]
        dx=dy/dy_dx
        dx=end_f_time-t_f[end_f_idx]
        dy=dx*dy_dx
        end_f_val=k_f[end_f_idx]+dy
        bwfrm_t = np.concatenate((bwfrm_t, end_r_time+t_f[start_f_idx:end_f_idx]-start_f_time))
        bwfrm_val = np.concatenate((bwfrm_val, k_f[start_f_idx:end_f_idx]))
        bwfrm_t = np.concatenate((bwfrm_t, [end_r_time+end_f_time-start_f_time]))
        bwfrm_val = np.concatenate((bwfrm_val, [end_f_val]))

        adjust_start_r_time=2/osc_freq/10000000/(2**i)
        if pull_up:
            if(start_r_val>end_f_val):
                adjust_start_r_time*=-1
        else:
            if(start_r_val<end_f_val):
                adjust_start_r_time*=-1

    #fig, ax = plt.subplots()
    #ax.plot(bwfrm_t, bwfrm_val, 'x-')
    #plt.show()

    #print(f'start_r_time : {start_r_time}')
    #print(f'start_r_val :  {start_r_val}')
    #print(f'start_r_idx :  {start_r_idx}')
    #print(f'end_r_time :   {end_r_time}')
    #print(f'end_r_val :    {end_r_val}')
    #print(f'end_r_idx :    {end_r_idx}')
    #print(f'start_f_time : {start_f_time}')
    #print(f'start_f_val :  {start_f_val}')
    #print(f'start_f_idx :  {start_f_idx}')
    #print(f'end_f_time :   {end_r_time+end_f_time-start_f_time}')
    #print(f'end_f_val :     {end_f_val}')

    return (bwfrm_t-start_r_time, bwfrm_val)

def create_osc_waveform_pwl(tw, kw):
    str = ''
    for i in range(0, len(tw)): 
        str = str + f' {tw[i]} {kw[i]}'
    return str

def create_edge_waveform_vec(wfm):
    str = ''
    for i in range(0, len(wfm)): 
        str = str + f'{wfm[i]} '

    return str

# Pullup and Pulldown data may need to adjusted by subtracting the clamp data if the output has clamps. 
# This is because the clamp data is gathered when the output is at high impedance. However, the pullup and pulldown data is gathered with the clamps still there.
# Therefore, the equations should not take this into account twice. This function performs the adjustment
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

#Function to solve the K-parameters
def solve_k_params(w1, w1_vfix, w1_rfix, w2, w2_vfix, w2_rfix):
    
    # w1 is the numpy array of the rising/falling waveform with corresponding v_fixture (w1_vfix) and r_fixutre (w1_rfix)
    # w2 is the numpy array of the second rising/falling waveform with its corresponding v_fixture (w1_vfix) and r_fixutre (w1_rfix)
    # the corner is a string value of either 'Typical', 'Minimum' or 'Maximum'. This defines, which corner to use for the given w1 and w2 data
    
    # Define some constants to help with readability
    TIME = 0
    VOLTAGE = 0
    V_TYP = 1
    c_comp_tmp = c_comp
    
    # Resample and combine the time waveforms
    time = np.concatenate((w1[:,TIME], w2[:,TIME]))
    time = np.sort(time)
    time = np.unique(time)
    array_size = np.shape(time)[0]
    
    # Resampling the pullup, pulldown, power and ground clamp waveforms to the new time series 
    # Waveform 1
    vt1 = np.interp(time, w1[:,TIME], w1[:,V_TYP])
    i_pu1 = np.interp(vt1, np.flip(vcc - pullup_table[:,VOLTAGE]), np.flip(pullup_table[:,V_TYP]))
    i_pd1 = np.interp(vt1, pulldown_table[:,VOLTAGE], pulldown_table[:,V_TYP])
    i_pc1 = np.interp(vt1, np.flip(vcc - pwr_clamp[:,VOLTAGE]),  np.flip(pwr_clamp[:,V_TYP]))
    i_gc1 = np.interp(vt1, gnd_clamp[:,VOLTAGE], gnd_clamp[:,V_TYP])    
    i_out1 = (w1_vfix - vt1)/w1_rfix

    # Waveform 2
    vt2 = np.interp(time, w2[:,TIME], w2[:,V_TYP])
    i_pu2 = np.interp(vt2, np.flip(vcc - pullup_table[:,VOLTAGE]), np.flip(pullup_table[:,V_TYP]))
    i_pd2 = np.interp(vt2, pulldown_table[:,VOLTAGE], pulldown_table[:,V_TYP])
    i_pc2 = np.interp(vt2, np.flip(vcc - pwr_clamp[:,VOLTAGE]),  np.flip(pwr_clamp[:,V_TYP]))
    i_gc2 = np.interp(vt2, gnd_clamp[:,VOLTAGE], gnd_clamp[:,V_TYP])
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

    k_cmp = np.extract(nonzero_condition, k_param[:,0])
    k_cmp = np.column_stack((k_cmp, np.extract(nonzero_condition, k_param[:,1])))
    k_cmp = np.column_stack((k_cmp, np.extract(nonzero_condition, k_param[:,2])))
    
    return k_cmp




# Extract model params

TYP_INDEX=1

# Get the pacakge parasitics R_pkg, L_pkg, C_pkg
# The package parasitics are related to component. This model has two components
r_pkg = float(component.package.r_pkg.typical)
l_pkg = float(component.package.l_pkg.typical)
c_pkg = float(component.package.c_pkg.typical)

# Get the die capacitance of the output model
c_comp = float(model.c_comp.typical)
vcc = float(model.voltage_range.typical)

# !!!! WARNING !!!!
# Lets use the input clamps in place for the output clamps as an example
input_model = ibs.get_model_by_name('HCT1G08_IN_50')
gnd_clamp = np.asarray(input_model.gnd_clamp, dtype='float64')
pwr_clamp = np.asarray(input_model.power_clamp, dtype='float64')

pwr_clamp_table_str = convert_iv_table_to_str(np.flip(vcc - pwr_clamp[:,0]), np.flip(pwr_clamp[:,TYP_INDEX]))
gnd_clamp_table_str = convert_iv_table_to_str(gnd_clamp[:,0], gnd_clamp[:,TYP_INDEX])

pullup_table = np.asarray(model.pullup, dtype='float64')
pulldown_table = np.asarray(model.pulldown, dtype='float64')
# Adjusting pullup/dwn Data with the power clamp data 
pullup_table_adj = adjust_device_data(pullup_table, pwr_clamp)
pulldown_table_adj = adjust_device_data(pulldown_table, gnd_clamp)

pullup_table_str    = convert_iv_table_to_str(np.flip(vcc - pullup_table_adj[:,0]), np.flip(pullup_table_adj[:,TYP_INDEX]))
pulldown_table_str  = convert_iv_table_to_str(pulldown_table_adj[:,0], pulldown_table_adj[:,TYP_INDEX])

rising_waveforms = []
# Rising Waveforms
for i, waveform in enumerate(model.rising_waveforms, start=0):
    rising_typ_waveforms = [t[:2] for t in model.rising_waveforms[i].table.samples]
    rising_waveforms.append(np.asarray(rising_typ_waveforms, dtype='float64'))

falling_waveforms = []
# Falling Waveforms
for i, waveform in enumerate(model.falling_waveforms, start=0):
    falling_typ_waveforms = [t[:2] for t in model.falling_waveforms[i].table.samples]
    falling_waveforms.append(np.asarray(falling_typ_waveforms, dtype='float64'))

# K param
v_fix1 = float(model.rising_waveforms[0].v_fixture.typical)
v_fix2 = float(model.rising_waveforms[1].v_fixture.typical)
r_fix1 = float(model.rising_waveforms[0].r_fixture)
r_fix2 = float(model.rising_waveforms[1].r_fixture)
kr = solve_k_params(rising_waveforms[0], v_fix1, r_fix1, rising_waveforms[1], v_fix2, r_fix2)

v_fix1 = float(model.falling_waveforms[0].v_fixture.typical)
v_fix2 = float(model.falling_waveforms[1].v_fixture.typical)
r_fix1 = float(model.falling_waveforms[0].r_fixture)
r_fix2 = float(model.falling_waveforms[1].r_fixture)
kf = solve_k_params(falling_waveforms[0], v_fix1, r_fix1, falling_waveforms[1], v_fix2, r_fix2)

# Compressing the waveforms
kr_compressed = compress_k_param(kr)
kf_compressed = compress_k_param(kf)

# Rising Edge approx. crossover time point (x_r)
index = np.argmin(np.absolute(kr_compressed[:,1] - kr_compressed[:,2]))
x_r = kr_compressed[index, 0]

# Falling Edge approx. crossover time point (x_f)
index = np.argmin(np.absolute(kf_compressed[:,1] - kf_compressed[:,2]))
x_f = kf_compressed[index, 0]

k_ur_str    = create_edge_waveform_pwl(kr_compressed[:,0], kr_compressed[:,1])
k_uf_str    = create_edge_waveform_pwl(kf_compressed[:,0], kf_compressed[:,1])
#k_ur_osc_time_str = create_edge_waveform_vec(kr_compressed[:,0])
#k_ur_osc_vltg_str = create_edge_waveform_vec(kr_compressed[:,1])
#k_uf_osc_time_str = create_edge_waveform_vec(kf_compressed[:,0])
#k_uf_osc_vltg_str = create_edge_waveform_vec(kf_compressed[:,1])
bwfrm_t, bwfrm_val = create_balanced_osc_waveform_pwl(kr_compressed[:,0], kr_compressed[:,1], kf_compressed[:,0], kf_compressed[:,1], x_r, x_f, 1, osc_freq, osc_duty)
k_u_osc_str = create_osc_waveform_pwl(bwfrm_t, bwfrm_val) 

k_dr_str    = create_edge_waveform_pwl(kr_compressed[:,0], kr_compressed[:,2])
k_df_str    = create_edge_waveform_pwl(kf_compressed[:,0], kf_compressed[:,2])
#k_dr_osc_time_str = create_edge_waveform_vec(kr_compressed[:,0])
#k_dr_osc_vltg_str = create_edge_waveform_vec(kr_compressed[:,2])
#k_df_osc_time_str = create_edge_waveform_vec(kf_compressed[:,0])
#k_df_osc_vltg_str = create_edge_waveform_vec(kf_compressed[:,2])
bwfrm_t, bwfrm_val = create_balanced_osc_waveform_pwl(kr_compressed[:,0], kr_compressed[:,2], kf_compressed[:,0], kf_compressed[:,2], x_r, x_f, 0, osc_freq, osc_duty)
k_d_osc_str = create_osc_waveform_pwl(bwfrm_t, bwfrm_val) 

# Write the File

subcircuit_model_file_name = f'spice_models/{model_name}_{component_name}.sub'

with open(subcircuit_model_file_name, 'w') as file:
    file.write(f'.SUBCKT {model_name} OUT stimulus=1 edge=0\n\n')
    
    file.write(f'.csparam freq = {osc_freq}\n')
    file.write(f'.csparam duty = {osc_duty}\n')
    
    file.write(f'.param C_pkg = {c_pkg}\n')
    file.write(f'.param L_pkg = {l_pkg}\n')
    file.write(f'.param R_pkg = {r_pkg}\n')
    file.write(f'.param C_comp = {c_comp}\n')
    file.write(f'.param V_supply = {vcc}\n\n')

    file.write(f'.param r_gap = .1p\n')
    file.write(f'.param f_gap = .1p\n\n')

    file.write(f'R3 OUT N001 {{R_pkg}}\n')
    file.write(f'L1 Vdie N001 {{L_pkg}}\n')
    file.write(f'C1 OUT 0 {{C_pkg}}\n')
    file.write(f'C2 Vdie 0 {{C_comp}}\n')
    file.write(f'V13 VCC 0 {{V_supply}}\n\n')

    # Arbitrary Source definition for power and ground clamp
    file.write(f'B4 Vdie VCC I = pwl(v(Vdie), {pwr_clamp_table_str})\n')
    file.write(f'B3 Vdie 0 I = pwl(v(Vdie), {gnd_clamp_table_str})\n')

    # Arbitrary Source definition for pullup and pulldown devices
    file.write(f'B1 Vdie VCC I = v(Ku)*pwl(v(Vdie), {pullup_table_str})\n')
    file.write(f'B5 Vdie VCC I = v(Kd)*pwl(v(Vdie), {pulldown_table_str})\n\n')

    file.write(f'.model SW SW(Ron=1n Roff=1G Vt=0.5)\n\n')

    ## Pullup Device K-parameter Definition
    file.write(f'* Pullup Device\n')
    file.write(f'.if(stimulus==1)\n')
    file.write(f'\t.if(edge==0)\n')
    file.write(f'\t\tV3 Au 0 1\n')
    file.write(f'\t\tV8 Bu 0 0\n')
    file.write(f'\t.else\n')
    file.write(f'\t\tV3 Au 0 0\n')
    file.write(f'\t\tV8 Bu 0 1\n')
    file.write(f'\t.endif\n')
    file.write(f'\tV7 Cu 0 0\n')
    file.write(f'.else\n')
    file.write(f'\tV3 Au 0 0\n')
    file.write(f'\tV7 Cu 0 1\n')
    file.write(f'\tV8 Bu 0 0\n')
    file.write(f'.endif\n\n')

    file.write(f'S1 Ku rising_pu Au 0 SW\n')
    file.write(f'S2 Ku falling_pu Bu 0 SW\n')
    file.write(f'S3 Ku oscillation_pu Cu 0 SW\n\n')

    # Insert Pullup transistor PWL Sources here
    file.write(f'V4 rising_pu 0 PWL({k_ur_str})\n') 
    file.write(f'V5 falling_pu 0 PWL({k_uf_str})\n') 
    file.write(f'V6 oscillation_pu 0 PWL ({k_u_osc_str}) r=0\n\n')

    ## Pulldown Device K-parameter Definition
    file.write(f'* Pulldown Device\n')
    file.write(f'.if(stimulus==1)\n')
    file.write(f'\t.if(edge==0)\n')
    file.write(f'\t\tV1  Ad 0 1\n')
    file.write(f'\t\tV12 Bd 0 0\n')
    file.write(f'\t.else\n')
    file.write(f'\t\tV1  Ad 0 0\n')
    file.write(f'\t\tV12 Bd 0 1\n')
    file.write(f'\t.endif\n')
    file.write(f'\tV11 Cd 0 0\n')
    file.write(f'.else\n')
    file.write(f'\tV1  Ad 0 0\n')
    file.write(f'\tV11 Cd 0 1\n')
    file.write(f'\tV12 Bd 0 0\n')
    file.write(f'.endif\n\n')
    
    file.write(f'S4 Kd rising_pd Ad 0 SW\n')
    file.write(f'S5 Kd falling_pd Bd 0 SW\n')
    file.write(f'S6 Kd oscillation_pd Cd 0 SW\n\n')

    file.write(f'V2 rising_pd 0 PWL({k_dr_str})\n') 
    file.write(f'V9 falling_pd 0 PWL({k_df_str})\n')
    file.write(f'V10 oscillation_pd 0 PWL ({k_d_osc_str}) r=0\n\n')

    file.write(f'\n.ends\n')
    

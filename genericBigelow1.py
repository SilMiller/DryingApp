import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import integrate
import re


# Default global values
T_ref = 70  
RH_ref = 0.8  
z_T = 12.62   
z_RH = 0.226
D_ref = 0.6




def getTimestamps(COMSOLfilePath):
    df1 = pd.read_csv(COMSOLfilePath, skiprows=8)
    
     # Get column names that contain numeric data (timestamps)
    data_columns = []
    cols= df1.columns.tolist()
    colDF = pd.DataFrame({'timestamps': cols[2:]})
    # x_vals = colDF
    def toNum(string):
        insts = string.split('=')
        return float(insts[-1])

    x_vals=colDF['timestamps'].apply(toNum)    
    return x_vals
    

def water_activity():
    awdat_repack=1-np.exp(-3e-5*(Tdat_repack-228.75)*(cldat_repack*0.018/(0.12*1596)*100)**1.24)

    Tref,Zref,Dref=70,80,0.6*60
    Z_T,Z_RH=12.62,22.6

    case=1
    y_deactivation=10**((Tdat_repack[case]-Tref-273.15)/Z_T*(awdat_repack[case]*100-Zref)/Z_RH)
    log_red_0=scp.integrate.cumulative_trapezoid(y_deactivation,inputtime[:,0],axis=0,initial=0)/Dref
    
    
    case=1
    y_deactivation=10**((Tdat_repack[case]-Tref-273.15)/Z_T*(awdat_repack[case]*100-Zref)/Z_RH)
    log_red_0=scp.integrate.cumulative_trapezoid(y_deactivation,inputtime[:,0],axis=0,initial=0)/Dref
    
    k_0=3.31e48/60
    Ea=311.9e3
    beta=7.3
    awref=0.8
    k_arr=k_0*np.exp(Ea/8.314/Tdat_repack[case])*beta(awdat_repack[case]-awref)
    log_red_arr=1/np.log(10)*scp.integrate.cumulative_trapezoid(k_arr,inputtime[:,0],axis=0,initial=0) # to be plotted the same way as mdpt temp






def singlePtData(tempPath, cIPath, rowNum, output_csv=None):

    # Read both CSV files
    temp = pd.read_csv(tempPath, skiprows=8)
    cl = pd.read_csv(cIPath, skiprows=8)
    
    # Convert row_number from 1-indexed to 0-indexed for pandas
    row_idx = rowNum - 1
    
    # Validate row number exists in both files
    if row_idx >= len(temp) or row_idx >= len(cl):
        raise ValueError(f"Row {row_number} does not exist in one or both files")
    
        # Extract the x-axis values (assuming they're the same in both files)
    # From your screenshot, it looks like columns starting from C contain the data
    # Adjust column indexing based on your actual file structure
    
    x_values = getTimestamps(tempPath)
    # print(x_values)
   
    
    # Extract the specified row from both files
    row1_data = temp.iloc[row_idx].astype(float)
    # print(row1_data)
    row2_data = cl.iloc[row_idx].astype(float)
    # print(row1_data)
    # row2_data = cI.iloc[row_idx][data_columns].values.astype(float)
    
    #tempVals = row1_data[2:].values
    
    # Create the combined dataframe
    result_df = pd.DataFrame({
        'timestamp': x_values,
        'temperature': row1_data[2:].values,
        'cl': row2_data[2:].values
    })
    
    # Add metadata about the extracted row
#     result_df.attrs['row_number'] = row_number
#     result_df.attrs['file1'] = file1_path
#     result_df.attrs['file2'] = file2_path
    
    # Save to CSV if output path is provided
    if output_csv:
        result_df.to_csv(output_csv, index=False)
        print(f"Results saved to {output_csv}")
    
    return result_df
    # return(row1_data)   

def getD(T, cI, T_ref_val=None, RH_ref_val=None, z_T_val=None, z_RH_val=None, D_ref_val=None):
    # Use provided values or fall back to global defaults
    T_ref_use = T_ref_val if T_ref_val is not None else T_ref
    RH_ref_use = RH_ref_val if RH_ref_val is not None else RH_ref
    z_T_use = z_T_val if z_T_val is not None else z_T
    z_RH_use = z_RH_val if z_RH_val is not None else z_RH
    D_ref_use = D_ref_val if D_ref_val is not None else D_ref
    
    RH = getRHfromCi(cI, T)
    
    T_cels = T-273.15
    
    D = D_ref_use/(10**(((T_ref_use - T_cels) / z_T_use) * ((RH_ref_use - RH) / z_RH_use)))
    
    return D

def yangIntegrand(T, cI, T_ref_val=None, RH_ref_val=None, z_T_val=None, z_RH_val=None):
    # Use provided values or fall back to global defaults
    T_ref_use = T_ref_val if T_ref_val is not None else T_ref
    RH_ref_use = RH_ref_val if RH_ref_val is not None else RH_ref
    z_T_use = z_T_val if z_T_val is not None else z_T
    z_RH_use = z_RH_val if z_RH_val is not None else z_RH
    
    RH = getRHfromCi(cI, T)
    
    T_cels = T-273.15
     
    return 10**(((T_ref_use - T_cels) / z_T_use) * ((RH_ref_use - RH) / z_RH_use))

def getRHfromCi(cI, T):
    X_m = cI*0.018/(1-0.88)/1580
    return np.exp(-47/(T-275)*np.exp(-0.07*X_m*100))

def getS(t, D):
    log_S_t = -(t / D)
    S_t = 10 ** log_S_t
    return S_t

def SbyRow(row):
    step = 1
    D_row = getD(row['temperature'], row['cl'])
    S_row = getS(1, D_row)
    return S_row

def logSbyRow(row):
    # return -row['timestamp']/(getD(row['temperature'], row['water_activity']))
    return -1/(getD(row['temperature'], row['cl']))
    # return (getD(row['temperature'], row['water_activity']))
    
def RHbyRow(row):
    return getRHfromCi(row['cl'], row['temperature'])

def DbyRow(row, params=None):
    if params is None:
        return getD(row['temperature'], row['cl'])
    else:
        return getD(row['temperature'], row['cl'], 
                   params['T_ref'], params['RH_ref'], params['z_T'], params['z_RH'], params['D_ref'])

def mattickB(T):
    T=T-273.15
    return (9.485/(1+np.exp((64.156-T)/1.4415)))

def mattickN(T):
    T=T-273.15
    return (0.25+(7.5*(10**-9)*((T-10)**4.99)))/(1+np.exp((T-59.7)/2.8))
    
    
def mattickIntegrand(T, t):
    return mattickB(T)*mattickN(T)*t**(mattickN(T)-1)
    # return -1*mattickB(row['temperature'])*mattickN(row['temperature'])*(row['timestamp']**(mattickN(row['temperature'])-1))
    
    
def integrand(row, params=None):
    # D values
    # return (getD(row['temperature'], row['water_activity']))
    
    if params is None:
        return (yangIntegrand(row['temperature'], row['cl']))
    else:
        return (yangIntegrand(row['temperature'], row['cl'], 
                             params['T_ref'], params['RH_ref'], params['z_T'], params['z_RH']))
    # return (mattickIntegrand(row['temperature'], row['timestamp']))


    

def simpsRow(df, D_ref_val):
    """
    Most efficient method using optimized loop with pre-allocated arrays.
    
    Time complexity: O(n²) - unavoidable due to cumulative nature
    Space complexity: O(n) - minimal memory usage
    """
    n = len(df)
    result = np.zeros(n, dtype=np.float64)
    
    # Pre-extract arrays to avoid DataFrame indexing overhead
    y_values = df['integrand'].values
    x_values = df['timestamp'].values
    
    # Pre-calculate constant
    neg_inv_dref = -1.0 / D_ref_val
    
    # Skip first two rows (Simpson needs at least 3 points)
    for i in range(2, n):
        # Use array slicing (faster than iloc)
        integral = integrate.simpson(y_values[:i+1], x=x_values[:i+1])
        result[i] = neg_inv_dref * integral
    
    return result
    
  
    
      
    # print("Log reduction at 25 minutes:\n", df['rowFunction'].head(100), "Total:\n", df['rowFunction'].head(100).sum())
def bactComputation(T_ref_val=None, RH_ref_val=None, z_T_val=None, z_RH_val=None, D_ref_val=None):
    """
    Run computation with custom parameter values.
    
    Parameters:
    -----------
    T_ref_val : float, optional
        Reference temperature (default: 70)
    RH_ref_val : float, optional
        Reference relative humidity (default: 0.8)
    z_T_val : float, optional
        Temperature z-value (default: 12.62)
    z_RH_val : float, optional
        RH z-value (default: 0.226)
    D_ref_val : float, optional
        Reference D-value (default: 0.6)
    """
    # Use provided values or fall back to global defaults
    T_ref_use = T_ref_val if T_ref_val is not None else T_ref
    RH_ref_use = RH_ref_val if RH_ref_val is not None else RH_ref
    z_T_use = z_T_val if z_T_val is not None else z_T
    z_RH_use = z_RH_val if z_RH_val is not None else z_RH
    D_ref_use = D_ref_val if D_ref_val is not None else D_ref
    
    # Create params dictionary to pass to functions
    params = {
        'T_ref': T_ref_use,
        'RH_ref': RH_ref_use,
        'z_T': z_T_use,
        'z_RH': z_RH_use,
        'D_ref': D_ref_use
    }
       
    df=singlePtData('SampleData/T-Mangonm_n_400.csv', 'SampleData/cl-Mangonm_n_400.csv', 1776)

    # df['S_t']=df.apply(logSbyRow, axis = 1)
    
    df['integrand']=df.apply(lambda row: integrand(row, params), axis=1)

    D_ref_seconds = D_ref_use * 60 # D_ref is originally in minutes; the times are in seconds
    row = 250
    # print(-(1/D_ref)*integrate.simpson(df['rowFunction'].head(row), x=df['timestamp'].head(row)))
    df['logSreduction']=simpsRow(df, D_ref_seconds)
    df['D']=df.apply(lambda row: DbyRow(row, params), axis=1)
    df['RH']=df.apply(RHbyRow, axis=1)
    # print(simpsRow(df, D_ref))
    print(df)
    
    
   
    result_df = df
    output_file = 'output_sanityCheck.csv'
    result_df.to_csv(output_file, index=False)
    
    
    withaw = df
    
    return df

 
       
def main():
 
    df = bactComputation()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # row 821: 7200s (2hrs)
    # row 641: 3600 (1hr)
    # 521: 1800s (30min)

    ax1.plot(df['timestamp'].head(521), df['logSreduction'].head(521), 'ro-', 
    linewidth=2, markersize=4, markerfacecolor='red', markeredgecolor='darkred')

    ax2.plot(df['timestamp'], df['logSreduction'], 'bo-', 
    linewidth=2, markersize=4, markerfacecolor='blue', markeredgecolor='darkblue') 
   
    ax1.set_ylabel('Simpson Integration Result', fontsize=12)
    # ax1.set_title('Cumulative Simpson Integration: $-\\frac{1}{D_{ref}} \\int f(t) dt$', fontsize=14)
    plt.title('Cumulative Simpson Integration: $-\\frac{1}{D_{ref}} \\int f(t) dt$', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
#     
#     plt.figure(figsize=(12, 8))
#     plt.plot(df['timestamp'], df['logSreduction'], 'r-', linewidth=2)
#     plt.xlabel('Timestamp')
#     plt.ylabel('Simpson Integration Result')
#     plt.title('Cumulative Simpson Integration: $-\\frac{1}{D_{ref}} \\int f(t) dt$')
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
    plt.show()
       

if __name__ == "__main__":
    main()
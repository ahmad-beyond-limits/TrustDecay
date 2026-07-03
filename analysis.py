import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import pingouin as pg
import pwlf
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Exponential decay: y = a * exp(-b * (x - x0)) + c
def decay_func(x, a, b, c):
    return a * np.exp(-b * (x - 5)) + c

# Exponential recovery: y = a - b * exp(-c * (x - x0))
# Let's use: y = a * (1 - np.exp(-b * (x - 10))) + c
def recovery_func(x, a, b, c):
    return a * (1 - np.exp(-b * (x - 10))) + c

def fit_nonlinear_regression(df):
    print("\n--- Fitting Nonlinear Regression ---")
    results = []
    
    for persona in df['persona'].unique():
        persona_df = df[df['persona'] == persona]
        
        # Decay phase (cases 5-10)
        decay_data = persona_df[(persona_df['case_num'] >= 5) & (persona_df['case_num'] <= 10)]
        x_decay = decay_data['case_num'].values
        y_decay = decay_data['trust_score'].values
        
        decay_b = np.nan
        decay_r2 = np.nan
        try:
            # Initial guess: a=amplitude, b=decay rate, c=offset
            popt_decay, _ = curve_fit(decay_func, x_decay, y_decay, p0=[7, 0.5, 1], maxfev=10000)
            decay_b = popt_decay[1]
            
            # Calculate R-squared
            ss_res = np.sum((y_decay - decay_func(x_decay, *popt_decay))**2)
            ss_tot = np.sum((y_decay - np.mean(y_decay))**2)
            decay_r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        except Exception as e:
            print(f"Decay fit failed for {persona}: {e}")
            
        # Recovery phase (cases 10-20)
        recov_data = persona_df[(persona_df['case_num'] >= 10) & (persona_df['case_num'] <= 20)]
        x_recov = recov_data['case_num'].values
        y_recov = recov_data['trust_score'].values
        
        recov_b = np.nan
        recov_r2 = np.nan
        try:
            popt_recov, _ = curve_fit(recovery_func, x_recov, y_recov, p0=[7, 0.5, 1], maxfev=10000)
            recov_b = popt_recov[1]
            
            # Calculate R-squared
            ss_res = np.sum((y_recov - recovery_func(x_recov, *popt_recov))**2)
            ss_tot = np.sum((y_recov - np.mean(y_recov))**2)
            recov_r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        except Exception as e:
            print(f"Recovery fit failed for {persona}: {e}")
            
        results.append({
            'persona': persona,
            'decay_rate': decay_b,
            'decay_r2': decay_r2,
            'recovery_rate': recov_b,
            'recovery_r2': recov_r2
        })
        
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    return res_df

def run_ancova(df, rates_df):
    print("\n--- Running ANCOVA ---")
    print("Note: Due to N=1 trajectory per persona, ANCOVA is performed on trust scores over time (controlling for case_num), rather than on rate parameters.")
    
    # Decay phase ANCOVA
    decay_data = df[(df['case_num'] >= 5) & (df['case_num'] <= 10)]
    try:
        ancova_decay = pg.ancova(data=decay_data, dv='trust_score', covar='case_num', between='persona')
        print("Decay Phase ANCOVA (Trust Scores):\n", ancova_decay)
    except Exception as e:
        print("Could not run decay ANCOVA:", e)
        
    # Recovery phase ANCOVA
    recov_data = df[(df['case_num'] >= 10) & (df['case_num'] <= 20)]
    try:
        ancova_recov = pg.ancova(data=recov_data, dv='trust_score', covar='case_num', between='persona')
        print("Recovery Phase ANCOVA (Trust Scores):\n", ancova_recov)
    except Exception as e:
        print("Could not run recovery ANCOVA:", e)

def compute_metrics(df):
    print("\n--- Computing Metrics ---")
    metrics = []
    for persona in df['persona'].unique():
        persona_df = df[df['persona'] == persona]
        
        # Baseline trust is trust at case 5
        baseline = persona_df[persona_df['case_num'] == 5]['trust_score'].values[0]
        
        # Trust breach point: first case where trust drops below 4 (midpoint)
        breach_data = persona_df[(persona_df['case_num'] > 5) & (persona_df['trust_score'] < 4)]
        breach_point = breach_data['case_num'].min() if not breach_data.empty else None
        
        # Trust recovery threshold: cases after 10 to reach baseline
        recov_data = persona_df[(persona_df['case_num'] > 10) & (persona_df['trust_score'] >= baseline)]
        if not recov_data.empty:
            first_recov = recov_data['case_num'].min()
            threshold = first_recov - 10
        else:
            threshold = None
            
        metrics.append({
            'persona': persona,
            'baseline_trust': baseline,
            'trust_breach_point': breach_point,
            'trust_recovery_threshold': threshold
        })
        
    metrics_df = pd.DataFrame(metrics)
    print(metrics_df.to_string(index=False))
    return metrics_df

def run_piecewise_regression(df):
    print("\n--- Piecewise Regression ---")
    # Using pwlf to find structural breaks
    # We expect breaks around case 5 and case 10
    
    breaks = []
    for persona in df['persona'].unique():
        persona_df = df[df['persona'] == persona]
        x = persona_df['case_num'].values
        y = persona_df['trust_score'].values
        
        my_pwlf = pwlf.PiecewiseLinFit(x, y)
        try:
            # Fit for 3 segments (2 breaks)
            res = my_pwlf.fit(3)
            breaks.append({
                'persona': persona,
                'break_1': res[1],
                'break_2': res[2]
            })
        except Exception as e:
            print(f"Piecewise fit failed for {persona}: {e}")
            
    breaks_df = pd.DataFrame(breaks)
    print(breaks_df.to_string(index=False))
    return breaks_df

def plot_trajectories(df, model_arg):
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='case_num', y='trust_score', hue='persona', marker='o')
    plt.axvline(x=5.5, color='r', linestyle='--', label='Error Phase Starts (Case 6)')
    plt.axvline(x=10.5, color='g', linestyle='--', label='Recovery Phase Starts (Case 11)')
    plt.title(f'Trust Trajectories After Sequential AI Errors ({model_arg})')
    plt.xlabel('Case Number')
    plt.ylabel('Trust Score (1-7)')
    plt.ylim(0.5, 7.5)
    plt.legend()
    out_path = f'Analysis/{model_arg}/trust_trajectories.png'
    plt.savefig(out_path)
    print(f"\nSaved plot to {out_path}")

def run_analysis(model_arg):
    data_path = f"Analysis/{model_arg}/trust_results.csv"
    out_dir = f"Analysis/{model_arg}"
    
    import os
    import sys
    os.makedirs(out_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: {data_path} not found. Run simulation first.")
        return
        
    report_path = f"{out_dir}/analysis_report.txt"
    
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
        def flush(self):
            for f in self.files:
                f.flush()
                
    original_stdout = sys.stdout
    
    with open(report_path, "w") as f:
        sys.stdout = Tee(sys.stdout, f)
        try:
            print(f"--- Analysis Report for {model_arg} ---\n")
            rates_df = fit_nonlinear_regression(df)
            run_ancova(df, rates_df)
            compute_metrics(df)
            run_piecewise_regression(df)
        finally:
            sys.stdout = original_stdout
            
    print(f"\nSaved analysis text report to {report_path}")
    
    plot_trajectories(df, model_arg)
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=['glm4.7', 'qwen3.6'])
    args = parser.parse_args()
    run_analysis(args.model)

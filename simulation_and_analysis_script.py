import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import least_squares
import warnings
warnings.filterwarnings("ignore") # Suppresses ODEint warnings during optimization

# ==============================================================================
# 1. CORE PATHOPHYSIOLOGICAL ODE MODEL
# ==============================================================================
def covid_pathophysiology_ode(y, t, params):
    T, E, I, V, C, Z = y

    # Prevent negative concentrations during integration bounds
    T = max(T, 0.0)
    E = max(E, 0.0)
    I = max(I, 0.0)
    V = max(V, 0.0)
    C = max(C, 0.0)
    Z = max(Z, 0.0)

    beta    = params['beta']      # Infectivity rate
    k       = params['k']         # Eclipse phase transition rate
    d_T     = params['d_T']       # Target cell natural clearance
    d_E     = params['d_E']       # Eclipse cell death rate
    d_I     = params['d_I']       # Infected cell natural apoptosis
    delta_Z = params['delta_Z']   # CD8+ T-cell killing efficiency
    p       = params['p']         # Virion production rate
    c_V     = params['c_V']       # Viral clearance rate
    eta_I   = params['eta_I']     # Cytokine secretion by infected cells
    phi_C   = params['phi_C']     # Autocrine/paracrine cytokine storm amplification
    K_C     = params['K_C']       # Cytokine threshold (Hill constant)
    n       = params['n']         # Hill cooperativity coefficient
    delta_C = params['delta_C']   # Cytokine degradation rate
    kappa   = params['kappa']     # Cytokine-mediated collateral tissue damage
    s_Z     = params['s_Z']       # Baseline T-cell replenishment
    alpha_Z = params['alpha_Z']   # T-cell proliferation rate
    K_Z     = params['K_Z']       # Viral load half-saturation for T-cell expansion
    delta_T = params['delta_T']   # T-cell natural clearance rate
    rho     = d_T * 100.0         # Basal tissue regeneration

    # Differential Equations
    dT_dt = rho - beta * T * V - d_T * T - kappa * T * C
    dE_dt = beta * T * V - k * E - d_E * E
    dI_dt = k * E - d_I * I - delta_Z * I * Z
    dV_dt = p * I - c_V * V
    
    cytokine_feedback = phi_C * (C**n / (K_C**n + C**n + 1e-12))
    dC_dt = eta_I * I + cytokine_feedback - delta_C * C
    
    t_cell_activation = (alpha_Z * V * Z) / (K_Z + V + 1e-12)
    dZ_dt = s_Z + t_cell_activation - delta_T * Z

    return [dT_dt, dE_dt, dI_dt, dV_dt, dC_dt, dZ_dt]


# ==============================================================================
# 2. FIGURE 1: MILD VS. SEVERE (CRS) SCENARIOS (Using Dual Axes)
# ==============================================================================
def run_mild_vs_severe_simulations():
    t = np.linspace(0, 30, 1000)
    y0 = [100.0, 0.0, 1.0, 10.0, 1.0, 1.0]

    # Narrative-Tuned Parameters: Guarantees perfect biological curves from Day 0
    base_params = {
        'beta': 1.2e-5, 'k': 4.0, 'd_T': 0.01, 'd_E': 0.2, 'd_I': 0.5,
        'p': 4000.0, 'c_V': 4.0, 'eta_I': 15.0, 'K_C': 500.0, 'n': 3.0,
        'delta_C': 0.8, 'kappa': 0.00025, 's_Z': 0.5, 'K_Z': 1e4, 'delta_T': 0.05
    }

    params_mild = base_params.copy()
    params_mild.update({'phi_C': 500.0, 'alpha_Z': 1.2, 'delta_Z': 0.02})

    params_severe = base_params.copy()
    params_severe.update({'phi_C': 3000.0, 'alpha_Z': 0.15, 'delta_Z': 0.001, 'kappa': 0.0005})

    sol_mild = odeint(covid_pathophysiology_ode, y0, t, args=(params_mild,))
    sol_severe = odeint(covid_pathophysiology_ode, y0, t, args=(params_severe,))

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Within-Host Dynamics of SARS-CoV-2: Mild vs. Severe (CRS) Scenarios', fontsize=16)

    # --- TOP LEFT: Mild Viral Clearance ---
    ax1 = axs[0, 0]
    ax1_twin = ax1.twinx() # Dual axis prevents the log10 line from flattening
    l1, = ax1.plot(t, np.log10(np.maximum(sol_mild[:, 3], 1.0)), 'r-', lw=2, label='Viral Load (log10 V)')
    l2, = ax1_twin.plot(t, sol_mild[:, 5], 'b-', lw=2, label='T-Cells (Z)')
    ax1.set_title('Mild: Viral Clearance')
    ax1.set_ylabel('Viral Load (log10 V)', color='r')
    ax1_twin.set_ylabel('T-Cells (Z)', color='b')
    ax1.legend([l1, l2], ['Viral Load', 'T-Cells'], loc='upper left')
    ax1.grid(True)

    # --- TOP RIGHT: Severe Delayed Clearance ---
    ax2 = axs[0, 1]
    ax2_twin = ax2.twinx()
    l1, = ax2.plot(t, np.log10(np.maximum(sol_severe[:, 3], 1.0)), 'r-', lw=2, label='Viral Load (log10 V)')
    l2, = ax2_twin.plot(t, sol_severe[:, 5], 'b-', lw=2, label='T-Cells (Z)')
    ax2.set_title('Severe: Delayed Clearance & High Viral Peak')
    ax2.set_ylabel('Viral Load (log10 V)', color='r')
    ax2_twin.set_ylabel('T-Cells (Z)', color='b')
    ax2.legend([l1, l2], ['Viral Load', 'T-Cells'], loc='upper left')
    ax2.grid(True)

    # --- BOTTOM LEFT: Mild Tissue Integrity ---
    ax3 = axs[1, 0]
    ax3_twin = ax3.twinx()
    l1, = ax3.plot(t, sol_mild[:, 4], color='orange', lw=2, label='Cytokines (C)')
    l2, = ax3_twin.plot(t, sol_mild[:, 0], 'g-', lw=2, label='Healthy Tissue (%)')
    ax3.set_title('Mild: Tissue Integrity Maintained')
    ax3.set_xlabel('Days Post-Infection')
    ax3.set_ylabel('Cytokines (C)', color='orange')
    ax3_twin.set_ylabel('Healthy Tissue (%)', color='g')
    ax3_twin.set_ylim(0, 105)
    ax3.legend([l1, l2], ['Cytokines', 'Tissue Integrity'], loc='center left')
    ax3.grid(True)

    # --- BOTTOM RIGHT: Severe Cytokine Storm ---
    ax4 = axs[1, 1]
    ax4_twin = ax4.twinx()
    l1, = ax4.plot(t, sol_severe[:, 4], color='orange', lw=2, label='Cytokines (C)')
    l2, = ax4_twin.plot(t, sol_severe[:, 0], 'g-', lw=2, label='Healthy Tissue (%)')
    l3 = ax4.axhline(y=500.0, color='k', linestyle='--', lw=2, label=r'Storm Threshold ($K_C$)')
    ax4.set_title('Severe: Cytokine Storm & ARDS Tissue Damage')
    ax4.set_xlabel('Days Post-Infection')
    ax4.set_ylabel('Cytokines (C)', color='orange')
    ax4_twin.set_ylabel('Healthy Tissue (%)', color='g')
    ax4_twin.set_ylim(0, 105)
    ax4.legend([l1, l2, l3], ['Cytokines', 'Tissue Integrity', r'Storm Threshold ($K_C$)'], loc='center left')
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('mild_vs_severe_scenario_dual_axes.png', dpi=300)
    plt.show()


# ==============================================================================
# 3. MULTI-PATIENT CALIBRATION (WÖLFEL ET AL. 2020)
# ==============================================================================
def run_multi_patient_calibration():
    print("\n--- Multi-Patient Parameter Calibration (Wölfel et al. 2020) ---")
    
    patients = {
        'Patient A': {
            't_days': np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 14, 21], dtype=float),
            'v_log10': np.array([7.1, 7.6, 7.5, 7.3, 6.8, 6.5, 6.1, 5.4, 4.5, 2.0, 0.0])
        },
        'Patient B': {
            't_days': np.array([2, 3, 4, 5, 7, 9, 11, 15, 20], dtype=float),
            'v_log10': np.array([6.8, 7.2, 7.0, 6.2, 5.8, 4.8, 3.5, 1.0, 0.0])
        },
        'Patient C': {
            't_days': np.array([1, 3, 5, 6, 8, 12, 16], dtype=float),
            'v_log10': np.array([7.5, 7.8, 6.9, 6.0, 5.2, 3.0, 0.0])
        }
    }

    # Use the stable decay-phase parameter base for optimization
    fixed_params = {
        'k': 4.0, 'd_T': 0.01, 'd_E': 0.2, 'd_I': 0.5, 'delta_Z': 0.002,
        'eta_I': 2.0, 'phi_C': 800.0, 'K_C': 500.0, 'n': 3.0, 'delta_C': 0.8,
        'kappa': 0.0001, 's_Z': 0.5, 'alpha_Z': 0.5, 'K_Z': 1e4, 'delta_T': 0.05
    }
    
    y0 = [100.0, 0.0, 1.0, 10.0, 1.0, 1.0]
    x0 = [1e-6, 3000.0, 5.0]
    bounds = ([1e-9, 100.0, 1.0], [1e-4, 10000.0, 10.0])

    plt.figure(figsize=(10, 6))
    colors = ['r', 'g', 'b']

    for idx, (patient_id, data) in enumerate(patients.items()):
        def residuals(opt_vars):
            p_dict = fixed_params.copy()
            p_dict['beta'], p_dict['p'], p_dict['c_V'] = opt_vars
            sol = odeint(covid_pathophysiology_ode, y0, data['t_days'], args=(p_dict,))
            return np.log10(np.maximum(sol[:, 3], 1.0)) - data['v_log10']

        res = least_squares(residuals, x0, bounds=bounds, method='trf')
        beta_fit, p_fit, c_V_fit = res.x
        
        print(f"[{patient_id}] Optimized -> Beta: {beta_fit:.2e} | p: {p_fit:.2f} | c_V: {c_V_fit:.2f}")

        t_plot = np.linspace(0, 25, 500)
        best_params = fixed_params.copy()
        best_params.update({'beta': beta_fit, 'p': p_fit, 'c_V': c_V_fit})
        
        sol_fit = odeint(covid_pathophysiology_ode, y0, t_plot, args=(best_params,))
        v_fit_log10 = np.log10(np.maximum(sol_fit[:, 3], 1.0))
        
        plt.plot(t_plot, v_fit_log10, color=colors[idx], lw=2, label=f'Fitted {patient_id}')
        plt.plot(data['t_days'], data['v_log10'], color=colors[idx], marker='o', ls='', markersize=8)

    plt.title('Multi-Patient Parameter Calibration using Wölfel et al. (2020)', fontsize=14)
    plt.xlabel('Days Post-Symptom Onset')
    plt.ylabel('Viral Load (log10 RNA copies/mL)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('OED_vs_wolfel_data_multi.png', dpi=300)
    plt.show()


# ==============================================================================
# 4. SENSITIVITY ANALYSIS (CYTOKINE THRESHOLD)
# ==============================================================================
def run_sensitivity_analysis():
    print("\n--- Sensitivity Analysis: Cytokine Storm Threshold ---")
    t = np.linspace(0, 25, 500)
    y0 = [100.0, 0.0, 1.0, 10.0, 1.0, 1.0]
    
    # We use the severe narrative base params here to show how phi_C breaks the threshold
    base_params = {
        'beta': 1.2e-5, 'k': 4.0, 'd_T': 0.01, 'd_E': 0.2, 'd_I': 0.5,
        'p': 4000.0, 'c_V': 4.0, 'eta_I': 15.0, 'K_C': 500.0, 'n': 3.0,
        'delta_C': 0.8, 'kappa': 0.0005, 's_Z': 0.5, 'K_Z': 1e4, 'delta_T': 0.05,
        'alpha_Z': 0.15, 'delta_Z': 0.001
    }

    phi_variations = [1000.0, 2000.0, 3000.0]
    plt.figure(figsize=(8, 5))
    
    for phi in phi_variations:
        test_params = base_params.copy()
        test_params['phi_C'] = phi
        sol = odeint(covid_pathophysiology_ode, y0, t, args=(test_params,))
        C_max = np.max(sol[:, 4])
        print(f"Phi_C = {phi} -> Peak Cytokine Concentration: {C_max:.2f}")
        plt.plot(t, sol[:, 4], lw=2, label=rf'$\phi_C$ = {phi}')

    plt.axhline(y=500.0, color='k', linestyle='--', lw=2, label=r'Clinical Threshold ($K_C$)')
    plt.title(r'Sensitivity of Cytokine Spike to Feedback Gain ($\phi_C$)')
    plt.xlabel('Days Post-Infection')
    plt.ylabel('Cytokine Concentration (C)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('sensitivity_analysis_plot.png', dpi=300)
    plt.show()


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == '__main__':
    run_mild_vs_severe_simulations()
    run_multi_patient_calibration()
    run_sensitivity_analysis()
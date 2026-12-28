# Within-Host Mathematical Modeling of SARS-CoV-2 Dynamics and Cytokine Release Syndrome

This repository contains the Python implementation and simulation suite for an extended within-host ordinary differential equation (ODE) model of SARS-CoV-2 pathophysiology. The model bridges viral replication kinetics with innate and adaptive immune responses to capture the non-linear tipping point between mild infection and severe Acute Respiratory Distress Syndrome (ARDS).

## Overview

Unlike standard target-cell-limited models, this framework explicitly models:
* **6-Compartment ODE System**: Tracks uninfected epithelial target cells ($T$), eclipse-phase exposed cells ($E$), actively infected cells ($I$), free virions ($V$), pro-inflammatory cytokines ($C$), and antigen-specific CD8+ T-cells ($Z$).
* **Cytokine Release Syndrome (CRS)**: Utilizes a Hill function to formalize autocrine/paracrine cytokine amplification as a positive feedback, driving hyperinflammatory threshold transitions. Macrophages are not modeled as a separate compartment.
* **Adaptive Immune Clearance**: Captures antigen-driven CD8+ T-cell clonal expansion via Michaelis-Menten dynamics.
* **Bystander Tissue Damage**: Quantifies cytokine-mediated alveolar destruction ($\kappa T C$) representing the progression to ARDS.

## Key Results & Capabilities

* **Clinical Data Calibration**: Non-linear least squares optimization (`scipy.optimize.least_squares`) calibrated against longitudinal sputum viral load data (Wölfel et al., 2020) across multiple patients (Patients A, B, and C).
* **Mild vs. Severe Phenotypes**: Numerical simulations capturing:
  * *Mild Case*: Rapid T-cell expansion, sub-threshold cytokine levels ($C < 500$), and a transient fall in tissue integrity to about 53%, with partial recovery to about 60% by day 30.
  * *Severe Case*: Blunted T-cell activation, viral persistence, and an explosive cytokine surge (~3,700 units) exceeding the critical activation threshold ($K_C = 500$), leading to complete tissue collapse.
* **Parametric Sensitivity Analysis**: Quantifies the shift in peak cytokine concentration ($C_{\text{max}}$) across variations of the feedback gain parameter ($\phi_C$).

## Requirements

* Python 3.8+
* `numpy`
* `scipy`
* `matplotlib`

## Usage

```bash
pip install numpy scipy matplotlib
python simulation_and_analysis_script.py
```

# Appendix C — Spectral Geometry and Consistency with F ~ O(10)

## Overview

This repository contains the **computational companion** to Appendix C of the manuscript:

> **“From Fixed Points to Effective Observables:  
> Information-Structured Renormalization, Projection Geometry, and the Euclid Test of Gravitational Slip”**

The purpose of this code is to perform a **spectral geometry calculation** based on the **Standard Model + gravity field content**, using heat kernel methods, and to assess the **consistency** of the resulting spectral sum with the phenomenological projection factor  
\[
F \sim \mathcal{O}(10)
\]
required by UV–IR consistency arguments.

⚠️ **Important**:  
This code does **not** derive the projection factor \(F\) ab initio from the full functional renormalization group.  
Instead, it performs a **consistency test**:  
> *Given the Standard Model spectral content, is the required range \(F \in [6,10]\) naturally compatible with reasonable RG and projection mechanisms?*

---

## Scientific Content

The calculation follows five main steps:

### C.1 — Field Inventory
- Complete **Standard Model + graviton** field content
- Rigorous **degree-of-freedom accounting**
- **Gauge-fixed operator formulation**
  - Faddeev–Popov ghosts included directly in heat-kernel coefficients
  - No separate ghost fields → no double counting

### C.2 — Heat Kernel Coefficients
Standard Seeley–DeWitt \(b_2\) coefficients are used:
- Scalars (minimal and conformal coupling)
- Weyl fermions
- Gauge vectors (including ghosts)
- Graviton (gauge-fixed, effective coefficient)

The total spectral sum is computed as:
\[
\Sigma b_2 = \sum_s N_s\, b_2^{(s)}
\]

### C.3 — Consistency Analysis
The code tests three **independent and plausible mechanisms** relating \(\Sigma b_2\) to \(F\):

1. **Exponential accumulation**
2. **Threshold-weighted FRG-inspired model**
3. **Power-law scaling**

No parameters are tuned a posteriori; the analysis checks whether **natural parameter ranges** yield  
\[
F \in [6,10].
\]

### C.4 — Visualization
Publication-quality figures are generated:
- Field content breakdown
- Spectral sum contributions
- \(F(\Sigma b_2)\) behavior in each model
- Model comparison summary

### C.5 — Export
Numerical results are exported to:
- `Appendix_C_Results.json`
- `Appendix_C_Summary.txt`

---

## Key Result

Using Standard Model field content and standard heat-kernel coefficients, the code finds:

\[
\Sigma b_2 \simeq 21.97 \pm 0.60
\]

This value is **naturally compatible** with a projection factor  
\[
F \sim \mathcal{O}(10)
\]
under multiple independent and physically reasonable RG / projection mechanisms.

**No fine-tuning is required.**

---

## Files

- `appendix_c_spectral_geometry.py`  
  Main executable script containing the full calculation

Generated automatically when running the code:
- `Appendix_C_Spectral_Consistency.png`
- `Appendix_C_Results.json`
- `Appendix_C_Summary.txt`

---

## Requirements

- Python ≥ 3.8
- NumPy
- SciPy
- Pandas
- Matplotlib

All dependencies are standard scientific Python packages.

---

## How to Run

```bash
python appendix_c_spectral_geometry.py

# train-vibration-anomaly-detection
Physics-based LSTM autoencoder for real-time anomaly detection in high-speed train suspensions. Quarter-car ODE model with semi-active hydraulic safety interlock. Interactive Gradio UI.
# Train Vibration Anomaly Detection System
**BEng Third Year Project — Lancaster University**  
High-speed train suspension concept design with ML-based anomaly detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1uJTeCjOYhtzXJRkvNBKLKahWS3dcTnob?usp=drive_link)

> ⚠️ **Concept Project — Not for Deployment**  
> This is an academic learning project exploring physics-based simulation and ML-based anomaly detection. It is not a certified safety system and should not be used in real railway or industrial applications.

---
## Overview
Physics-based anomaly detection system for high-speed train suspensions.
Combines a two-degree-of-freedom quarter-car mechanical model with an LSTM
autoencoder, triggering a semi-active hydraulic safety interlock on confirmed
anomaly detection.

The system simulates realistic rail surface inputs — including switch thumps and
broken-rail shock events — and demonstrates how an ML layer can respond to
structural faults faster than rule-based monitoring alone.

---
## System Architecture

### 1 — Suspension Physics Model
Two-mass quarter-car ODE solved with RK45 (`scipy.integrate.solve_ivp`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| M1 | 1,500 kg | Bogie/axle assembly mass |
| M2 | 15,000 kg | Carriage body mass |
| K1 | 800,000 N/m | Primary spring stiffness |
| C1 | 20,000 N·s/m | Primary damping (fixed) |
| K2 | 120,000 N/m | Air spring stiffness |
| C_AIR | 3,000 N·s/m | Air spring damping (always on) |
| C_HYD open | 2,000 N·s/m | Hydraulic damper, valve open |
| C_HYD closed | 37,000 N·s/m | Hydraulic damper, valve closed |

The air spring handles load support and ride comfort. The hydraulic damper
handles fast shock energy — and its valve can be switched in milliseconds,
making it suitable for active safety response.

### 2 — LSTM Autoencoder
Trained exclusively on clean (normal operation) vibration data:
- Sliding-window reconstruction: the model learns to reconstruct normal signals
- Anomaly score: MSE between input and reconstruction per window
- Threshold: dynamic (mean + n·σ of training reconstruction errors)
- Debounce: N consecutive windows above threshold required before alert fires

### 3 — Safety Interlock
On confirmed anomaly:
- Hydraulic valve closes: total secondary damping jumps from 5,000 → 40,000 N·s/m
- Train speed reduced proportionally to peak anomaly severity
- Air spring continues operating throughout — load support maintained
- Minimum safe crawl speed floor of 30 km/h

---
## Interactive Demo
Built with Gradio. Adjustable parameters: sequence length, sensitivity (σ),
confirmation windows, batch size, and rolling RMS feature toggle.

Run the notebook in Colab and interact with the full dashboard in-browser.

---
## Libraries
`tensorflow` · `keras` · `scipy` · `numpy` · `pandas` · `scikit-learn`  
`matplotlib` · `gradio`

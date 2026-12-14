# Quantum Wavefunction Localization & Born Rule Simulator

An interactive multi-page **Streamlit** web application for simulating and visualizing quantum wavefunction localization, Fourier superposition, the discrete Born rule, and the Heisenberg uncertainty principle.

Developed for **COMP 312 (Applied Physics)** at the **Department of Computer Science and Engineering, Kathmandu University**.

---

## Overview

A single plane wave $\varphi_k(x) = e^{ikx}$ is completely delocalized across all of space. Through Fourier superposition over a band of wavenumbers $[k_{\min}, k_{\max}]$, plane waves interfere constructively near $x = 0$ and destructively elsewhere—forming a localized wave packet.

This project bridges abstract quantum formalism and physical intuition by replacing static plots with real-time, browser-based numerical simulations using **vectorized NumPy**, **Matplotlib**, **Pandas**, and **Streamlit**.

---

## Modules & Features

| Module | Description | Key Concepts |
| :--- | :--- | :--- |
| **1. Wavefunction Localization** | Evaluates the closed-form continuous Fourier integral over $[k_{\min}, N]$, visualizes golden-ratio-sampled plane waves, complex $\psi(x)$ (real, imaginary, envelope), and $\lvert\psi(x)\rvert^2$ with $\pm\sigma_x$ markers. | Fourier synthesis, constructive/destructive interference, $\Delta x \propto 1/\Delta k$ |
| **2. Born Rule Probabilities** | Discretizes the flat ("top-hat") $k$-band into $N$ states, computes probability amplitudes $c_n$, verifies $\sum_{n=1}^{N} \lvert c_n \rvert^2 = 1$, and reconstructs $\lvert\psi(x)\rvert^2$ via Riemann summation. | Born rule, probability amplitudes, discrete-to-continuous convergence |
| **3. Superposition Build-Up** | Plots partial superpositions $\psi_m(x)$ as terms $m = 1 \dots N$ are added incrementally, showing the emergence of a sharp localized peak from flat sinusoidal waves. | Partial Fourier sums, interference build-up |
| **4. Uncertainty Principle** | Numerically integrates $\langle x \rangle$ and $\langle x^2 \rangle$ (trapezoidal rule) from the normalized $\text{sinc}^2$ density and compares $\Delta x \cdot \Delta p$ against $\hbar/2$ ($\hbar = 1$). | Expectation values, Heisenberg bound ($\Delta x \cdot \Delta p \geq \hbar/2$) |

---

## Tech Stack

* **Language:** Python 3.10+
* **Web UI:** Streamlit 1.25+
* **Numerical Computing:** NumPy 1.24+ (vectorized complex exponentials & trapezoidal integration)
* **Visualization:** Matplotlib 3.7+
* **Data Tables:** Pandas 2.0+

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/avinaw3823-svg/quantum-wavepacket-visualizer.git
cd quantum-wavepacket-visualizer

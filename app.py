import streamlit as st

st.set_page_config(
    page_title="Quantum Wavepacket Visualizer",
    page_icon="⚛️",
    layout="wide",
)

st.title("⚛️ Quantum Wavefunction Localization & Born Rule Simulator")

st.markdown("""
An interactive computational physics web application built with **Python, NumPy, Matplotlib, and Streamlit**
to visualize how localized quantum states emerge from the Fourier superposition of delocalized plane waves.

### Modules Included (Use the Sidebar to Navigate)
1. **Wavefunction Localization:** Continuous Fourier integration over a momentum band $[k_{\\min}, k_{\\max}]$, showing individual plane waves, complex $\\psi(x)$, and probability density $|\\psi(x)|^2$.
2. **Born Rule Probabilities:** Discretizes the $k$-band into $N$ plane-wave states, computes Born amplitudes $c_n$, verifies $\\sum |c_n|^2 = 1$, and reconstructs $|\\psi(x)|^2$.
3. **Superposition Build-Up:** Animates/compares partial sums $\\psi_m(x)$ term-by-term to demonstrate constructive interference near $x=0$ and destructive interference elsewhere.
4. **Uncertainty Principle:** Numerically integrates $\\langle x \\rangle$ and $\\langle x^2 \\rangle$ across bandwidths to verify $\\Delta x \\cdot \\Delta p \\geq \\hbar / 2$.

---
*Developed as part of COMP 312 (Applied Physics), Department of Computer Science and Engineering, Kathmandu University.*
""")
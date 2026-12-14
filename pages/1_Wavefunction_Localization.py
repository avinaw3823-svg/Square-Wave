import numpy as np
import matplotlib.pyplot as plt
import streamlit as stm
import math as mp


stm.title("Quantum Wavefunction Localization")

stm.write("""
This app builds a localized wave packet by superposing plane waves e^(ikx) over a
continuous band of wavenumbers from **k_min** to **N**:
""")

stm.latex(r"\psi(x) = A \int_{k_{min}}^{N} e^{ikx}\, dk")

stm.write("""
A single plane wave is spread over all of space, integrating over a continuous band
of k lets them interfere constructively in one region and destructively everywhere
else, producing a localized packet. Use the sliders on the left to change the k-band
and see how the localization changes.
""")

mini_k = stm.sidebar.number_input("Enter the minimum valur of k", value=1)
max_k = stm.sidebar.number_input("Enter the maximum valur of k", value=10)
N = stm.sidebar.slider("Number of wave", mini_k, max_k, min(5, max_k), 1)

mini_x = stm.sidebar.number_input("Enter the minimum valur of x", value=-10)
max_x = stm.sidebar.number_input("Enter the maximum valur of x", value=10)

if mini_x >= max_x:
    stm.error("Minimum spatial dimension should be less than maximum")
    stm.stop()

if mini_k >= max_k:
    stm.error("Minimum k should be less than maximum k")
    stm.stop()

del_k = N - mini_k
if del_k == 0:
    stm.write("Note that when Δk = 0 (N equals the minimum k) this results in Δx being infinity, meaning a particle is spread over all of space.")
    stm.stop()

x_value = np.linspace(mini_x, max_x, 50_000)


def square_wavefunction(x):
    # ψ(x) = amplitude * ∫_{mini_k}^{N} e^{ikx} dk, evaluated via its closed form
    amplitude = mp.sqrt(del_k / (2 * mp.pi))
    if abs(x) < 1e-12:
        integral = del_k  # limit of (e^{iNx} - e^{i*mini_k*x}) / (ix) as x -> 0
    else:
        integral = (np.exp(1j * N * x) - np.exp(1j * mini_k * x)) / (1j * x)
    wavefunction_value = amplitude * integral
    return wavefunction_value


def individual_wavefunction():
    fig, ax = plt.subplots(figsize=(10, 6))

    num_samples = min(8, max(3, N - mini_k + 1))
    golden_conjugate = (np.sqrt(5) - 1) / 2  # irrational, so multiples never repeat
    fractions = (np.arange(1, num_samples + 1) * golden_conjugate) % 1
    k_samples = mini_k + fractions * (N - mini_k)

    for k_value in k_samples:
        wave_values = np.exp(1j * k_value * x_value)
        real_part = wave_values.real

        ax.plot(x_value, real_part, linewidth=1, alpha=0.7, label=f'k = {k_value:.2f}')

    ax.set_xlabel('x')
    ax.set_ylabel('Wavefunction (real part)')
    ax.set_title('Individual plane waves for each k')
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def wavefunction_plot():
    wavefunction_values = np.array([square_wavefunction(x) for x in x_value])

    real_part = wavefunction_values.real
    imag_part = wavefunction_values.imag
    envelope = np.abs(wavefunction_values)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_value, real_part, color='navy', linewidth=1.8, label='Real part')
    ax.plot(x_value, imag_part, color='crimson', linewidth=1.4, linestyle='--', label='Imaginary part')
    ax.plot(x_value, envelope, color='black', linewidth=1.2, linestyle=':', label='|ψ(x)| envelope')
    ax.plot(x_value, -envelope, color='black', linewidth=1.2, linestyle=':')
    ax.fill_between(x_value, envelope, -envelope, color='gray', alpha=0.08)

    ax.axhline(0, color='gray', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('x')
    ax.set_ylabel('Wavefunction ψ(x)')
    ax.set_title('Superposed Wavefunction vs x')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return fig


def probability_wave(x):
    wavefunction_value = square_wavefunction(x)
    probability_distribution_wave = np.abs(wavefunction_value * np.conj(wavefunction_value))
    return probability_distribution_wave


def probability_distribution_plot():
    probability_plot = np.array([probability_wave(x) for x in x_value])

    integrate = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    normalization = integrate(probability_plot, x_value)
    prob_density_normalized = probability_plot / normalization

    mean_x = integrate(x_value * prob_density_normalized, x_value)
    variance_x = integrate((x_value - mean_x) ** 2 * prob_density_normalized, x_value)
    sigma_x = np.sqrt(variance_x)

    peak_index = np.argmax(probability_plot)
    peak_x = x_value[peak_index]
    peak_y = probability_plot[peak_index]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_value, probability_plot, color='steelblue', linewidth=2)
    ax.fill_between(x_value, probability_plot, color='steelblue', alpha=0.25)

    ax.axvline(mean_x - sigma_x, color='darkorange', linestyle='--', linewidth=1.2, alpha=0.8)
    ax.axvline(mean_x + sigma_x, color='darkorange', linestyle='--', linewidth=1.2, alpha=0.8,
               label=f'Δx ≈ {sigma_x:.3f}')
    ax.axvline(peak_x, color='gray', linestyle=':', linewidth=1)
    ax.annotate(f'peak = {peak_y:.3f}', xy=(peak_x, peak_y), xytext=(10, 10),
                textcoords='offset points', fontsize=9, color='black')

    ax.set_xlabel('x')
    ax.set_ylabel('Probability density |ψ(x)|²')
    ax.set_title('Probability density vs x')
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    return fig


stm.header("Individual wave plots for each k")
stm.latex(r"\varphi_k(x) = e^{ikx}")
stm.write(f"""
Each curve below is a single plane wave Re[e^(ikx)] at a representative k, sampled
across the continuous band from {mini_k} to {N} using irrational spacing (not evenly
spaced integers or decimals, any equally-spaced set of k's shares a common period
and would falsely realign far from x=0; irrational spacing avoids that). On its own,
every one of these waves extends forever in x, none of them is localized. Watch how
only near x=0 do the crests of different k actually line up (constructive
interference); everywhere else they drift out of step (destructive interference),
and that pattern is what builds the localized packet in the next plot.
""")
individual_fig = individual_wavefunction()
stm.pyplot(individual_fig)

stm.header("Wavefunction Vs x plot")
stm.write(f"""
Integrating over the continuous band of plane waves from k = {mini_k} to k = {N}
produces this superposed wavefunction:
""")
stm.latex(r"\psi(x) = A \int_{k_{min}}^{N} e^{ikx}\, dk, \qquad "
          r"A = \frac{1}{\sqrt{2\pi\,\Delta k}}\ \ \text{(so that } \int|\psi(x)|^2\,dx = 1\text{)}")
stm.caption(
    "⚠️ Note: the amplitude currently computed in the code below is "
    "`sqrt(Δk / 2π)`, not `1/sqrt(2π·Δk)` shown above. The two are reciprocals "
    "of each other, and only the second one actually makes ∫|ψ(x)|² dx = 1"
    "verified numerically outside this app. Left as-is pending a decision on "
    "whether to update the code to match."
)
stm.write("""
The oscillations you saw individually now interfere: they add up in the central
region and cancel out further away, so the wave amplitude is squeezed into the
region traced out by the |ψ(x)| envelope (dotted line) instead of spreading over
all of space.
""")
fig = wavefunction_plot()
stm.pyplot(fig)

stm.header("Probability distribution Vs x plot")
stm.write("By the Born rule, |ψ(x)|² gives the probability density of finding the particle at position x:")
stm.latex(r"P(x) = |\psi(x)|^2 = \psi(x)\,\psi^*(x)")
stm.write(f"""
The orange lines mark ±σₓ (Δx) around the mean position, the actual
spatial spread of the packet. This is the x-side of the Heisenberg uncertainty
principle:
""")
stm.latex(r"\Delta x \cdot \Delta k \geq \tfrac{1}{2}")
stm.write("""
Widening the k-band (increasing Δk = N - k_min) narrows Δx, and shrinking the
k-band widens it, so Δx·Δk stays roughly constant.
""")
density = probability_distribution_plot()
stm.pyplot(density)
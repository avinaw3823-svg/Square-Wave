import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as stm

trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

stm.title("Born Rule: Discrete Probability Amplitudes")

stm.write("""
On the **Wavefunction Localization** page, ψ(x) was built by *continuously*
superposing plane waves e^(ikx) over a band of k from k_min to k_max:

ψ(x) = A ∫ e^(ikx) dk

Here, instead, that same k-band is **chopped into N discrete plane-wave states**
k₁, k₂, k₃, ... , kₙ (a Riemann-sum breakdown of the integral above). Each discrete
state is assigned a probability amplitude **cₙ**, computed individually from the
formula below. The **Born rule** says the probability of "finding" the particle in
state n is |cₙ|², and since the k-band is flat (a top-hat / "square" distribution —
hence the project's name), every state gets an **equal share of probability**:
""")

stm.latex(r"c_n = \sqrt{\frac{\Delta k}{\Delta k_{\text{total}}}}\;,\qquad "
          r"\Delta k = \frac{k_{max}-k_{min}}{N}\;,\qquad "
          r"P_n = |c_n|^2 = \frac{1}{N}")

stm.write("The Born rule for a discrete basis: the probability of state n is |cₙ|².")
stm.latex(r"P_n = |c_n|^2, \qquad \sum_{n=1}^{N} P_n = 1")

stm.write("""
This page (1) computes c₁, c₂, c₃, ... cₙ one at a time from that formula,
(2) checks that Σ|cₙ|² = 1 exactly (Born rule normalization), (3) plots |cₙ|² against
k (the discretized, "square" shape in k-space), and (4) rebuilds ψ(x) from those same
cₙ's and plots |ψ(x)|² against x, the same probability density from the localization
page, now shown to emerge from discrete Born-rule probabilities in k-space.
""")

# ---------------------------------------------------------------- sidebar ----
k_min = stm.sidebar.number_input("Enter the minimum value of k", value=1.0)
k_max = stm.sidebar.number_input("Enter the maximum value of k", value=10.0)

if k_min >= k_max:
    stm.error("Minimum k should be less than maximum k")
    stm.stop()

n_max = int(min(500, max(50, round(k_max * 10))))
N = stm.sidebar.slider(
    f"Number of discrete states, N (i.e. c1, c2, ... cN) — max {n_max}",
    2, n_max, min(6, n_max), 1,
)

x_min = stm.sidebar.number_input("Enter the minimum value of x", value=-10.0)
x_max = stm.sidebar.number_input("Enter the maximum value of x", value=10.0)

if x_min >= x_max:
    stm.error("Minimum x should be less than maximum x")
    stm.stop()

# ------------------------------------------------------------- k-side math ----
delta_k_total = k_max - k_min
delta_k = delta_k_total / N

k_n = np.array([k_min + (n - 0.5) * delta_k for n in range(1, N + 1)])

# Compute c_n one at a time, exactly as the formula is stated above.
c_n = []
for n in range(1, N + 1):
    c = np.sqrt(delta_k / delta_k_total)
    c_n.append(c)
c_n = np.array(c_n)

prob_n = c_n ** 2
sum_prob = prob_n.sum()

# ------------------------------------------------------------- x-side math ----
x_value = np.linspace(x_min, x_max, 50_000)


def build_terms(x):
    # individual weighted terms: c_n * sqrt(delta_k) * e^(i k_n x) / sqrt(2*pi)
    # term n on its own is the n-th plane wave weighted by its Born amplitude c_n
    phase = np.exp(1j * np.outer(k_n, x))
    return (c_n * np.sqrt(delta_k))[:, None] * phase / np.sqrt(2 * np.pi)


terms_x = build_terms(x_value)          # shape (N, n_x), one row per c_n term
cumulative_x = np.cumsum(terms_x, axis=0)  # row m-1 = sum of the first m terms

psi_x = cumulative_x[-1]                # full N-term superposition
prob_x_raw = np.abs(psi_x) ** 2
norm_x = trapz(prob_x_raw, x_value)
prob_x = prob_x_raw / norm_x
check_x = trapz(prob_x, x_value)

# ---------------------------------------------------------------- table ----
stm.header(f"Step 1: Computing c₁ through c_{N} individually")

table = pd.DataFrame({
    "n": np.arange(1, N + 1),
    "kₙ": k_n,
    "cₙ": c_n,
    "|cₙ|² = Pₙ": prob_n,
})
stm.dataframe(
    table.style.format({"kₙ": "{:.4f}", "cₙ": "{:.6f}", "|cₙ|² = Pₙ": "{:.6f}"}),
    use_container_width=True, hide_index=True,
)

stm.metric("Σ |cₙ|²  (must equal 1 by the Born rule)", f"{sum_prob:.10f}")
if np.isclose(sum_prob, 1.0):
    stm.success("Verified: the probabilities of all N discrete states sum to 1.")
else:
    stm.warning("Sum deviates from 1 — check inputs.")

# ---------------------------------------------------------- plot vs k ----
stm.header("Step 2: |cₙ|² vs k")
stm.write("""
Every discrete k-state carries the same probability 1/N, so this plot is flat,
literally the discretized "square" (top-hat) shape of the k-band. Increasing N
adds more, thinner bars that still sum to 1.
""")

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(k_n, prob_n, width=delta_k * 0.9, color='mediumpurple', edgecolor='black',
        alpha=0.85, label='|cₙ|² (probability of state n)')
ax1.axhline(1 / N, color='black', linestyle='--', linewidth=1, alpha=0.6,
            label=f'1/N = {1/N:.4f}')
ax1.set_xlabel('k')
ax1.set_ylabel('Probability  |cₙ|²')
ax1.set_title('Discrete Born probabilities across the k-band')
ax1.set_ylim(bottom=0)
ax1.legend()
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
stm.pyplot(fig1)

# ---------------------------------------------------------- plot vs x ----
stm.header("Step 3: Reconstructed |ψ(x)|² vs x")
stm.write(f"""
Superposing all {N} discrete plane waves weighted by their Born amplitudes cₙ
reconstructs the localized probability density in position space
(numerical integral ∫|ψ(x)|² dx = {check_x:.6f}):
""")

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(x_value, prob_x, color='steelblue', linewidth=2, label='Normalized |ψ(x)|²')
ax2.fill_between(x_value, prob_x, color='steelblue', alpha=0.25)
ax2.set_xlabel('x')
ax2.set_ylabel('Probability density |ψ(x)|²')
ax2.set_title(f'Position-space probability density from N = {N} discrete states')
ax2.set_ylim(bottom=0)
ax2.legend()
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
stm.pyplot(fig2)
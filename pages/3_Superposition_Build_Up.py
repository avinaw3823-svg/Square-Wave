import numpy as np
import matplotlib.pyplot as plt
import streamlit as stm

trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

stm.title("Superposition Build-Up")

stm.write("""
This page shows the wavefunction being assembled one Born-amplitude term at a
time. The same discrete decomposition from the "Born Probability" page,
watched term by term instead of all at once.
""")

stm.latex(r"""
\psi_m(x) = \sum_{n=1}^{m} c_n \sqrt{\Delta k}\; \frac{e^{i k_n x}}{\sqrt{2\pi}}
""")

stm.write("""
Each term added is one plane wave, weighted by its own Born amplitude cₙ.
As m grows from 1 toward N, the terms interfere: constructively near x = 0,
destructively everywhere else.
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

c_n = np.array([np.sqrt(delta_k / delta_k_total) for _ in range(1, N + 1)])

# ------------------------------------------------------------- x-side math ----
x_value = np.linspace(x_min, x_max, 50_000)


def build_terms(x):
    # individual weighted terms: c_n * sqrt(delta_k) * e^(i k_n x) / sqrt(2*pi)
    phase = np.exp(1j * np.outer(k_n, x))
    return (c_n * np.sqrt(delta_k))[:, None] * phase / np.sqrt(2 * np.pi)


terms_x = build_terms(x_value)             # shape (N, n_x), one row per c_n term
cumulative_x = np.cumsum(terms_x, axis=0)  # row m-1 = sum of the first m terms

# ------------------------------------------------------- superposition build-up ----
m = stm.slider("Include the first m of the N terms", 1, N, N, 1)

snapshot_ms = sorted(set(
    max(1, round(m * frac)) for frac in (0.2, 0.4, 0.6, 0.8, 1.0)
))
snapshot_ms = [s for s in snapshot_ms if s <= m] or [m]
if snapshot_ms[-1] != m:
    snapshot_ms.append(m)

colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(snapshot_ms)))

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5))

for color, mm in zip(colors, snapshot_ms):
    partial_psi = cumulative_x[mm - 1]
    ax_a.plot(x_value, partial_psi.real, color=color, linewidth=1.6,
              label=f'm = {mm}')
    ax_b.plot(x_value, np.abs(partial_psi) ** 2, color=color, linewidth=1.6,
              label=f'm = {mm}')

ax_a.set_xlabel('x')
ax_a.set_ylabel('Re[ψₘ(x)]')
ax_a.set_title('Real part as terms are added')
ax_a.legend(fontsize=8)
ax_a.grid(True, alpha=0.3)

ax_b.set_xlabel('x')
ax_b.set_ylabel('|ψₘ(x)|²  (raw, not renormalized)')
ax_b.set_title('Probability density as terms are added')
ax_b.legend(fontsize=8)
ax_b.grid(True, alpha=0.3)

fig.tight_layout()
stm.pyplot(fig)

peak_first = np.max(np.abs(cumulative_x[snapshot_ms[0] - 1]) ** 2)
peak_last = np.max(np.abs(cumulative_x[m - 1]) ** 2)

stm.write(f"""
With only **{snapshot_ms[0]}** term(s), the wave is spread out and its peak
probability density is low (peak ≈ {peak_first:.4f}). Adding more terms lets the
plane waves interfere constructively near x = 0 and destructively elsewhere: the
peak grows (peak ≈ {peak_last:.4f} at m = {m}) while the packet narrows, this
*is* the physical effect of superposing more cₙ-weighted plane waves, and it's
exactly the same mechanism behind the Δx–Δk trade-off on the Uncertainty
Principle page, just built here one discrete Born-rule term at a time instead of
one continuous k at a time.
""")
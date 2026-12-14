import numpy as np
import pandas as pd
import streamlit as stm
import matplotlib.pyplot as plt

stm.title("Uncertainity Principle")

stm.write("""
For each bandwidth Δk = k − k_min, the position-space probability density has the
following (normalized) sinc² shape, and Δx, Δp are computed from it:
""")
stm.latex(r"P(x) = \frac{2}{\pi\,\Delta k}\cdot\frac{\sin^2(\Delta k\, x/2)}{x^2}, "
          r"\qquad \Delta x = \sqrt{\langle x^2\rangle - \langle x\rangle^2}")
stm.write("Δp is the standard deviation of k, treated as uniformly distributed over the band of width Δk (ħ = 1):")
stm.latex(r"\Delta p = \frac{\Delta k}{2\sqrt{3}} \qquad \text{(std. dev. of a uniform distribution of width } \Delta k\text{)}")
stm.latex(r"\Delta x \cdot \Delta p \geq \frac{\hbar}{2}, \qquad \hbar = 1 \text{ in this app}")

k_mini = stm.sidebar.number_input("Enter minimum k", value=0)
k_max = stm.sidebar.number_input("Enter maximum k", value=10)

if k_mini >= k_max:
    stm.error("Minimum spatial dimension should be less than maximum")
    stm.stop()

N = stm.sidebar.slider("Enter number of wave", k_mini, k_max, min(max(5, k_mini), k_max))

x_mini = stm.sidebar.number_input("Enter minimum x", value=-10)
x_max = stm.sidebar.number_input("Enter maximum x", value=10)

if x_mini >= x_max:
    stm.error("Minimum x should be less than maximum x")
    stm.stop()

if x_mini != -x_max:
    stm.caption("Note: |ψ(x)|² is symmetric about x = 0. For a physically meaningful ⟨x⟩ and Δx, "
                "use a domain symmetric about zero (e.g. x_mini = -x_max).")

trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
x = np.linspace(x_mini, x_max, 50001)
near_zero = np.abs(x) < 1e-10
safe_x = np.where(near_zero, 1.0, x)


def expecation_values():
    k_used = []
    exp_x_values = []
    exp_x_sq_values = []

    for k in range(1, N):
        if k == k_mini:
            continue

        delk = k - k_mini
        amp = 2 / (np.pi * delk)
        sinc_sq = np.where(near_zero, (delk / 2) ** 2, np.sin(delk * x / 2) ** 2 / safe_x ** 2)
        density = amp * sinc_sq

        exp_x = trapz(x * density, x)
        exp_x_sq = trapz(x ** 2 * density, x)

        k_used.append(k)
        exp_x_values.append(exp_x)
        exp_x_sq_values.append(exp_x_sq)

    return k_used, exp_x_values, exp_x_sq_values


k_used, x_expecation, x_squred = expecation_values()

h_cut = 1
delta_x = []
delta_p = []

for idx, i in enumerate(k_used):
    del_x = np.sqrt(x_squred[idx] - x_expecation[idx] ** 2)
    delta_x.append(del_x)

    del_p = (h_cut / (2 * np.sqrt(3))) * (i - k_mini)
    delta_p.append(del_p)

product = [dx * dp for dx, dp in zip(delta_x, delta_p)]

results_table = pd.DataFrame({
    "k": k_used,
    "⟨x⟩": x_expecation,
    "Δx": delta_x,
    "Δp": delta_p,
    "Δx · Δp": product,
})
results_table["Satisfies ħ/2"] = results_table["Δx · Δp"] >= h_cut / 2

stm.subheader("Uncertainty values per k")


def highlight_violation(row):
    color = '' if row["Satisfies ħ/2"] else 'background-color: #fdd'
    return [color] * len(row)


styled_table = results_table.style.format({
    "⟨x⟩": "{:.4f}",
    "Δx": "{:.4f}",
    "Δp": "{:.4f}",
    "Δx · Δp": "{:.4f}",
}).apply(highlight_violation, axis=1)

stm.dataframe(styled_table, use_container_width=True, hide_index=True)

# --- Plot: delta_x * delta_p vs N (k) ---
fig, ax = plt.subplots(figsize=(10, 6))

colors = ['crimson' if p < h_cut / 2 else 'teal' for p in product]

ax.plot(k_used, product, color='steelblue', linewidth=1.5, zorder=1)
ax.fill_between(k_used, product, h_cut / 2, where=[p >= h_cut / 2 for p in product],
                 color='teal', alpha=0.12, interpolate=True)
ax.scatter(k_used, product, c=colors, s=60, edgecolors='black', linewidths=0.6, zorder=2)

ax.axhline(y=h_cut / 2, color='gray', linestyle='--', linewidth=1.5, label='ħ/2 (Heisenberg limit),ħ = 1 ')

for k_val, p_val in zip(k_used, product):
    ax.annotate(f'{p_val:.2f}', xy=(k_val, p_val), xytext=(0, 8),
                textcoords='offset points', fontsize=8, ha='center', color='dimgray')

ax.set_xlabel('k (quantum number / N)')
ax.set_ylabel('Δx · Δp')
ax.set_title('Uncertainty Product Δx·Δp vs k')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
fig.tight_layout()

stm.pyplot(fig)
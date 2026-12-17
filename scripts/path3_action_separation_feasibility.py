#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Generate the deterministic local action-separation certificate."
)
parser.add_argument(
    "--outdir", type=Path,
    default=ROOT / "results/path3_action_separation_reproduction",
    help="New output directory; existing directories are not overwritten."
)
args = parser.parse_args()
OUT = args.outdir.expanduser()
if not OUT.is_absolute():
    OUT = ROOT / OUT
OUT = OUT.resolve()
OUT.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# Baseline construction values from the current paper
# ------------------------------------------------------------

b0 = 0.7518333861
r0 = np.sqrt(1.52)

# Minimum baseline action norms and pairwise action separation
s0 = 0.7579035528
d0 = 1.1993689807

rho0 = 0.02
delta0 = 0.01
m_err0 = 0.7428668851

# Explicit local perturbation neighborhood
db = 0.005
dy = 0.005
drho = 0.001
ddelta = 0.001

# ------------------------------------------------------------
# Conservative perturbed bounds
# ------------------------------------------------------------

b_upper = b0 + db

rho_min = rho0 - drho
rho_max = rho0 + drho
delta_max = delta0 + ddelta

# Perturbation of ||B y_i||
s_lower = s0 - dy * r0 - b_upper * dy

# Perturbation of ||B(y_i-y_j)||
d_lower = d0 - 2 * dy * r0 - 2 * b_upper * dy

# Correct-action output upper bounds
correct_center_upper = b_upper * rho_max
correct_external_upper = b_upper * delta_max

# Wrong-action output lower bounds
wrong_center_source_lower = s_lower - b_upper * rho_max
wrong_external_center_lower = s_lower - b_upper * delta_max
wrong_external_other_lower = d_lower - b_upper * delta_max

# Three strict action-separation checks
checks = {
    "correct_center_action_inside_center":
        correct_center_upper < rho_min,

    "correct_external_action_inside_center":
        correct_external_upper < rho_min,

    "wrong_action_from_center_source_outside_center":
        wrong_center_source_lower > rho_max,

    "wrong_center_action_from_external_source_outside_center":
        wrong_external_center_lower > rho_max,

    "wrong_external_action_from_external_source_outside_center":
        wrong_external_other_lower > rho_max,
}

# Normalized feasible-region parameters
alpha0 = rho0 / delta0
mu0 = m_err0 / rho0

alpha_min = rho_min / delta_max

# Conservative normalized error margin under the perturbation box
mu_local_lower = wrong_external_center_lower / rho_max

# Conditions: b < 1, b/alpha < 1, mu > 1
normalized_checks = {
    "b_less_than_one": b_upper < 1.0,
    "b_less_than_alpha": b_upper < alpha_min,
    "mu_greater_than_one": mu_local_lower > 1.0,
}

all_checks = {**checks, **normalized_checks}

if not all(all_checks.values()):
    raise RuntimeError(
        "Local robustness certificate failed. "
        "Do not claim robustness for this perturbation neighborhood."
    )

# ------------------------------------------------------------
# Save numerical certificate
# ------------------------------------------------------------

certificate = {
    "baseline": {
        "b_max": b0,
        "r_max": float(r0),
        "min_action_norm": s0,
        "min_pairwise_action_separation": d0,
        "rho": rho0,
        "delta": delta0,
        "m_err": m_err0,
        "alpha_rho_over_delta": alpha0,
        "mu_m_err_over_rho": mu0,
    },
    "perturbation_radii": {
        "spectral_norm_delta_B": db,
        "center_displacement_norm": dy,
        "absolute_delta_rho": drho,
        "absolute_delta_delta": ddelta,
    },
    "perturbed_parameter_bounds": {
        "b_upper": b_upper,
        "rho_min": rho_min,
        "rho_max": rho_max,
        "delta_max": delta_max,
        "alpha_lower": alpha_min,
        "mu_local_lower": mu_local_lower,
    },
    "action_output_bounds": {
        "correct_center_action_upper": correct_center_upper,
        "correct_external_action_upper": correct_external_upper,
        "wrong_center_source_lower": wrong_center_source_lower,
        "wrong_external_center_action_lower": wrong_external_center_lower,
        "wrong_external_other_action_lower": wrong_external_other_lower,
    },
    "strict_checks": all_checks,
    "all_checks_pass": all(all_checks.values()),
    "interpretation": (
        "Deterministic local robustness certificate for the stated "
        "operator, center, and radius perturbation neighborhood. "
        "The certificate applies to the stated operator, center, and radius perturbation neighborhood."
    ),
}

(OUT / "local_perturbation_certificate.json").write_text(
    json.dumps(
        certificate,
        indent=2,
        ensure_ascii=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
    ),
    encoding="utf-8",
)

pd.DataFrame([
    {"quantity": k, "value": v}
    for k, v in certificate["perturbed_parameter_bounds"].items()
] + [
    {"quantity": k, "value": v}
    for k, v in certificate["action_output_bounds"].items()
]).to_csv(OUT / "local_perturbation_bounds.csv", index=False)

# ------------------------------------------------------------
# Feasible-region plot in (b, alpha), with mu > 1 as the
# independent third-coordinate requirement.
# ------------------------------------------------------------

b_values = np.linspace(0.0, 1.05, 500)
alpha_values = np.linspace(0.0, 2.5, 500)
B, A = np.meshgrid(b_values, alpha_values)

# Feasibility: b < 1 and b/alpha < 1.
# For alpha=0, the second condition is false.
feasible = (B < 1.0) & (B < A)

fig, ax = plt.subplots(figsize=(8.5, 6.2))

ax.contourf(
    B, A, feasible.astype(float),
    levels=[-0.5, 0.5, 1.5],
    alpha=0.24
)

# Boundary curves
ax.plot(b_values, b_values, linestyle="--",
        linewidth=1.8, label=r"$\alpha=b$")
ax.axvline(1.0, linestyle=":", linewidth=1.8,
           label=r"$b=1$")

# Baseline point and conservative perturbed point
ax.scatter(
    [b0], [alpha0], marker="o", s=85,
    label="Baseline construction", zorder=5
)
ax.scatter(
    [b_upper], [alpha_min], marker="X", s=100,
    label="Perturbed conservative bound", zorder=6
)

ax.annotate(
    f"baseline ({b0:.3f}, {alpha0:.2f})",
    (b0, alpha0), xytext=(12, -20),
    textcoords="offset points"
)
ax.annotate(
    f"perturbed ({b_upper:.3f}, {alpha_min:.3f})",
    (b_upper, alpha_min), xytext=(12, 10),
    textcoords="offset points"
)

ax.set_xlabel(r"$b=\|B\|_2$")
ax.set_ylabel(r"$\alpha=\rho/\delta$")
ax.set_title(
    "Action-separation feasible region\n"
    r"$b<1,\quad b<\alpha$; third condition: $\mu>1$"
)
ax.set_xlim(0, 1.05)
ax.set_ylim(0, 2.5)
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(OUT / "action_separation_feasible_region.png",
            dpi=240, bbox_inches="tight")
fig.savefig(OUT / "action_separation_feasible_region.pdf",
            bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------
# Print auditable result
# ------------------------------------------------------------

print("\nPATH 3 — ACTION-SEPARATION CERTIFICATE")
print("=" * 58)
print(f"b upper bound                         = {b_upper:.10f}")
print(f"alpha lower bound                    = {alpha_min:.10f}")
print(f"mu local lower bound                 = {mu_local_lower:.10f}")
print()
print(f"Correct center action upper           = {correct_center_upper:.10f}")
print(f"Correct external action upper         = {correct_external_upper:.10f}")
print(f"Wrong center-source action lower      = {wrong_center_source_lower:.10f}")
print(f"Wrong external-to-center action lower = {wrong_external_center_lower:.10f}")
print(f"Wrong external-to-external lower      = {wrong_external_other_lower:.10f}")
print()
for name, passed in all_checks.items():
    print(f"{name:62s}: {'PASS' if passed else 'FAIL'}")

print("\nALL CHECKS:", "PASS" if all(all_checks.values()) else "FAIL")
print("Output directory:", OUT)
print("Feasible-region figure:",
      OUT / "action_separation_feasible_region.png")
print("Certificate:",
      OUT / "local_perturbation_certificate.json")

#!/usr/bin/env python3
"""Exact rational interval certificate for arXiv:2612.26515v1, Proposition III.10.

No third-party packages are required. All proof-relevant interval endpoints
and operations use fractions.Fraction. Square-root endpoints are generated
with integer arithmetic and verified by exact squaring.
"""
from __future__ import annotations
from decimal import Decimal, getcontext
from fractions import Fraction as F
from itertools import product
from math import isqrt
import json
from pathlib import Path

getcontext().prec = 40
SQRT_SCALE = 10**15
KAPPA_SUBDIVISIONS = 40
SQRT_CHECK_COUNT = 0


def qstr(x: F) -> dict:
    return {
        "numerator": str(x.numerator),
        "denominator": str(x.denominator),
        "decimal": format(Decimal(x.numerator) / Decimal(x.denominator), ".18f"),
    }


def qsqrt_floor(x: F, scale: int = SQRT_SCALE) -> F:
    global SQRT_CHECK_COUNT
    if x < 0:
        raise ValueError("negative rational square-root input")
    n = (x.numerator * scale * scale) // x.denominator
    a = F(isqrt(n), scale)
    assert a * a <= x
    SQRT_CHECK_COUNT += 1
    return a


def qsqrt_ceil(x: F, scale: int = SQRT_SCALE) -> F:
    global SQRT_CHECK_COUNT
    if x < 0:
        raise ValueError("negative rational square-root input")
    a = qsqrt_floor(x, scale)
    if a * a == x:
        return a
    b = a + F(1, scale)
    assert x <= b * b
    SQRT_CHECK_COUNT += 1
    return b


class RI:
    """Closed rational interval with outward exact arithmetic."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = F(lo)
        self.hi = F(hi if hi is not None else lo)
        if self.lo > self.hi:
            raise ValueError("invalid interval")

    def __add__(self, other):
        other = ri(other)
        return RI(self.lo + other.lo, self.hi + other.hi)
    __radd__ = __add__

    def __neg__(self):
        return RI(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-ri(other))

    def __rsub__(self, other):
        return ri(other) + (-self)

    def __mul__(self, other):
        other = ri(other)
        vals = (self.lo * other.lo, self.lo * other.hi,
                self.hi * other.lo, self.hi * other.hi)
        return RI(min(vals), max(vals))
    __rmul__ = __mul__

    def __truediv__(self, other):
        other = ri(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("interval divisor contains zero")
        return self * RI(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return ri(other) / self

    def square(self):
        if self.lo >= 0:
            return RI(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return RI(self.hi * self.hi, self.lo * self.lo)
        return RI(F(0), max(self.lo * self.lo, self.hi * self.hi))

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("square root interval has negative lower endpoint")
        return RI(qsqrt_floor(self.lo), qsqrt_ceil(self.hi))

    def to_json(self):
        return {"lower": qstr(self.lo), "upper": qstr(self.hi)}


def ri(x):
    return x if isinstance(x, RI) else RI(x)


# Exact Sturm sequence; polynomial coefficients are stored in ascending order.
def trim_poly(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_derivative(p):
    return trim_poly([F(i) * p[i] for i in range(1, len(p))] or [F(0)])


def poly_remainder(a, b):
    a, b = trim_poly(a), trim_poly(b)
    if len(b) == 1 and b[0] == 0:
        raise ZeroDivisionError("zero polynomial in Sturm sequence")
    while len(a) >= len(b) and not (len(a) == 1 and a[0] == 0):
        coeff = a[-1] / b[-1]
        shift = len(a) - len(b)
        for j in range(len(b)):
            a[j + shift] -= coeff * b[j]
        a = trim_poly(a)
    return trim_poly(a)


def make_sturm_sequence(p):
    seq = [trim_poly(p), poly_derivative(p)]
    while True:
        rem = poly_remainder(seq[-2], seq[-1])
        if len(rem) == 1 and rem[0] == 0:
            break
        seq.append(trim_poly([-z for z in rem]))
    return seq


def poly_eval(p, x):
    out = F(0)
    for coeff in reversed(p):
        out = out * x + coeff
    return out


def sign(x):
    return (x > 0) - (x < 0)


def sturm_variations(seq, x):
    signs = [sign(poly_eval(poly, x)) for poly in seq]
    signs = [s for s in signs if s != 0]
    return sum(signs[i] != signs[i + 1] for i in range(len(signs) - 1))


def beta_interval(lam: RI) -> RI:
    # beta(lambda) = 1 - 1/(2 sqrt(lambda)), increasing for lambda > 0.
    return RI(1) - RI(F(1, 2)) / lam.sqrt()


def norm_lower(x: RI, y: RI) -> F:
    return qsqrt_floor(x.square().lo + y.square().lo)


def interval_grid(lo: F, hi: F, n: int, k: int) -> RI:
    return RI(lo + (hi - lo) * F(k, n),
              lo + (hi - lo) * F(k + 1, n))


def main():
    global SQRT_CHECK_COUNT

    # H0 characteristic polynomial from arXiv v1, Proposition III.10.
    p = [F(-1689, 500), F(871, 100), F(-6), F(1)]
    sturm = make_sturm_sequence(p)
    root_boxes = [
        (F(6395, 10000), F(6397, 10000)),
        (F(13010, 10000), F(13012, 10000)),
        (F(4059, 1000), F(4060, 1000)),
    ]
    sturm_rows = []
    for lo, hi in root_boxes:
        vlo, vhi = sturm_variations(sturm, lo), sturm_variations(sturm, hi)
        assert vlo - vhi == 1
        sturm_rows.append({
            "interval": [qstr(lo), qstr(hi)],
            "endpoint_variations": [vlo, vhi],
            "roots_isolated": vlo - vhi,
        })
    assert sum(row["roots_isolated"] for row in sturm_rows) == 3

    # Weyl enclosures stated in Proposition III.10.
    lam1 = RI(F(6295, 10000), F(6497, 10000))
    lam2 = RI(F(1291, 1000), F(1312, 1000))
    lam3 = RI(F(4049, 1000), F(4071, 1000))
    beta2, beta3 = beta_interval(lam2), beta_interval(lam3)
    b_upper = beta3.hi

    # r0=sqrt(1.52); enclose both endpoints of [r0-.01,r0+.01].
    r0 = RI(F(38, 25)).sqrt()
    r = RI(r0.lo - F(1, 100), r0.hi + F(1, 100))
    delta = RI(F(9, 1000), F(11, 1000))
    rho = RI(F(95, 1000), F(97, 1000))
    sqrt3 = RI(3).sqrt()

    # Coordinates in the active (v2,v3) eigenspace.
    # Index 0 is the central region/action; indices 1,2,3 are w1,w2,w3.
    W = [
        (RI(0), RI(0)),
        (RI(0), RI(1)),
        (sqrt3 * RI(F(1, 2)), RI(F(-1, 2))),
        (-sqrt3 * RI(F(1, 2)), RI(F(-1, 2))),
    ]
    radii = [rho, delta, delta, delta]
    assert rho.lo > delta.hi

    # mu_C = rho - ||B|| max(rho,delta); here rho>delta.
    mu_c_lower = rho.lo * (1 - b_upper)

    # Enumerate all 48 (source, applied action, target region) triples.
    mu_g_rows = []
    for i, j, k in product(range(4), repeat=3):
        if i == j:
            continue
        dw2, dw3 = W[j][0] - W[i][0], W[j][1] - W[i][1]
        # Factor common r to avoid artificial interval dependency.
        vx = r * (beta2 * dw2 - W[k][0])
        vy = r * (beta3 * dw3 - W[k][1])
        distance_lower = norm_lower(vx, vy)
        lower = distance_lower - b_upper * radii[i].hi - radii[k].hi
        mu_g_rows.append({"i": i, "j": j, "k": k, "lower": lower})
    assert len(mu_g_rows) == 48
    mu_g_rows.sort(key=lambda row: row["lower"])
    mu_g_lower = mu_g_rows[0]["lower"]

    # Enumerate all 12 ordered wrong-action pairs for kappa_H.
    # Subdivide the two eigenvalue intervals into rational boxes. The common
    # r and r^2 factors are kept factored throughout the interval calculation.
    kappa_rows = []
    n = KAPPA_SUBDIVISIONS
    for i, j in product(range(4), repeat=2):
        if i == j:
            continue
        wi2, wi3 = W[i]
        wj2, wj3 = W[j]
        dw2, dw3 = wj2 - wi2, wj3 - wi3
        pair_lower = None

        for a in range(n):
            l2_box = interval_grid(lam2.lo, lam2.hi, n, a)
            beta2_box = beta_interval(l2_box)
            for c in range(n):
                l3_box = interval_grid(lam3.lo, lam3.hi, n, c)
                beta3_box = beta_interval(l3_box)

                # (||q_j||^2-||q_i||^2 + d_ij^T H d_ij)/r^2.
                term2 = beta2_box.square() * (
                    (wj2.square() - wi2.square()) + l2_box * dw2.square()
                )
                term3 = beta3_box.square() * (
                    (wj3.square() - wi3.square()) + l3_box * dw3.square()
                )
                positive_factor = term2 + term3
                assert positive_factor.lo > 0
                positive_lower = r.lo * r.lo * positive_factor.lo

                # ||B^T H d_ij||/r, where d_ij=q_j-q_i.
                z2 = l2_box * beta2_box.square() * dw2
                z3 = l3_box * beta3_box.square() * dw3
                z_norm_upper = RI(z2.square().hi + z3.square().hi).sqrt().hi
                penalty_upper = 2 * radii[i].hi * r.hi * z_norm_upper
                box_lower = positive_lower - penalty_upper
                if pair_lower is None or box_lower < pair_lower:
                    pair_lower = box_lower

        kappa_rows.append({"i": i, "j": j, "lower": pair_lower})

    assert len(kappa_rows) == 12
    kappa_rows.sort(key=lambda row: row["lower"])
    kappa_h_lower = kappa_rows[0]["lower"]

    # Pairwise disjointness over the complete parameter box.
    center_external_gap = r.lo - delta.hi - rho.hi
    external_external_gap = r.lo * sqrt3.lo - 2 * delta.hi
    assert center_external_gap > 0
    assert external_external_gap > 0

    # Conservative values printed in arXiv v1, Proposition III.10.
    published = {
        "mu_C": F(23541, 1_000_000),
        "mu_G": F(219066264, 1_000_000_000),
        "kappa_H": F(7131016350, 10_000_000_000),
    }
    assert mu_c_lower >= published["mu_C"]
    assert mu_g_lower >= published["mu_G"]
    assert kappa_h_lower >= published["kappa_H"]
    assert b_upper < F(75220, 100000)

    eta_lower = min(mu_c_lower, mu_g_lower)
    assert eta_lower > F(235, 10000)

    # Rational tail verification. For x>=4.7 the factor
    # (x+x^-1) exp(-x^2/2) is decreasing. Use sqrt(2/pi)<4/5 and
    # exp(11.045)>62000, the latter from a positive Taylor sum to degree 49.
    exp_arg = F(11045, 1000)
    term, exp_partial = F(1), F(1)
    for m in range(1, 50):
        term *= exp_arg / m
        exp_partial += term
    assert exp_partial > 62000
    tail_upper = F(4, 5) * (F(47, 10) + F(10, 47)) / 62000
    assert tail_upper < F(656, 10_000_000)
    assert 100 * tail_upper < F(656, 100_000)

    def row_json(row, keys):
        out = {key: row[key] for key in keys}
        out["certified_lower_bound"] = qstr(row["lower"])
        return out

    result = {
        "title": "Exact rational interval certificate for Proposition III.10",
        "reference": "arXiv:2612.26515v1",
        "parameter_box": {
            "spectral_norm_H_minus_H0": "0.01",
            "r0": "sqrt(1.52)",
            "r": ["sqrt(1.52)-0.01", "sqrt(1.52)+0.01"],
            "delta": ["0.009", "0.011"],
            "rho": ["0.095", "0.097"],
        },
        "H0_characteristic_polynomial": "x^3 - 6*x^2 + (871/100)*x - 1689/500",
        "sturm_sequence_coefficients_ascending": [
            [qstr(c) for c in poly] for poly in sturm
        ],
        "sturm_root_isolation": sturm_rows,
        "weyl_eigenvalue_enclosures": {
            "lambda_1": lam1.to_json(),
            "lambda_2": lam2.to_json(),
            "lambda_3": lam3.to_json(),
        },
        "spectral_factor_enclosures": {
            "beta_2": beta2.to_json(),
            "beta_3": beta3.to_json(),
            "operator_norm_B_upper": qstr(b_upper),
        },
        "square_root_endpoint_checks": {
            "method": "integer square-root floor/ceiling with exact Fraction squaring",
            "checked_endpoint_count": SQRT_CHECK_COUNT,
            "scale": SQRT_SCALE,
        },
        "region_disjointness": {
            "r_minus_delta_minus_rho_lower": qstr(center_external_gap),
            "r_sqrt3_minus_2delta_lower": qstr(external_external_gap),
            "all_strict_checks_pass": True,
        },
        "mu_C": {
            "computed_rational_lower_bound": qstr(mu_c_lower),
            "paper_conservative_lower_bound": qstr(published["mu_C"]),
        },
        "mu_G": {
            "enumerated_triple_count": len(mu_g_rows),
            "worst_triples": [
                row_json(row, ["i", "j", "k"])
                for row in mu_g_rows if row["lower"] == mu_g_lower
            ],
            "minimum_computed_rational_lower_bound": qstr(mu_g_lower),
            "paper_conservative_lower_bound": qstr(published["mu_G"]),
            "all_48_triples": [
                row_json(row, ["i", "j", "k"]) for row in mu_g_rows
            ],
        },
        "kappa_H": {
            "enumerated_ordered_pair_count": len(kappa_rows),
            "spectral_interval_subdivisions_per_eigenvalue": n,
            "worst_pairs": [
                row_json(row, ["i", "j"])
                for row in kappa_rows if row["lower"] == kappa_h_lower
            ],
            "minimum_computed_rational_lower_bound": qstr(kappa_h_lower),
            "paper_conservative_lower_bound": qstr(published["kappa_H"]),
            "all_12_ordered_pairs": [
                row_json(row, ["i", "j"]) for row in kappa_rows
            ],
        },
        "eta_lower_bound": qstr(eta_lower),
        "gaussian_tail": {
            "sigma_y": "0.005",
            "horizon_T": 100,
            "eta_over_sigma_lower": "> 4.7",
            "exp_11_045_taylor_partial_sum_through_degree_49": qstr(exp_partial),
            "tail_rational_upper_bound": qstr(tail_upper),
            "tail_decimal_upper_bound": format(
                Decimal(tail_upper.numerator) / Decimal(tail_upper.denominator),
                ".18f"
            ),
            "T_times_tail_rational_upper_bound": qstr(100 * tail_upper),
            "strict_paper_bounds_verified": True,
        },
        "paper_conservative_bounds_verified": True,
        "arithmetic": "All proof-relevant operations use exact rational interval arithmetic.",
    }

    out = Path("results/proposition_III_10_interval_certificate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("PASS: exact rational certificate generated")
    print(f"JSON: {out}")
    print("Sturm endpoint variations:", [r["endpoint_variations"] for r in sturm_rows])
    print("||B|| upper:", float(b_upper))
    print("mu_C lower:", float(mu_c_lower))
    print("mu_G lower:", float(mu_g_lower),
          "worst:", [(r["i"], r["j"], r["k"]) for r in mu_g_rows
                     if r["lower"] == mu_g_lower])
    print("kappa_H lower:", float(kappa_h_lower),
          "worst:", [(r["i"], r["j"]) for r in kappa_rows
                     if r["lower"] == kappa_h_lower])
    print("eta lower:", float(eta_lower))
    print("Gaussian tail upper:", float(tail_upper))
    print("Square-root endpoint checks:", SQRT_CHECK_COUNT)


if __name__ == "__main__":
    main()

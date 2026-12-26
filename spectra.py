"""
spectra.py - processing and interpretation helpers for UV-Vis, IR and NMR.

Baseline correction, peak picking, Beer-Lambert work with its linearity
limits, IR functional-group assignment, and the NMR arithmetic that turns a
spectrum into a structure: index of hydrogen deficiency, integral
normalisation, coupling constants, and first-order multiplet prediction.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------
# Shared processing
# ----------------------------------------------------------------------------


def baseline_polynomial(x, y, order: int = 3, n_iter: int = 20) -> np.ndarray:
    """Iterative polynomial baseline: fit, clip points above the fit, refit.

    Clipping rather than reweighting keeps absorption bands out of the
    baseline. Works for IR and UV-Vis, where the baseline is smooth.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    work = y.copy()
    for _ in range(n_iter):
        coef = np.polyfit(x, work, order)
        fit = np.polyval(coef, x)
        work = np.minimum(work, fit)
    return np.polyval(np.polyfit(x, work, order), x)


def smooth(y, window: int = 9, order: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing, which preserves peak height and width.

    A moving average does not: it lowers and widens every band, which changes
    both the peak position reported and any width used for quantitation.
    """
    from scipy.signal import savgol_filter
    window = window if window % 2 else window + 1
    return savgol_filter(np.asarray(y, float), window, order)


def pick_peaks(x, y, threshold: float, min_separation: int = 3
               ) -> list[tuple[float, float]]:
    """Local maxima above a threshold, thinned to one per separation window."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cand = []
    for i in range(1, len(y) - 1):
        if y[i] >= y[i - 1] and y[i] > y[i + 1] and y[i] >= threshold:
            cand.append(i)
    kept: list[int] = []
    for i in sorted(cand, key=lambda j: -y[j]):
        if all(abs(i - j) >= min_separation for j in kept):
            kept.append(i)
    kept.sort()
    return [(float(x[i]), float(y[i])) for i in kept]


# ----------------------------------------------------------------------------
# UV-Vis and Beer-Lambert
# ----------------------------------------------------------------------------

def molar_absorptivity(absorbance: float, concentration_M: float,
                       path_cm: float = 1.0) -> float:
    """epsilon = A / (c l), in M^-1 cm^-1."""
    return absorbance / (concentration_M * path_cm)


def concentration_from_absorbance(absorbance: float, epsilon: float,
                                  path_cm: float = 1.0) -> float:
    return absorbance / (epsilon * path_cm)


@dataclass
class BeerLambert:
    slope: float
    intercept: float
    r2: float
    linear_to: float          # highest absorbance still on the line
    n_points_used: int
    n_points_total: int

    def concentration(self, absorbance: float) -> float:
        return (absorbance - self.intercept) / self.slope

    def __str__(self) -> str:
        s = (f"A = {self.slope:.4g} c {self.intercept:+.4g}, "
             f"r2 = {self.r2:.5f}")
        if self.n_points_used < self.n_points_total:
            s += (f"\nlinear only to A = {self.linear_to:.3f}; "
                  f"{self.n_points_total - self.n_points_used} high point(s) "
                  "excluded")
        return s


def beer_lambert_range(concentration, absorbance, max_deviation_pct: float = 2.0
                       ) -> BeerLambert:
    """Fit the calibration and find where it stops being linear.

    Beer's law fails at high absorbance: stray light, polychromatic source
    bandwidth and solute association all bend the curve toward the
    concentration axis. Points are dropped from the top until every remaining
    point is within `max_deviation_pct` of the line, and the highest
    absorbance still on the line is reported.
    """
    c = np.asarray(concentration, float)
    a = np.asarray(absorbance, float)
    order = np.argsort(c)
    c, a = c[order], a[order]
    total = len(c)

    n = total
    while n >= 3:
        res = stats.linregress(c[:n], a[:n])
        pred = res.slope * c[:n] + res.intercept
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = np.where(a[:n] != 0, 100.0 * np.abs(a[:n] - pred) / a[:n], 0.0)
        if np.nanmax(dev) <= max_deviation_pct:
            break
        n -= 1

    res = stats.linregress(c[:n], a[:n])
    return BeerLambert(slope=float(res.slope), intercept=float(res.intercept),
                       r2=float(res.rvalue ** 2), linear_to=float(a[n - 1]),
                       n_points_used=int(n), n_points_total=int(total))


# ----------------------------------------------------------------------------
# Infrared
# ----------------------------------------------------------------------------

# Characteristic absorption regions, cm^-1. Deliberately broad: a band at
# 1700 cm^-1 is a carbonyl, and which carbonyl is settled by the rest of the
# spectrum, not by a lookup table.
IR_BANDS = [
    ((3600, 3200), "O-H stretch, broad if hydrogen bonded"),
    ((3500, 3300), "N-H stretch; two bands for a primary amine, one for secondary"),
    ((3300, 3270), "terminal alkyne C-H stretch"),
    ((3100, 3000), "aromatic or alkene C-H stretch"),
    ((3000, 2850), "aliphatic C-H stretch"),
    ((2830, 2695), "aldehyde C-H, the characteristic doublet"),
    ((2260, 2210), "nitrile C#N stretch"),
    ((2260, 2100), "alkyne C#C stretch, weak if near-symmetric"),
    ((1760, 1735), "ester C=O stretch"),
    ((1740, 1720), "aldehyde C=O stretch"),
    ((1730, 1700), "carboxylic acid C=O stretch"),
    ((1720, 1680), "ketone C=O stretch; conjugation lowers it"),
    ((1690, 1630), "amide C=O stretch, the amide I band"),
    ((1680, 1620), "alkene C=C stretch"),
    ((1600, 1450), "aromatic ring C=C stretch, usually several bands"),
    ((1600, 1550), "amide N-H bend, the amide II band"),
    ((1560, 1515), "aromatic nitro asymmetric stretch"),
    ((1370, 1335), "aromatic nitro symmetric stretch"),
    ((1300, 1000), "C-O stretch"),
    ((1250, 1020), "C-N stretch"),
    ((900, 675), "aromatic C-H out-of-plane bend; the pattern gives the "
                 "substitution"),
]


def assign_ir(wavenumbers) -> list[tuple[float, list[str]]]:
    """Candidate assignments for each band. Plural by design."""
    out = []
    for w in wavenumbers:
        hits = [label for (hi, lo), label in IR_BANDS if lo <= w <= hi]
        out.append((float(w), hits or ["no characteristic assignment; "
                                       "fingerprint region"]))
    return out


def carbonyl_shift(base: float = 1715.0, conjugated: bool = False,
                   ring_size: int | None = None,
                   hydrogen_bonded: bool = False) -> float:
    """Predict a carbonyl stretch from the standard increments.

    Conjugation lowers it by about 30 cm^-1 by delocalising the pi system.
    Ring strain raises it: a cyclopentanone sits near 1745 and a cyclobutanone
    near 1780, because the smaller C-C-C angle increases the s character and
    stiffens the bond.
    """
    v = base
    if conjugated:
        v -= 30.0
    if ring_size == 6:
        v += 0.0
    elif ring_size == 5:
        v += 30.0
    elif ring_size == 4:
        v += 65.0
    elif ring_size == 3:
        v += 100.0
    if hydrogen_bonded:
        v -= 20.0
    return v


# ----------------------------------------------------------------------------
# NMR
# ----------------------------------------------------------------------------

def index_of_hydrogen_deficiency(c: int, h: int, n: int = 0, x: int = 0) -> float:
    """IHD = C - H/2 - X/2 + N/2 + 1.

    Rings and pi bonds together. The first number to compute from a molecular
    formula, because it bounds what the spectra can possibly be showing: an
    IHD of 4 with aromatic signals is a benzene ring and nothing else left over.
    """
    return c - h / 2.0 - x / 2.0 + n / 2.0 + 1.0


def normalise_integrals(integrals, total_h: int) -> list[float]:
    """Scale raw integral values to a known proton count."""
    a = np.asarray(integrals, float)
    return list(a * total_h / a.sum())


def integrals_to_protons(integrals, total_h: int) -> list[int]:
    """Round normalised integrals to whole protons, preserving the total.

    Rounding each value independently does not generally sum to the right
    number. The largest fractional remainders are given the leftover protons.
    """
    scaled = np.asarray(normalise_integrals(integrals, total_h), float)
    floor = np.floor(scaled).astype(int)
    short = total_h - int(floor.sum())
    if short > 0:
        order = np.argsort(-(scaled - floor))
        for i in order[:short]:
            floor[i] += 1
    return [int(v) for v in floor]


def coupling_constant(peak_positions_ppm, spectrometer_mhz: float) -> list[float]:
    """J in Hz from line positions in ppm: J = delta_ppm * MHz.

    A coupling constant is a field-independent molecular property. If two
    multiplets do not share a J value, they are not coupled to each other,
    whatever their chemical shifts suggest.
    """
    p = np.asarray(peak_positions_ppm, float)
    return [float(abs(b - a) * spectrometer_mhz) for a, b in zip(p, p[1:])]


def multiplicity(n_neighbours: int) -> str:
    """n+1 rule."""
    names = {0: "singlet", 1: "doublet", 2: "triplet", 3: "quartet",
             4: "quintet", 5: "sextet", 6: "septet"}
    return names.get(n_neighbours, f"multiplet ({n_neighbours + 1} lines)")


def pascal_intensities(n_neighbours: int) -> list[int]:
    """Relative line intensities of a first-order multiplet."""
    row = [1]
    for _ in range(n_neighbours):
        row = [a + b for a, b in zip([0] + row, row + [0])]
    return row


def predict_multiplet(centre_ppm: float, j_hz: float, n_neighbours: int,
                      spectrometer_mhz: float) -> list[tuple[float, int]]:
    """Line positions in ppm and relative intensities for a first-order
    multiplet."""
    spacing = j_hz / spectrometer_mhz
    n_lines = n_neighbours + 1
    start = centre_ppm + spacing * (n_lines - 1) / 2.0
    ints = pascal_intensities(n_neighbours)
    return [(float(start - i * spacing), int(ints[i])) for i in range(n_lines)]


def is_first_order(delta_shift_ppm: float, j_hz: float,
                   spectrometer_mhz: float) -> tuple[bool, float]:
    """Check the delta-nu / J ratio that first-order analysis depends on.

    Below about 6, multiplets lean and the simple n+1 reading becomes wrong —
    a classic AA'BB' pattern misread as two clean doublets. Note the ratio
    improves with field strength, so the same sample can be second order at
    60 MHz and first order at 400.
    """
    delta_hz = delta_shift_ppm * spectrometer_mhz
    ratio = delta_hz / j_hz if j_hz else float("inf")
    return (ratio >= 6.0, float(ratio))


# Typical proton shift ranges, ppm.
H_SHIFTS = [
    ((0.7, 1.3), "alkyl CH3"),
    ((1.2, 1.6), "alkyl CH2"),
    ((1.4, 1.8), "alkyl CH"),
    ((2.0, 2.6), "alpha to a carbonyl"),
    ((2.2, 2.9), "benzylic"),
    ((2.2, 3.0), "amine N-CH"),
    ((3.3, 4.0), "ether or alcohol O-CH"),
    ((3.7, 4.8), "ester O-CH"),
    ((4.5, 6.5), "alkene"),
    ((6.5, 8.5), "aromatic"),
    ((8.0, 10.0), "aromatic nitrogen heterocycle, alpha position"),
    ((9.5, 10.5), "aldehyde"),
    ((10.0, 13.0), "carboxylic acid, often broad"),
]


def assign_proton_shift(ppm: float) -> list[str]:
    hits = [label for (lo, hi), label in H_SHIFTS if lo <= ppm <= hi]
    return hits or ["outside the common ranges"]

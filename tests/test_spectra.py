"""Checked against textbook values and against spectra built from known inputs."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import spectra as s


def test_ihd_of_known_molecules():
    assert s.index_of_hydrogen_deficiency(6, 6) == 4.0           # benzene
    assert s.index_of_hydrogen_deficiency(9, 8, x=0) == 6.0      # aspirin
    assert s.index_of_hydrogen_deficiency(6, 14) == 0.0          # hexane
    assert s.index_of_hydrogen_deficiency(8, 10, n=4) == 6.0     # caffeine
    assert s.index_of_hydrogen_deficiency(6, 5, x=1) == 4.0      # chlorobenzene


def test_pascal_triangle_rows():
    assert s.pascal_intensities(0) == [1]
    assert s.pascal_intensities(1) == [1, 1]
    assert s.pascal_intensities(3) == [1, 3, 3, 1]
    assert s.pascal_intensities(6) == [1, 6, 15, 20, 15, 6, 1]


def test_multiplicity_names():
    assert s.multiplicity(0) == "singlet"
    assert s.multiplicity(3) == "quartet"
    assert "multiplet" in s.multiplicity(9)


def test_coupling_constant_is_field_independent():
    # The same J, measured on two spectrometers, from ppm separations that
    # differ by the field ratio.
    j_400 = s.coupling_constant([7.250, 7.270], 400.0)[0]
    j_100 = s.coupling_constant([7.250, 7.330], 100.0)[0]
    assert abs(j_400 - 8.0) < 1e-9
    assert abs(j_100 - 8.0) < 1e-9


def test_predicted_multiplet_round_trips_to_the_same_j():
    lines = s.predict_multiplet(1.25, j_hz=7.2, n_neighbours=3,
                                spectrometer_mhz=400.0)
    positions = [p for p, _ in lines]
    js = s.coupling_constant(sorted(positions), 400.0)
    assert all(abs(j - 7.2) < 1e-6 for j in js)
    assert [i for _, i in lines] == [1, 3, 3, 1]
    assert abs(np.mean(positions) - 1.25) < 1e-9


def test_the_same_sample_is_second_order_at_low_field_and_first_order_at_high():
    # Two protons 0.12 ppm apart with J = 8 Hz.
    low, ratio_low = s.is_first_order(0.12, 8.0, 100.0)
    assert not low and ratio_low < 6        # 12 Hz / 8 Hz = 1.5
    high, ratio_high = s.is_first_order(0.12, 8.0, 600.0)
    assert high and ratio_high > 6          # 72 Hz / 8 Hz = 9.0


def test_integrals_sum_to_the_molecular_formula():
    for raw, total in ([[30.2, 20.1, 10.0, 10.3], 12],
                       [[1.0, 1.0, 1.0], 9],
                       [[55.0, 18.0, 27.0], 10]):
        protons = s.integrals_to_protons(raw, total)
        assert sum(protons) == total


def test_normalised_integrals_keep_their_ratios():
    norm = s.normalise_integrals([20.0, 10.0, 10.0], 8)
    assert abs(sum(norm) - 8.0) < 1e-9
    assert abs(norm[0] / norm[1] - 2.0) < 1e-9


def test_carbonyl_increments_match_the_textbook():
    assert abs(s.carbonyl_shift(ring_size=6) - 1715.0) < 1e-9   # cyclohexanone
    assert abs(s.carbonyl_shift(ring_size=5) - 1745.0) < 1e-9   # cyclopentanone
    assert abs(s.carbonyl_shift(ring_size=4) - 1780.0) < 1e-9   # cyclobutanone
    assert s.carbonyl_shift(conjugated=True) < s.carbonyl_shift()


def test_ir_assignment_returns_candidates_not_a_verdict():
    hits = dict(s.assign_ir([1715.0]))[1715.0]
    assert len(hits) >= 2          # ketone and acid both live there
    assert any("ketone" in h for h in hits)


def test_beer_lambert_round_trip():
    eps = s.molar_absorptivity(absorbance=0.62, concentration_M=4e-5)
    assert abs(s.concentration_from_absorbance(0.62, eps) - 4e-5) < 1e-12


def test_curvature_at_high_absorbance_is_detected_and_excluded():
    c = np.array([1, 2, 3, 4, 5, 6, 8, 10], float)
    a = 0.20 * c
    a[-2:] *= [0.93, 0.85]              # the top two roll off the line
    fit = s.beer_lambert_range(c, a)
    assert fit.n_points_used == 6
    assert abs(fit.slope - 0.20) < 1e-6
    assert fit.linear_to < 1.3


def test_a_fully_linear_calibration_keeps_every_point():
    c = np.linspace(1, 8, 8)
    fit = s.beer_lambert_range(c, 0.15 * c)
    assert fit.n_points_used == 8
    assert fit.r2 > 0.9999


def test_savitzky_golay_preserves_peak_height_better_than_a_moving_average():
    x = np.linspace(-5, 5, 401)
    peak = np.exp(-0.5 * (x / 0.25) ** 2)
    rng = np.random.default_rng(0)
    noisy = peak + rng.normal(0, 0.01, len(x))
    sg = s.smooth(noisy, window=21, order=2)
    box = np.convolve(noisy, np.ones(21) / 21, mode="same")
    assert abs(sg.max() - 1.0) < abs(box.max() - 1.0)


def test_baseline_removes_a_slope_without_eating_the_band():
    x = np.linspace(400, 4000, 1200)
    band = 0.8 * np.exp(-0.5 * ((x - 1715) / 20) ** 2)
    y = band + 0.3 + 1.2e-4 * x
    corrected = y - s.baseline_polynomial(x, y, order=2)
    assert abs(corrected.max() - 0.8) < 0.08
    off_band = corrected[(x < 1500) | (x > 1900)]
    assert abs(off_band.mean()) < 0.03


def test_peak_picking_finds_the_right_number_of_bands():
    x = np.linspace(400, 4000, 2000)
    y = np.zeros_like(x)
    for c in (1715.0, 2950.0, 3400.0):
        y += np.exp(-0.5 * ((x - c) / 25) ** 2)
    peaks = s.pick_peaks(x, y, threshold=0.5, min_separation=10)
    assert len(peaks) == 3
    found = sorted(p for p, _ in peaks)
    for got, want in zip(found, (1715.0, 2950.0, 3400.0)):
        assert abs(got - want) < 5.0


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)

# spectra-toolkit

Processing and interpretation helpers for UV-Vis, IR and NMR — the arithmetic
that turns a spectrum into a structure, and the checks that stop it turning
into the wrong one.

## Install

```
git clone https://github.com/dr-paulgikonda/spectra-toolkit
cd spectra-toolkit
pip install numpy scipy
```

```
python examples/elucidate.py
```

The example elucidates C₉H₁₀O₂ from IR, ¹H NMR and the molecular formula,
arrives at benzyl acetate, and then shows the isomer with the identical
formula, identical multiplicities and identical integral ratio that is
separated only by chemical shift.

## NMR

```python
s.index_of_hydrogen_deficiency(c=9, h=10)     # 5: rings + pi bonds
s.integrals_to_protons([52.1, 20.6, 31.3], total_h=10)   # [5, 2, 3]
s.coupling_constant([7.250, 7.270], spectrometer_mhz=400)  # 8.0 Hz
s.predict_multiplet(1.25, j_hz=7.2, n_neighbours=3, spectrometer_mhz=400)
s.is_first_order(delta_shift_ppm=0.12, j_hz=8.0, spectrometer_mhz=100)
```

**Integrals are rounded as a set, not one at a time.** Rounding each
independently does not generally sum to the molecular formula; the largest
fractional remainders take the leftover protons, so the total always comes out
right.

**`is_first_order` is the check people skip.** The n+1 rule holds only while
Δν/J is above about 6. Below that, multiplets lean and an AA′BB′ pattern reads
convincingly as two clean doublets. The ratio is field-dependent: the same two
protons 0.12 ppm apart with J = 8 Hz give a ratio of 1.5 at 100 MHz and 9.0 at
600 MHz. The same sample, a different answer.

A coupling constant is field-independent, which is what makes it useful: if
two multiplets do not share a J, they are not coupled to each other, whatever
their shifts suggest.

## Infrared

```python
s.assign_ir([1715.0])        # returns candidates, plural
s.carbonyl_shift(ring_size=4)                 # 1780, cyclobutanone
s.carbonyl_shift(conjugated=True)             # 1685
```

`assign_ir` returns **every** band that covers a wavenumber, and the regions
are deliberately broad. A band at 1715 cm⁻¹ is a carbonyl; which carbonyl is
settled by the rest of the spectrum, not by the narrowest entry in a lookup
table. Software that returns one confident assignment per band is the main way
IR gets misread.

`carbonyl_shift` applies the standard increments. Ring strain raises the
stretch — 1715 for cyclohexanone, 1745 for cyclopentanone, 1780 for
cyclobutanone — because the smaller C–C–C angle increases s character and
stiffens the bond. Conjugation lowers it by about 30 cm⁻¹.

## UV-Vis

```python
cal = s.beer_lambert_range(concentration, absorbance, max_deviation_pct=2.0)
cal.concentration(0.0152)
```

`beer_lambert_range` fits the calibration **and finds where it stops being
linear**, dropping points from the top until every remaining one is within
tolerance, then reporting the highest absorbance still on the line. Beer's law
fails above roughly 1.0–1.5 AU through stray light, source bandwidth and solute
association, and it fails by bending **toward** the concentration axis — so a
sample measured past the limit reads low, not high.

## Processing

- `baseline_polynomial` — iterative fit-and-clip, which keeps absorption bands
  out of the baseline instead of averaging them into it.
- `smooth` — Savitzky-Golay, which preserves peak height and width. A moving
  average lowers and widens every band, changing both the position reported and
  any width used for quantitation. There is a test asserting exactly this.
- `pick_peaks` — local maxima above a threshold, thinned to one per window.

## Tests

```
python tests/test_spectra.py
```

Fifteen tests against textbook values: IHD for benzene, aspirin, hexane,
caffeine and chlorobenzene; Pascal's triangle rows; the three cycloalkanone
carbonyl frequencies; a multiplet that round-trips to the J it was built from;
and a calibration whose two curved high points are correctly excluded.

## Scope

Interpretation aids, not a structure solver. Shift tables are typical ranges,
and substituent effects, solvent and concentration all move them. No instrument
file parsers — export two columns. No 2D NMR: COSY, HSQC and HMBC are where
real elucidation happens, and reading them needs the correlation matrix, not a
1D trace.

## Licence

MIT.

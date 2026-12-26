"""
Structure elucidation from a molecular formula and three spectra, worked the
way it is worked on paper: formula first, then what each spectrum rules out.

The unknown is a real compound. The script does not look it up; it narrows the
possibilities with the data and names the answer at the end.

    python examples/elucidate.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import spectra as s

FORMULA = {"C": 9, "H": 10, "O": 2}
SPECTROMETER = 400.0


def main() -> None:
    print("UNKNOWN: C9H10O2, colourless liquid, pleasant odour\n")

    # ---- 1. What the formula alone permits ---------------------------------
    ihd = s.index_of_hydrogen_deficiency(FORMULA["C"], FORMULA["H"])
    print(f"Index of hydrogen deficiency: {ihd:.0f}")
    print("  4 of those are a benzene ring if the aromatic signals confirm it,")
    print("  leaving 1 ring or pi bond, and two oxygens to place.\n")

    # ---- 2. Infrared --------------------------------------------------------
    print("INFRARED")
    bands = [3030.0, 2960.0, 1740.0, 1600.0, 1495.0, 1240.0, 1035.0, 745.0, 697.0]
    for w, hits in s.assign_ir(bands):
        print(f"  {w:6.0f} cm-1  {hits[0]}")
        for extra in hits[1:3]:
            print(f"{'':14s}or {extra}")

    print("\n  No band between 3200 and 3600: there is no O-H and no N-H, so")
    print("  neither oxygen is a free hydroxyl or a carboxylic acid.")
    print(f"  The carbonyl at 1740 is high. An unstrained ketone sits near "
          f"{s.carbonyl_shift(ring_size=6):.0f}")
    print(f"  and conjugation would lower it to "
          f"{s.carbonyl_shift(conjugated=True):.0f}. 1740 with a strong C-O")
    print("  stretch at 1240 is an ester, and an unconjugated one.")
    print("  Bands at 745 and 697 are the monosubstituted-benzene pair.\n")

    # ---- 3. Proton NMR ------------------------------------------------------
    print("PROTON NMR (400 MHz)")
    signals = [
        {"ppm": 7.30, "integral": 52.1, "neighbours": None, "note": "multiplet"},
        {"ppm": 5.10, "integral": 20.6, "neighbours": 0, "note": ""},
        {"ppm": 2.05, "integral": 31.3, "neighbours": 0, "note": ""},
    ]
    protons = s.integrals_to_protons([x["integral"] for x in signals],
                                     FORMULA["H"])
    print(f"  {'ppm':>6} {'raw':>7} {'H':>3}  {'multiplicity':<12} assignment")
    for sig, h in zip(signals, protons):
        mult = sig["note"] or s.multiplicity(sig["neighbours"])
        assign = s.assign_proton_shift(sig["ppm"])[0]
        print(f"  {sig['ppm']:6.2f} {sig['integral']:7.1f} {h:3d}  "
              f"{mult:<12} {assign}")
    print(f"  total {sum(protons)} H, matching C9H10O2\n")

    print("  Five aromatic protons confirms a monosubstituted ring, agreeing")
    print("  with the 745 and 697 cm-1 pair.")
    print("  Every signal is a singlet, so no two CH groups are adjacent.")
    print("  2 H at 5.10 is a CH2 bonded to an ester oxygen, far downfield of")
    print("  a plain benzylic CH2 near 2.6.")
    print("  3 H at 2.05 is a methyl next to a carbonyl and next to nothing"
          " else.\n")

    # ---- 4. Putting the fragments together ----------------------------------
    print("FRAGMENTS")
    for frag, mass in [("C6H5 phenyl", 77), ("CH2-O", 44),
                       ("C=O", 28), ("CH3", 15)]:
        print(f"  {frag:<16s} {mass:3d}")
    print(f"  {'total':<16s} {77 + 44 + 28 + 15:3d}  against C9H10O2 = 150\n")

    print("  The CH2 singlet must sit between the ring and the ester oxygen,")
    print("  because it couples to nothing and is strongly deshielded.")
    print("  The methyl singlet is on the far side of the carbonyl.\n")

    print("STRUCTURE: C6H5-CH2-O-C(=O)-CH3, benzyl acetate")
    print("  Consistent with the odour, and with every band and signal above.\n")

    # ---- 5. A check the data would have failed ------------------------------
    print("THE ALTERNATIVE THAT THE DATA RULES OUT")
    print("  Methyl 2-phenylacetate, C6H5-CH2-C(=O)-O-CH3, has the same")
    print("  formula and the same three singlets in the same ratio. It is")
    print("  separated by shift, not by multiplicity:")
    print("    benzyl acetate       CH2 at 5.10 (O-CH2), CH3 at 2.05 (CO-CH3)")
    print("    methyl phenylacetate CH2 at 3.60 (CO-CH2), CH3 at 3.70 (O-CH3)")
    print("  The observed CH2 at 5.10 can only be next to oxygen.\n")

    # ---- 6. First-order check -----------------------------------------------
    first, ratio = s.is_first_order(0.08, 7.5, SPECTROMETER)
    print("FIRST-ORDER CHECK on the aromatic multiplet")
    print(f"  closest pair 0.08 ppm apart, J = 7.5 Hz at {SPECTROMETER:.0f} MHz")
    print(f"  delta-nu / J = {ratio:.1f}  ->  "
          f"{'first order' if first else 'SECOND ORDER, do not read n+1'}")
    print("  The aromatic region is reported as a multiplet for exactly this")
    print("  reason; the five protons are not resolvable into clean couplings")
    print("  at this field.")

    # ---- 7. UV-Vis quantitation ---------------------------------------------
    print("\n\nUV-VIS - purity by quantitation at 258 nm")
    conc = np.array([2e-5, 4e-5, 6e-5, 8e-5, 1.0e-4, 1.4e-4, 2.0e-4])
    eps = 195.0
    absorb = eps * conc * 1.0
    absorb[-2:] *= [0.95, 0.88]           # stray light at high absorbance
    cal = s.beer_lambert_range(conc, absorb)
    print(f"  {cal}")
    print(f"  epsilon = {cal.slope:.0f} M-1 cm-1")
    unknown_a = 0.0152
    print(f"  sample A = {unknown_a:.4f} -> "
          f"{cal.concentration(unknown_a) * 1e6:.1f} uM")
    print("  Measure above the linear limit and the result reads low, because")
    print("  the curve bends toward the concentration axis, not away from it.")


if __name__ == "__main__":
    main()

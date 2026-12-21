"""Quick regression checks for resolver.py:  ../.venv/bin/python test_resolver.py"""
from pymatgen.core import Composition

from resolver import resolve

CASES = [  # (name, labels, expected level, expected formula or None)
    ("KNN ceramics", (), "exact", "K0.5Na0.5NbO3"),
    ("0.94BNT-0.06BT", (), "exact", "Na0.47Ba0.06Bi0.47TiO3"),
    ("BNT-6BT", (), "exact", "Na0.47Ba0.06Bi0.47TiO3"),
    ("BNBT6 ceramics", (), "exact", "Na0.47Ba0.06Bi0.47TiO3"),
    ("PMN-30PT single crystals", (), "exact", "PbMg0.2333Nb0.4667Ti0.3O3"),
    ("PMN-30 % PT", (), "exact", "PbMg0.2333Nb0.4667Ti0.3O3"),
    ("Bi0.5Na0.5TiO3(BNT", (), "exact", "Na0.5Bi0.5TiO3"),
    ("BiFeO3(BFO)", (), "exact", "BiFeO3"),
    ("(1-x)BaTiO3-xBiYO3(x = 0.3)", (), "exact", "Ba0.7Bi0.3Y0.3Ti0.7O3"),
    ("Ba(Zr0.2Ti0.8)O3−x(Ba0.7Ca0.3)TiO3(BZT-BCT)", ("x = 0.5",), "exact", "Ba0.85Ca0.15Zr0.1Ti0.9O3"),
    ("Sn doped BT ceramics", (), "doped_unquantified", "BaTiO3"),
    ("0.91Pb(Zn1/3Nb2/3)O3-0.09PbTiO3", (), "exact", "PbZn0.3033Nb0.6067Ti0.09O3"),
    ("BZT-50BCT", (), "exact", "Ba0.85Ca0.15Zr0.1Ti0.9O3"),
    ("PZT-5H", (), "family", None),
    ("KNN-based ceramics", (), "family", None),
    ("quartz", (), "exact", "SiO2"),
    ("PVDF", (), "polymer", None),
    ("R3c", (), "junk", None),
    ("Ba1-xCaxTiO3", ("x = 0.15",), "exact", "Ba0.85Ca0.15TiO3"),
    ("PZT 52/48", (), "exact", "PbZr0.52Ti0.48O3"),
    ("2.5 mol % Sm-doped Pb(Mg1/3Nb2/3)O3-30PbTiO3", (), "exact", None),
    ("KNLNTS", (), "family", None),
    ("Lead magnesium niobate-lead titanate(PMN-PT)single crystal", (), "family", None),
    ("0.7BF-0.3BT", (), "exact", "Ba0.3Bi0.7Fe0.7Ti0.3O3"),
    ("CBN-28", (), "unresolved", None),
    ("PMN-PT", (), "family", None),
]

fails = 0
for name, labels, lev, formula in CASES:
    r = resolve(name, labels)
    ok = r["level"] == lev
    if ok and formula:
        ok = Composition(r["formula"]).almost_equals(Composition(formula), atol=2e-3)
    fails += not ok
    print(f"{'OK ' if ok else 'BAD'} {name[:48]:50s} {r['level']:19s} {r['formula']:32s} sys={r['system']} {r['note'][:40]}")
print(f"\n{len(CASES) - fails}/{len(CASES)} passed")

EXTRA = [
    ("0.85BNT-0.10BKT-0.05BT with 2 mol % Li", (), "exact", "Bi0.475Na0.425K0.05Ba0.05Li0.02TiO3"),
    ("0.95 ( Na0.5K0.5 ) NbO3 - 0.05BaTiO3 + 2.0 mol % CuO + 0.5 mol % MnO2", (), "exact",
     "K0.475Na0.475Ba0.05Nb0.95Ti0.05Cu0.02Mn0.005O3.03"),
    ("0.25Bi ( Ni1 / 2Ti1 / 2 ) O3 - 0.75 Pb ( Zr1 / 2Ti1 / 2 ) O3", (), "exact",
     "Bi0.25Pb0.75Ni0.125Ti0.5Zr0.375O3"),
]
for name, labels, lev, formula in EXTRA:
    r = resolve(name, labels)
    ok = r["level"] == lev and Composition(r["formula"]).almost_equals(Composition(formula), atol=2e-3)
    print(f"{'OK ' if ok else 'BAD'} {name[:48]:50s} {r['level']:19s} {r['formula']}")

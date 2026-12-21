"""Rule-based resolution of compound names to explicit compositions.

resolve(name, labels) -> dict with keys
    level    : exact | doped_unquantified | family | ambiguous | polymer | junk | unresolved
    formula  : composition string (exact / doped_unquantified host), else ""
    system   : coarse system key, e.g. "BNT-BT", "KNN", "PZT"
    nominal  : True if a conventional default composition was assumed (KNN=50/50 ...)
    dopants  : list of dopant element symbols (quantified or not)
    tags     : morphology / processing words found in the name
    note     : short reason, useful for debugging and the LLM queue
"""
import re
import unicodedata
from functools import lru_cache

from pymatgen.core import Composition, Element

from acronyms import ACRONYMS, ADDITIVE_HINT, COMMON_NAMES, CONTEXT_RULES

ELEMENT_NAMES = {e.long_name.lower(): e.symbol for e in Element}

MORPH = [
    (r"single[- ]?crystals?", "crystal"), (r"crystals?", "crystal"),
    (r"thin[- ]?films?", "film"), (r"films?", "film"), (r"membranes?", "film"),
    (r"ceramics?", "ceramic"), (r"polycrystalline", "ceramic"), (r"bulk", "bulk"),
    (r"nano(?:particles?|fibers?|fibres?|wires?|rods?|sheets?|tubes?|crystals?|composites?)", "nano"),
    (r"powders?", "powder"), (r"composites?", "composite"), (r"fibers?|fibres?", "fiber"),
    (r"monolayers?", "2D"), (r"textured", "textured"), (r"unpoled", "unpoled"),
    (r"poled", "poled"), (r"(?:un|non-?)doped", "undoped"), (r"pure", "undoped"),
    (r"pristine|unmodified|virgin", "undoped"), (r"samples?|specimens?|materials?|systems?", None),
    (r"rhombohedral|tetragonal|orthorhombic|monoclinic|cubic", "phase_named"),
    (r"lead[- ]free", None), (r"the|a|an|with\s+BP", None),
]
DASHES = dict.fromkeys(map(ord, "−–—‐‑"), "-")


class Unresolved(Exception):
    pass


def preclean(name):
    s = unicodedata.normalize("NFKC", name or "").translate(DASHES)
    tags = set()
    for pat, tag in MORPH:
        rx = rf"(?<![A-Za-z])(?:{pat})(?![A-Za-z])"
        if re.search(rx, s, flags=re.I):
            if tag:
                tags.add(tag)
            s = re.sub(rx, " ", s, flags=re.I)
    if re.search(r"-?\s*based\b", s, flags=re.I):
        tags.add("based")
        s = re.sub(r"-?\s*based\b", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ,;:.-")
    # drop unmatched leading "(" / trailing "(" fragments
    if s.count("(") < s.count(")") and s.endswith(")"):
        s = s[:-1]
    return s, tags


VAR_RE = re.compile(r"\b([xyz])\s*=\s*(\d*\.?\d+)")


def parse_vars(text):
    return {k: float(v) for k, v in VAR_RE.findall(text or "")}


def safe_eval(expr, vars_):
    e = expr.replace(" ", "")
    e = re.sub(r"(\d)([xyz(])", r"\1*\2", e)
    for k, v in vars_.items():
        e = e.replace(k, f"({v})")
    e = e.replace("δ", "0")
    if not re.fullmatch(r"[0-9.+\-*/()]+", e):
        raise Unresolved(f"unknown variable in '{expr}'")
    return float(eval(e, {"__builtins__": {}}, {}))  # noqa: S307 - whitelisted chars only


def normalize_formula(tok, vars_):
    """Tokenize a formula, evaluating subscripts such as 1-x, 1/3, x/2."""
    if "," in tok:
        raise Unresolved("site-mixed notation (A,B)")
    out, i, n = [], 0, len(tok)
    while i < n:
        c = tok[i]
        if c.isupper():
            two = tok[i:i + 2]
            if len(two) == 2 and two[1].islower() and Element.is_valid_symbol(two):
                sym, i = two, i + 2
            elif Element.is_valid_symbol(c) and c not in "TD":  # pymatgen accepts T/D (H isotopes)
                sym, i = c, i + 1
            else:
                raise Unresolved(f"bad symbol at '{tok[i:]}'")
            out.append(sym)
        elif c in "()[]":
            out.append({"[": "(", "]": ")"}.get(c, c))
            i += 1
        else:
            raise Unresolved(f"unexpected '{c}'")
        # subscript expression
        j = i
        while j < n and (tok[j] in "0123456789.xyzδ/+" or
                         (tok[j] == "-" and j + 1 < n and tok[j + 1] in "0123456789.xyzδ")):
            j += 1
        sub = tok[i:j]
        if sub:
            val = safe_eval(sub, vars_)
            if val < 0:
                raise Unresolved("negative subscript")
            out.append(f"{val:.6g}")
        i = j
    return "".join(out)


def to_comp(tok, vars_):
    f = normalize_formula(tok, vars_)
    comp = Composition(f)
    if comp.num_atoms > 120:
        raise Unresolved("too many atoms")
    return comp


ALLCAPS_FORMULAS = {"BN", "KF", "KI", "NO", "CO", "HF", "BP", "UO2", "KOH", "CS2"}


def looks_like_acronym(t):
    """All-uppercase letter tokens (BFO, KNN, BNKT20) are acronyms, not formulas."""
    letters = re.sub(r"[^A-Za-z]", "", t)
    return bool(letters) and letters.isupper() and len(letters) >= 2 and t not in ALLCAPS_FORMULAS


SPECIAL = [
    (re.compile(r"^BNBT-?(\d+(?:\.\d+)?)$"), lambda m: f"{100-float(m[1]):g}BNT-{m[1]}BT"),
    (re.compile(r"^(?:BNKT|NKBT)-?(\d+(?:\.\d+)?)$"), lambda m: f"{100-float(m[1]):g}BNT-{m[1]}BKT"),
    (re.compile(r"^PZT\s*\(?(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\)?$"),
     lambda m: f"PbZr{float(m[1])/100:g}Ti{float(m[2])/100:g}O3"),
    (re.compile(r"^PLZT\s*\(?(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)\)?$"),
     lambda m: "Pb{a:g}La{x:g}Zr{z:g}Ti{t:g}O3".format(
         x=float(m[1]) / 100, a=1 - float(m[1]) / 100,
         z=(1 - float(m[1]) / 400) * float(m[2]) / 100,
         t=(1 - float(m[1]) / 400) * float(m[3]) / 100)),
]
PZT_GRADE = re.compile(r"^PZT-?(?:\d{1,2}[A-Z]?|[45][AHJ])$")


def resolve_token(tok, vars_, context):
    """Resolve one component (no solid-solution separators). Returns (comp|None, level, info)."""
    if tok in context:
        return Composition(context[tok]), "exact", {}
    if tok.lower() in COMMON_NAMES:
        tok = COMMON_NAMES[tok.lower()]
    if tok in ACRONYMS:
        v = ACRONYMS[tok]
        if isinstance(v, str):
            return Composition(v), "exact", {"nominal": tok != v}
        kind, desc = v
        if kind == "polymer":
            return None, "polymer", {"desc": desc}
        return None, kind, {"desc": desc}
    if looks_like_acronym(tok):
        return None, "unresolved", {"desc": "unknown acronym"}
    try:
        return to_comp(tok, vars_), "exact", {}
    except Unresolved as e:
        # (Ba,Ca)TiO3 or Ba1-xCaxTiO3 with x unknown: the chemical system is known
        if "site-mixed" in str(e) or "unknown variable" in str(e):
            return None, "family", {"desc": str(e)}
        return None, "unresolved", {"desc": str(e)}
    except Exception as e:  # pymatgen parse errors
        return None, "unresolved", {"desc": f"parse:{type(e).__name__}"}


def split_top(s):
    parts, buf, depth = [], "", 0
    for k, c in enumerate(s):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        if c == "-" and depth == 0 and buf:
            # separator only if the left part looks complete (anion / acronym / ')' end)
            if re.search(r"(O\d*(?:\.\d+)?|\)\d*|\]\d*|[A-Z]{2,}\d*|[NSF]\d*|%)$", buf) or not re.search(r"\d", buf):
                parts.append(buf)
                buf = ""
                continue
        buf += c
    parts.append(buf)
    return [p.strip() for p in parts if p.strip()]


COEF_RE = re.compile(r"^(\(1-[^()]+\)|\d*\.?\d+(?=(?:mol|wt|at)?\.?%?[A-Z(\[])|[xyz](?=[A-Z(\[]))?((?:mol|wt|at)?\.?%)?(.*)$")


def fmt_comp(comp):
    items = sorted(comp.items(), key=lambda kv: (kv[0].X if kv[0].X == kv[0].X else 99, kv[0].symbol))
    d = {el.symbol: round(a, 4) for el, a in items if round(a, 4) > 0}
    return "".join(f"{k}{v:g}" if v != 1 else k for k, v in d.items())


ADD_RE = re.compile(r"\+(\d*\.?\d+)((?:mol|wt|at)\.?)?%([A-Z][A-Za-z0-9()]*)")


def _resolve_core(s, vars_):
    """Handle trailing additives "+ 2.0 mol % CuO + 0.5 mol % MnO2", then the solid solution."""
    compact = re.sub(r"\s*%\s*", "%", s).replace(" ", "")
    adds = ADD_RE.findall(compact)
    if not adds:
        return _resolve_ss(s, vars_)
    host = _resolve_ss(ADD_RE.sub("", compact), vars_)
    if host["level"] != "exact":
        return host
    comp, wt = Composition(host["formula"]), False
    for amt, unit, tok in adds:
        cp, lev, _ = resolve_token(tok, vars_, {})
        if lev != "exact":
            return {**host, "level": "doped_unquantified", "note": f"additive {tok} not parsed"}
        wt |= unit.startswith("wt")
        comp += cp * (float(amt) / 100)
    note = "additives added as mol% per formula unit" + ("; wt% treated as mol%" if wt else "")
    return {**host, "formula": fmt_comp(comp), "note": note,
            "system": host["system"] + "+" + "+".join(t for _, _, t in adds)}


def _resolve_ss(s, vars_):
    for rx, fn in SPECIAL:
        m = rx.match(s)
        if m:
            s = fn(m)
            break
    if PZT_GRADE.match(s):
        return dict(level="family", system="PZT", note="commercial PZT grade")
    s = re.sub(r"\s*%\s*", "%", s).replace(" ", "")
    parts = split_top(s)
    parsed, wt_flag = [], False
    for p in parts:
        m = COEF_RE.match(p)
        coef_s, unit, tok = (m.group(1), m.group(2) or "", m.group(3)) if m else (None, "", p)
        if "wt" in unit:
            wt_flag = True
        parsed.append([coef_s, tok.strip("()") if tok.startswith("(") and tok.endswith(")") and tok.count("(") == 1 else tok])
    tokens = {t for _, t in parsed}
    context = {}
    for keys, mapping in CONTEXT_RULES:
        if keys <= tokens:
            context.update(mapping)
    system = "-".join(t for _, t in parsed)
    res, levels, nominal, descs = [], [], False, []
    for coef_s, tok in parsed:
        comp, lev, info = resolve_token(tok, vars_, context)
        nominal |= bool(info.get("nominal"))
        if info.get("desc"):
            descs.append(f"{tok}:{info['desc']}")
        levels.append(lev)
        res.append((coef_s, tok, comp, lev))
    note = "; ".join(descs)
    if all(l == "junk" for l in levels):
        return dict(level="junk", system=system, note=note)
    if len(res) == 1 and levels[0] == "polymer":
        return dict(level="polymer", system=system, note=note)
    for bad in ("unresolved", "ambiguous", "polymer", "junk"):
        if bad in levels:
            return dict(level="unresolved" if bad in ("polymer", "junk") else bad, system=system, note=note)
    if "family" in levels:
        return dict(level="family", system=system, note=note)
    # all components resolved -> coefficients
    main, add = [], []
    for coef_s, tok, comp, lev in res:
        is_additive = len(res) > 1 and (len(comp) == 1 or
                                        (tok in ADDITIVE_HINT and len(comp) <= 2))
        (add if is_additive else main).append((coef_s, tok, comp))
    if not main:
        return dict(level="unresolved", system=system, note="only additives")
    try:
        coefs = [None if c is None else safe_eval(c, vars_) for c, _, _ in main]
        acoefs = [None if c is None else safe_eval(c, vars_) for c, _, _ in add]
    except Unresolved as e:
        return dict(level="family", system=system, note=f"composition variable unknown ({e})")
    if any(a is None for a in acoefs):
        return dict(level="unresolved", system=system, note="additive amount missing")
    nums = [c for c in coefs + acoefs if c is not None]
    if any(c > 1.0001 for c in nums):  # percent notation (BNT-6BT, PMN-30PT)
        coefs = [None if c is None else c / 100 for c in coefs]
        acoefs = [c / 100 for c in acoefs]
    missing = [k for k, c in enumerate(coefs) if c is None]
    if len(main) == 1 and missing:
        coefs = [1.0]
    elif len(missing) == 1:
        coefs[missing[0]] = 1 - sum(c for c in coefs if c is not None)
    elif missing:
        return dict(level="family", system=system, note="solid-solution fractions not given")
    tot = sum(coefs)
    if any(c < 0 for c in coefs) or abs(tot - 1) > 0.1:
        return dict(level="unresolved", system=system, note=f"fractions sum to {tot:.3f}")
    comp = Composition({})
    for c, (_, _, cp) in zip(coefs, main):
        comp += cp * c
    for c, (_, _, cp) in zip(acoefs, add):
        comp += cp * c
    if wt_flag:
        note = (note + "; wt% amounts treated as mol%").strip("; ")
    return dict(level="exact", formula=fmt_comp(comp), system=system, nominal=nominal,
                note=("fractions sum %.3f" % tot) if abs(tot - 1) > 0.02 else note)


DOPED_RES = [
    re.compile(r"^(?:(?P<amt>\d*\.?\d+)(?P<unit>mol|wt|at)?\.?%)?(?P<dop>[A-Za-z0-9/+,()]+?)-?(?:co-?)?(?:doped|modified|substituted|added)(?P<host>.+)$", re.I),
    re.compile(r"^(?P<host>.+?)dopedwith(?:(?P<amt>\d*\.?\d+)(?:mol)?%)?(?P<dop>.+)$", re.I),
    re.compile(r"^(?P<dop>[A-Z][a-z]?\d?\+?):(?P<host>.+)$"),
    re.compile(r"^(?P<host>.+?):(?P<amt>\d*\.?\d+)(?P<dop>[A-Z][a-z]?)$"),
]


def dopant_elements(dop):
    d = dop.lower()
    els = [ELEMENT_NAMES[w] for w in re.findall(r"[a-z]+", d) if w in ELEMENT_NAMES]
    els += [m for m in re.findall(r"[A-Z][a-z]?", dop) if Element.is_valid_symbol(m) and m != "O"]
    return sorted(set(els))


@lru_cache(maxsize=None)
def resolve(name, labels=()):
    s, tags = preclean(name)
    vars_ = parse_vars(" ".join(labels))
    m = re.search(r"\(\s*([xyz])\s*=\s*(\d*\.?\d+)\s*\)\s*$", s)
    if m:
        vars_[m[1]] = float(m[2])
        s = s[:m.start()].strip()
    base = dict(level="unresolved", formula="", system="", nominal=False, dopants=[],
                tags=sorted(tags), note="")
    if not s:
        return {**base, "level": "junk", "note": "empty after cleaning"}
    if s.lower() in COMMON_NAMES:
        s = COMMON_NAMES[s.lower()]
    s = re.sub(r"\s+with\s+(?=\d)", " + ", s)  # "0.85BNT-0.10BKT-0.05BT with 2 mol % Li"
    if ORGANIC_RE.search(s):
        return {**base, "level": "polymer", "system": s, "note": "polymer / organic / non-oxide matrix"}
    # drop stray lower-case English words ("sintered KNN", "PZT thick")
    words = s.split()
    if len(words) > 1:
        keep_kw = re.compile(r".*(doped|modified|substituted|added|with).*")
        kept = [w for w in words if not re.fullmatch(r"[a-z][a-z\-]{2,}", w) or keep_kw.fullmatch(w)]
        if kept and len(kept) < len(words) and not re.search(r"[a-z]{4,}\(", s):
            s = " ".join(kept)
    # trailing "(ACRONYM)" -> try the explicit part, fall back to the acronym
    cands = [s]
    m = re.match(r"^(.+?)\s*\(([A-Z][A-Za-z0-9\-/]*)\)?$", s)
    if m and re.fullmatch(r"[A-Z0-9x\-/]+", m[2].replace("Sb", "SB")) and sum(ch.isupper() for ch in m[2]) >= 2:
        cands = [m[1].strip(), m[2]]
    elif re.search(r"[a-z]{4,}", s) and (m2 := re.search(r"\(([A-Z][A-Za-z0-9.\-/]+)\)?", s)):
        cands = [m2[1]]
    best = None
    for c in cands:
        r = resolve_doped(c, vars_)
        if best is None or RANK[r["level"]] < RANK[best["level"]]:
            best = r
        if best["level"] == "exact":
            break
    out = {**base, **best}
    if "based" in tags and out["level"] == "exact":
        out.update(level="family", note="'-based' (modified, composition not given)")
    out["tags"] = sorted(tags)
    return out


ORGANIC_RE = re.compile(
    r"VDF|TrFE|HFP|\bPLA\b|PLLA|epoxy|cement|PDMS|nylon|polyimide|polymer|cellulose|chitosan|"
    r"\bsilk\b|collagen|peptide|glycine|\bwood\b|\bbone\b|polyurea|polyamide|PVA\b|rubber", re.I)

RANK = {"exact": 0, "doped_unquantified": 1, "family": 2, "polymer": 3, "ambiguous": 4,
        "unresolved": 5, "junk": 6}


def resolve_doped(s, vars_):
    compact = s.replace(" ", "")
    for rx in DOPED_RES:
        m = rx.match(compact)
        if not m:
            continue
        host = _resolve_core(m["host"].strip("-"), vars_)
        dops = dopant_elements(m["dop"])
        if not dops:
            continue
        amt = m.groupdict().get("amt")
        unit = (m.groupdict().get("unit") or "").lower()
        if host["level"] == "exact" and amt and len(dops) == 1 and unit != "wt":
            comp = Composition(host["formula"]) + Composition({dops[0]: float(amt) / 100})
            return {**host, "formula": fmt_comp(comp), "dopants": dops,
                    "note": "dopant added as mol% per formula unit"}
        if host["level"] == "exact":
            return {**host, "level": "doped_unquantified", "dopants": dops}
        return {**host, "dopants": dops}
    return _resolve_core(compact, vars_)

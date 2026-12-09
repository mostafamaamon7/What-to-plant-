"""
Operations Research project  -  Streamlit app
==============================================
Real problem : allocating farm land to the three competing summer crops in Egypt
               (cotton, rice, maize) under a limited irrigation-water budget.
Methods used : exactly the course methods (no external solver):
               Lec 1-2  modelling an LP         Lec 3  types of solutions
               Lec 4-5  Simplex + special cases Lec 5-6 Big-M method
               Lec 6    Duality (primal -> dual rules)

Run:   pip install streamlit pandas altair
       streamlit run app2.py
"""

from fractions import Fraction as F

import altair as alt
import pandas as pd
import streamlit as st


# =============================================================================
#  ENGINE  (pure Python - Simplex / Big-M / Dual, written from the lectures)
# =============================================================================
def num(v):
    """Fraction -> '5/2' or '3'"""
    v = F(v)
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def to_frac(x):
    return F(x).limit_denominator(100000)


class BM:
    """a + b*M   (M = the Big-M constant). Only the Z row uses it."""

    def __init__(self, a=0, b=0):
        self.a, self.b = F(a), F(b)

    def __add__(self, o): return BM(self.a + o.a, self.b + o.b)
    def __sub__(self, o): return BM(self.a - o.a, self.b - o.b)
    def __mul__(self, k): return BM(self.a * k, self.b * k)
    def __truediv__(self, k): return BM(self.a / k, self.b / k)
    def key(self): return (self.b, self.a)              # M is bigger than any number
    def __lt__(self, o): return self.key() < o.key()
    def is_zero(self): return self.a == 0 and self.b == 0

    def __str__(self):
        if self.b == 0:
            return num(self.a)
        m = "M" if abs(self.b) == 1 else f"{num(abs(self.b))}M"
        if self.a == 0:
            return ("-" if self.b < 0 else "") + m
        return f"{num(self.a)}{'+' if self.b > 0 else '-'}{m}"


def cell(v):
    return str(v) if isinstance(v, BM) else num(v)


def lp_text(lp, name):
    """readable text of an LP dict"""
    def expr(coefs):
        out = ""
        for j, a in enumerate(coefs):
            if a == 0:
                continue
            mag = "" if abs(a) == 1 else num(abs(a))
            term = f"{mag}{name}{j + 1}"
            out += (("-" if a < 0 else "") + term) if not out else ((" - " if a < 0 else " + ") + term)
        return out or "0"

    lines = [f"{lp['kind'].capitalize()}  Z = {expr(lp['c'])}", "subject to"]
    for row, s, rhs in zip(lp["A"], lp["signs"], lp["b"]):
        lines.append(f"    {expr(row)} {s} {num(rhs)}")
    lines.append("    " + ",  ".join(f"{name}{j + 1} {s}" for j, s in enumerate(lp["vsign"])))
    return "\n".join(lines)


# ----------------------------------------------------------------- Lecture 6 --
def to_dual(p):
    """Primal -> Dual using the rules table of Lecture 6."""
    is_max = p["kind"] == "max"
    if is_max:
        row_to_var = {">=": "<=0", "<=": ">=0", "=": "urs"}
        var_to_row = {"<=0": "<=", ">=0": ">=", "urs": "="}
    else:
        row_to_var = {">=": ">=0", "<=": "<=0", "=": "urs"}
        var_to_row = {"<=0": ">=", ">=0": "<=", "urs": "="}
    return dict(
        kind="min" if is_max else "max",
        c=list(p["b"]),
        A=[list(col) for col in zip(*p["A"])],
        signs=[var_to_row[s] for s in p["vsign"]],
        b=list(p["c"]),
        vsign=[row_to_var[s] for s in p["signs"]],
    )


# ------------------------------------------------------- Lectures 4, 5 and 6 --
def build_standard_form(p):
    """RHS >= 0, split <=0 / urs variables, add slack (s), surplus (e), artificial (a)."""
    n = len(p["c"])
    notes, dec = [], []
    for j in range(n):
        if p["vsign"][j] == ">=0":
            dec.append((f"x{j + 1}", j, 1))
        elif p["vsign"][j] == "<=0":
            dec.append((f"x{j + 1}'", j, -1))
            notes.append(f"x{j + 1} <= 0  ->  substitute x{j + 1} = -x{j + 1}'")
        else:
            dec.append((f"x{j + 1}+", j, 1))
            dec.append((f"x{j + 1}-", j, -1))
            notes.append(f"x{j + 1} is unrestricted  ->  x{j + 1} = x{j + 1}+ - x{j + 1}-")

    cons = []
    for i, (row, s, rhs) in enumerate(zip(p["A"], p["signs"], p["b"])):
        row = list(row)
        if rhs < 0:
            row, rhs = [-a for a in row], -rhs
            s = {"<=": ">=", ">=": "<=", "=": "="}[s]
            notes.append(f"constraint {i + 1} had a negative right side -> multiplied by -1")
        cons.append((row, s, rhs))

    names = [d[0] for d in dec]
    kinds = ["dec"] * len(dec)
    body = [[row[d[1]] * d[2] for d in dec] for row, _, _ in cons]
    basis, cnt = [], {"s": 0, "e": 0, "a": 0}

    def add_col(prefix, kind):
        cnt[prefix] += 1
        names.append(f"{prefix}{cnt[prefix]}")
        kinds.append(kind)
        for r in body:
            r.append(F(0))
        return len(names) - 1

    for i, (_, s, _) in enumerate(cons):
        if s == "<=":
            k = add_col("s", "slack"); body[i][k] = F(1); basis.append(k)
        elif s == ">=":
            k = add_col("e", "surplus"); body[i][k] = F(-1)
            k = add_col("a", "art"); body[i][k] = F(1); basis.append(k)
        else:
            k = add_col("a", "art"); body[i][k] = F(1); basis.append(k)

    rows = [r + [cons[i][2]] for i, r in enumerate(body)]
    return dec, names, kinds, rows, basis, notes


def solve_simplex(p, _probe=False):
    """
    Simplex (all constraints <=) or Big-M method (some >= or =), tableau by tableau.
    Min Z is solved as Max(-Z).
    Returns dict(case, x, z, alt_x, tables, notes)
      case in: unique | multiple | multiple-unbounded | unbounded | infeasible | stopped
    """
    dec, names, kinds, rows, basis, std_notes = build_standard_form(p)
    ncol = len(names)
    sign = 1 if p["kind"] == "max" else -1
    use_bigm = "art" in kinds

    # Z row :  Z - c.x  (+ M.a) = 0
    z = [BM(0) for _ in range(ncol + 1)]
    for k, (_, j, mult) in enumerate(dec):
        z[k] = BM(-sign * p["c"][j] * mult)
    for k in range(ncol):
        if kinds[k] == "art":
            z[k] = BM(0, 1)
    # eliminate the artificial variables from the Z row (Z row - M * artificial row)
    for i, bk in enumerate(basis):
        if kinds[bk] == "art":
            z = [z[k] - BM(0, rows[i][k]) for k in range(ncol + 1)]

    notes = list(std_notes)
    if p["kind"] == "min":
        notes.append("Min Z is solved as Max(-Z); the sign is flipped back at the end.")
    if use_bigm:
        notes.append("Big-M method: every artificial variable has penalty M, then it is eliminated from the Z row.")

    tables = []

    def snap(title):
        labels = ["Z"] + [names[b] for b in basis]
        data = [[cell(v) for v in z]] + [[cell(v) for v in r] for r in rows]
        df = pd.DataFrame(data, index=labels, columns=names + ["Solution"])
        tables.append(dict(title=title, df=df, hl=None, notes=[]))

    def pivot(col, row_i):
        pr = [v / rows[row_i][col] for v in rows[row_i]]
        rows[row_i] = pr
        for i in range(len(rows)):
            if i != row_i and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [rows[i][k] - f * pr[k] for k in range(ncol + 1)]
        f = z[col]
        for k in range(ncol + 1):
            z[k] = z[k] - f * pr[k]
        basis[row_i] = col

    def ratio_test(col):
        best, best_i, tie, shown = None, None, False, []
        for i, r in enumerate(rows):
            if r[col] > 0:
                ratio = r[-1] / r[col]
                shown.append(f"{names[basis[i]]}: {num(r[-1])}/{num(r[col])} = {num(ratio)}")
                if best is None or ratio < best:
                    best, best_i, tie = ratio, i, False
                elif ratio == best:
                    tie = True
            else:
                shown.append(f"{names[basis[i]]}: -")
        return best_i, shown, tie

    def solution():
        vals = [F(0)] * ncol
        for i, b in enumerate(basis):
            vals[b] = rows[i][-1]
        x = [F(0)] * len(p["c"])
        for k, (_, j, mult) in enumerate(dec):
            x[j] += mult * vals[k]
        return x

    def result(case, x=None, zval=None, alt=None):
        return dict(case=case, x=x, z=zval, alt_x=alt, tables=tables, notes=notes)

    snap("Initial tableau")
    it = 0
    while True:
        enter, most = None, BM(0)
        for k in range(ncol):
            if kinds[k] != "art" and z[k] < most:
                enter, most = k, z[k]
        if enter is None:
            break
        it += 1
        if it > 60:
            return result("stopped")
        leave_i, shown, tie = ratio_test(enter)
        t = tables[-1]
        t["notes"].append(f"Entering variable: {names[enter]} (most negative value in Z row: {cell(z[enter])})")
        if leave_i is None:
            t["hl"] = (names[enter], None)
            t["notes"].append(f"All coefficients under {names[enter]} are <= 0 in the constraint rows.")
            if not _probe and any(kinds[b] == "art" and rows[i][-1] > 0 for i, b in enumerate(basis)):
                # an artificial variable is still positive: first make sure the problem is feasible at all
                probe = dict(p, c=[F(0)] * len(p["c"]), kind="max")
                if solve_simplex(probe, _probe=True)["case"] == "infeasible":
                    t["notes"].append("A feasibility check (all artificial variables must reach 0) fails  ->  INFEASIBLE.")
                    return result("infeasible")
            t["notes"].append("->  the solution is UNBOUNDED.")
            return result("unbounded")
        t["notes"].append("Ratios (Solution / pivot column):  " + "   |   ".join(shown))
        t["notes"].append(f"Leaving variable: {names[basis[leave_i]]}")
        if tie:
            t["notes"].append("Tie in the ratio test -> degenerate (a basic variable becomes 0 next).")
        t["hl"] = (names[enter], names[basis[leave_i]])
        pivot(enter, leave_i)
        snap(f"Iteration {it}")

    for i, b in enumerate(basis):
        if kinds[b] == "art" and rows[i][-1] > 0:
            tables[-1]["notes"].append(
                f"The artificial variable {names[b]} is still positive ({num(rows[i][-1])})  ->  INFEASIBLE.")
            return result("infeasible")

    x = solution()
    zopt = z[-1].a * sign
    tables[-1]["notes"].append("All Z-row values are >= 0  ->  optimal table.")
    idx = {n: i for i, n in enumerate(names)}

    def split_partner(k):
        """for an unrestricted variable x = x+ - x-  the two parts always have opposite columns"""
        nm = names[k]
        if nm.endswith("+"):
            return idx.get(nm[:-1] + "-")
        if nm.endswith("-"):
            return idx.get(nm[:-1] + "+")
        return None

    for k in range(ncol):
        if split_partner(k) is not None and split_partner(k) in basis:
            continue                                 # not a real alternative optimum
        if kinds[k] != "art" and k not in basis and z[k].is_zero():
            tables[-1]["notes"].append(
                f"{names[k]} is non-basic with 0 in the Z row  ->  MULTIPLE optimal solutions.")
            leave_i, shown, _ = ratio_test(k)
            if leave_i is None:
                tables[-1]["notes"].append("No positive entry in that column: optimal solutions extend to infinity.")
                return result("multiple-unbounded", x, zopt)
            tables[-1]["hl"] = (names[k], names[basis[leave_i]])
            tables[-1]["notes"].append("Ratios:  " + "   |   ".join(shown))
            pivot(k, leave_i)
            snap("Second optimal solution")
            return result("multiple", x, zopt, solution())
    return result("unique", x, zopt)


# =============================================================================
#  THE REAL PROBLEM
# =============================================================================
CROPS = ["Cotton", "Rice", "Maize"]
CROPS_AR = ["القطن", "الأرز", "الذرة"]
COLORS = ["#5B8DEF", "#2BB673", "#F2B134"]

PRESETS = {
    "الأساسي (قطن 8 قناطير)": dict(p_cot=29000, p_rice=37500, p_maize=25000),
    "قطن متحفظ (7 قناطير)": dict(p_cot=18500, p_rice=37500, p_maize=25000),
    "أرز أقل ربحية (تقدير 25 ألف)": dict(p_cot=29000, p_rice=25000, p_maize=25000),
}
DEFAULTS = dict(p_cot=29000, p_rice=37500, p_maize=25000,
                w_cot=2985, w_rice=6294, w_maize=3179,
                land=100, water=400000, rice_cap=40, cot_cap=20, maize_min=40)


def build_model(p_cot, p_rice, p_maize, w_cot, w_rice, w_maize, land, water, rice_cap, cot_cap, maize_min):
    return dict(
        kind="max",
        c=[to_frac(p_cot), to_frac(p_rice), to_frac(p_maize)],
        A=[[F(1), F(1), F(1)],
           [to_frac(w_cot), to_frac(w_rice), to_frac(w_maize)],
           [F(0), F(1), F(0)],
           [F(1), F(0), F(0)],
           [F(0), F(0), F(1)]],
        signs=["<=", "<=", "<=", "<=", ">="],
        b=[to_frac(land), to_frac(water), to_frac(rice_cap), to_frac(cot_cap), to_frac(maize_min)],
        vsign=[">=0"] * 3,
    )


@st.cache_data(show_spinner=False)
def water_sweep(params, w_min, w_max, steps):
    """solve the model for many water levels (used for the sensitivity charts)"""
    out = []
    for i in range(steps + 1):
        w = w_min + (w_max - w_min) * i / steps
        prm = list(params)
        prm[7] = w                                   # index 7 = water
        model = build_model(*prm)
        res = solve_simplex(model)
        if res["case"] in ("unique", "multiple"):
            dual = solve_simplex(to_dual(model))
            shadow = float(dual["x"][1]) if dual["x"] else None
            out.append(dict(water=w, cotton=float(res["x"][0]), rice=float(res["x"][1]),
                            maize=float(res["x"][2]), profit=float(res["z"]), shadow=shadow))
        else:
            out.append(dict(water=w, cotton=None, rice=None, maize=None, profit=None, shadow=None))
    return pd.DataFrame(out)


# =============================================================================
#  UI   (bilingual Arabic / English, light / dark / auto theme)
# =============================================================================
S = st.session_state
AR = S.get("lang_sel", "العربية") == "العربية"


def L(ar, en):
    """pick the text of the current language"""
    return ar if AR else en


st.set_page_config(page_title=L("نزرع إيه؟ | بحوث العمليات", "What to plant? | Operations Research"),
                   page_icon="🌾", layout="wide")

THEME_SEL = S.get("theme_sel", "auto")
try:
    NATIVE = st.context.theme.type or "light"          # theme chosen in the browser / Streamlit menu
except Exception:
    NATIVE = "light"
EFF = NATIVE if THEME_SEL == "auto" else THEME_SEL     # theme we are actually drawing
MISMATCH = EFF != NATIVE
DARK = EFF == "dark"
TXT = "#e6e9ef" if DARK else "#1f2937"
GRID = "#2d3647" if DARK else "#e3e7ee"

CN = ["القطن", "الأرز", "الذرة"] if AR else ["Cotton", "Rice", "Maize"]      # crop names (charts, cards)
BARE = ["قطن", "أرز", "ذرة"] if AR else ["cotton", "rice", "maize"]
CROP_EMOJI = ["🌿", "🌾", "🌽"]
DIR, ALIGN = ("rtl", "right") if AR else ("ltr", "left")

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Cairo', sans-serif !important; }
bdi { unicode-bidi: isolate; }
.block-container { padding-top: 1.2rem !important; padding-bottom: 3rem !important; max-width: 1240px; }
[data-testid="stToolbar"], [data-testid="stDeployButton"], #MainMenu, footer { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; height: 2rem; }
section[data-testid="stSidebar"] { border-inline-end: 1px solid rgba(120,120,120,.22); }
.stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
.stAlert p, [data-testid="stCaptionContainer"] { direction: __DIR__; text-align: __ALIGN__; }
.stMarkdown h2 { font-weight: 800; letter-spacing: -.2px; }
.stMarkdown h3 { font-weight: 800; border-__SIDE__: 4px solid #2BB673; padding-__SIDE__: 10px; margin-top: .8rem; }
.stMarkdown h4, .stMarkdown h5 { font-weight: 700; }

/* ---- brand + top bar */
.brand { display: flex; align-items: center; gap: 12px; direction: __DIR__; }
.brand .logo { width: 44px; height: 44px; border-radius: 13px; background: linear-gradient(135deg, #0f5132, #2BB673);
               display: flex; align-items: center; justify-content: center; font-size: 1.45rem; box-shadow: 0 6px 16px rgba(43,182,115,.35); }
.brand .t { font-weight: 800; font-size: 1.12rem; line-height: 1.2; }
.brand .s { font-size: .78rem; opacity: .65; }
.st-key-topbar { border-bottom: 1px solid rgba(120,120,120,.22); padding-bottom: 10px; margin-bottom: 14px; }
.st-key-topbar [data-testid="stRadio"] { display: flex; justify-content: center; }
.st-key-topbar [data-testid="stRadio"] [role="radiogroup"] { background: rgba(120,120,120,.16); border-radius: 999px;
        padding: 3px; gap: 2px; display: inline-flex; flex-wrap: nowrap; }
.st-key-topbar [data-testid="stRadio"] label, .st-key-topbar [data-testid="stRadioOption"] { padding: 3px 14px; border-radius: 999px; margin: 0 !important; cursor: pointer; }
.st-key-topbar [data-testid="stRadio"] label > div:first-child { display: none; }
.st-key-topbar [data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-topbar [data-testid="stRadio"] label:has(input:checked), .st-key-topbar [data-testid="stRadioOption"][data-selected="true"] { background: #2BB673; }
.st-key-topbar [data-testid="stRadio"] label:has(input:checked) p, .st-key-topbar [data-testid="stRadioOption"][data-selected="true"] p { color: white !important; font-weight: 700; }
.st-key-topbar [data-testid="stRadio"] p { font-size: .88rem; margin: 0; white-space: nowrap; }

/* ---- stepper */
.stepper { display: flex; align-items: center; justify-content: center; direction: __DIR__; margin: 4px 0 18px 0; }
.stepper .s { display: flex; align-items: center; gap: 8px; opacity: .55; }
.stepper .s .c { width: 30px; height: 30px; border-radius: 50%; background: rgba(120,120,120,.28); display: flex;
                 align-items: center; justify-content: center; font-weight: 800; font-size: .9rem; }
.stepper .s .t { font-weight: 600; font-size: .92rem; }
.stepper .s.on { opacity: 1; }
.stepper .s.on .c { background: #2BB673; color: white !important; box-shadow: 0 0 0 4px rgba(43,182,115,.25); }
.stepper .s.done { opacity: 1; }
.stepper .s.done .c { background: rgba(43,182,115,.4); }
.stepper .ln { width: 56px; height: 2px; background: rgba(120,120,120,.35); margin: 0 12px; }
.stepper .ln.done { background: #2BB673; }

/* ---- hero */
.hero { background: linear-gradient(120deg, #0b3d2a 0%, #157a52 48%, #2BB673 100%); padding: 26px 32px; border-radius: 20px;
        color: white !important; direction: __DIR__; text-align: __ALIGN__; position: relative; overflow: hidden;
        box-shadow: 0 12px 30px rgba(15,81,50,.25); }
.hero:after { content: ""; position: absolute; inset-inline-end: -70px; top: -70px; width: 230px; height: 230px;
              border-radius: 50%; background: rgba(255,255,255,.07); }
.hero h1 { margin: 0 0 6px 0; font-size: 1.85rem; color: white !important; line-height: 1.45; font-weight: 800; position: relative; z-index: 1; }
.hero p { margin: 0; font-size: 1rem; opacity: .95; color: white !important; position: relative; z-index: 1; }
.hero * { color: white !important; }
.hero .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; position: relative; z-index: 1; }
.hero .chips span { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.32); padding: 3px 13px;
                    border-radius: 999px; font-size: .84rem; font-weight: 600; }

/* ---- cards */
.card, .tile, .crop-card, .mini, .kpi { border: 1px solid rgba(120,120,120,.2); box-shadow: 0 2px 10px rgba(0,0,0,.06); }
.answer { background: linear-gradient(135deg, rgba(43,182,115,.16), rgba(242,177,52,.14));
          border: 2px solid rgba(43,182,115,.55); border-radius: 18px; padding: 18px 24px;
          direction: __DIR__; text-align: __ALIGN__; margin-top: 14px; box-shadow: 0 8px 24px rgba(43,182,115,.12); }
.answer .label { font-size: .95rem; opacity: .75; margin-bottom: 4px; }
.answer .big { font-size: 1.55rem; font-weight: 800; line-height: 1.7; }
.answer .sub { font-size: 1.05rem; margin-top: 6px; }
.crop-card { border-radius: 16px; padding: 14px 18px; direction: __DIR__; text-align: __ALIGN__;
             background: rgba(120,120,120,.08); border-top: 7px solid var(--c); height: 100%; }
.crop-card .nm { font-size: 1.15rem; font-weight: 700; }
.crop-card .val { font-size: 2.3rem; font-weight: 800; line-height: 1.15; color: var(--c) !important; }
.crop-card .unit { font-size: 1rem; font-weight: 600; opacity: .8; }
.crop-card .meta { font-size: .92rem; opacity: .85; margin-top: 6px; line-height: 1.7; }
.crop-card.off { opacity: .55; }
.chip { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: .85rem; font-weight: 700; margin: 0 6px; }
.chip.up { background: rgba(43,182,115,.22); color: #168a52 !important; }
.chip.down { background: rgba(231,76,60,.20); color: #c0392b !important; }
.mini { background: rgba(43,182,115,.12); border: 1.5px solid rgba(43,182,115,.45); border-radius: 14px;
        padding: 10px 14px; direction: __DIR__; text-align: __ALIGN__; }
.mini .t { font-weight: 800; margin-bottom: 6px; font-size: 1.02rem; }
.mini .r { display: flex; justify-content: space-between; align-items: center; padding: 3px 0; font-size: .95rem; }
.mini .r.total { border-top: 1px dashed rgba(120,120,120,.5); margin-top: 4px; padding-top: 6px; font-weight: 800; }
.card { background: rgba(120,120,120,.08); border-radius: 14px; padding: 14px 18px; direction: __DIR__; text-align: __ALIGN__; }
.note { border-__SIDE__: 5px solid #F2B134; background: rgba(242,177,52,.12); padding: 10px 16px;
        border-radius: 10px; direction: __DIR__; text-align: __ALIGN__; font-size: .93rem; }
.tile { border-radius: 16px; padding: 18px 20px; background: rgba(120,120,120,.08); direction: __DIR__; text-align: __ALIGN__; height: 100%; }
.tile .n { width: 38px; height: 38px; border-radius: 50%; background: #2BB673; color: white !important; display: flex;
           align-items: center; justify-content: center; font-weight: 800; font-size: 1.05rem; margin-bottom: 8px; }
.tile .h { font-weight: 800; font-size: 1.08rem; margin: 2px 0 4px 0; }
.tile .p { font-size: .94rem; opacity: .9; line-height: 1.75; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0 6px 0; direction: __DIR__; }
.kpi { border-radius: 14px; padding: 12px 16px; background: rgba(120,120,120,.08); text-align: center; }
.kpi .v { font-size: 1.55rem; font-weight: 800; color: #2BB673 !important; line-height: 1.2; }
.kpi .l { font-size: .85rem; opacity: .8; }
@media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
.footer { text-align: center; opacity: .6; font-size: .82rem; margin-top: 2.2rem; padding-top: 12px;
          border-top: 1px solid rgba(120,120,120,.25); direction: __DIR__; }

/* ---- widgets */
div[data-testid="stMetric"] { background: rgba(120,120,120,.08); padding: 12px 16px; border-radius: 14px; border: 1px solid rgba(120,120,120,.2); }
.stButton > button { border-radius: 12px; font-weight: 700; padding: .55rem 1rem; transition: all .15s ease; }
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(0,0,0,.12); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #1f9d63, #2BB673); border: none; color: white; box-shadow: 0 6px 16px rgba(43,182,115,.35); }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid rgba(120,120,120,.25); }
.stTabs [data-baseweb="tab"] { font-size: 1.0rem; font-weight: 600; padding: 8px 14px; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #2BB673 !important; height: 3px; }
.stTabs [aria-selected="true"] p { color: #2BB673 !important; font-weight: 800; }
[data-testid="stSlider"] [data-baseweb="slider"] { filter: hue-rotate(155deg) saturate(.9); }
[data-testid="stExpander"] { border-radius: 14px; }
[data-testid="stNumberInputContainer"], [data-baseweb="select"] > div { border-radius: 10px !important; }
</style>
"""

THEME_CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottom"] { background: __BG__ !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: __SIDE__ !important; }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"],
.stApp [data-baseweb="tab"], .stApp summary, .stApp summary p, .stApp .stRadio label, .stApp .stSelectbox label,
.stApp .mini, .stApp .answer, .stApp .crop-card .nm, .stApp .card, .stApp .tile, .stApp .note, .stApp .step { color: __TEXT__ !important; }
.stApp .hero, .stApp .hero * , .stApp .step.on { color: white !important; }
.stApp .crop-card .val { color: var(--c) !important; }
.stApp .chip.up { color: __UP__ !important; } .stApp .chip.down { color: __DOWN__ !important; }
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="input"] input,
.stApp [data-baseweb="select"] > div, .stApp textarea, .stApp [data-baseweb="textarea"] { background: __FIELD__ !important; color: __TEXT__ !important; }
.stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stNumberInputField"], .stApp [data-testid="stTextInputRootElement"],
.stApp [data-testid="stTextInputRootElement"] input, .stApp [data-testid="stTextArea"] textarea,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div, .stApp [data-testid="stSelectbox"] [data-baseweb="select"] div { background: __FIELD__ !important; color: __TEXT__ !important; }
.stApp [data-testid="stNumberInputContainer"] { border-color: __BORDER__ !important; }
.stApp [data-baseweb="input"] button, .stApp [data-testid="stNumberInputStepDown"], .stApp [data-testid="stNumberInputStepUp"] { background: __FIELD__ !important; color: __TEXT__ !important; }
.stApp [data-baseweb="select"] span, .stApp [data-baseweb="select"] div { color: __TEXT__ !important; }
[data-baseweb="popover"] *, [data-baseweb="menu"] * { background-color: __FIELD__; color: __TEXT__; }
.stApp .stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) { background: __FIELD__; color: __TEXT__; border: 1px solid __BORDER__; }
.stApp .stButton > button[kind="primary"], .stApp .stButton > button[data-testid="stBaseButton-primary"] { color: white !important; }
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stExpander"] { background: __SIDE__ !important; border-color: __BORDER__ !important; }
.stApp [data-testid="stAlert"] { background: __ALERT__ !important; }
.stApp [data-testid="stAlert"] * { color: __TEXT__ !important; }
.stApp code, .stApp pre, .stApp [data-testid="stCode"], .stApp [data-testid="stCode"] * { background: __FIELD__ !important; color: __TEXT__ !important; }
.stApp [data-baseweb="slider"] * { color: __TEXT__; }
.stApp hr { border-color: __BORDER__; }
.stApp .stepper .t, .stApp .kpi .l, .stApp .brand .t, .stApp .brand .s, .stApp .footer { color: __TEXT__ !important; }
.stApp .kpi .v { color: #2BB673 !important; }
.stApp .tile .n, .stApp .stepper .s.on .c { color: white !important; }
.stApp .st-key-topbar [data-testid="stRadio"] label:has(input:checked) p, .stApp .st-key-topbar [data-testid="stRadioOption"][data-selected="true"] p { color: white !important; }
.stApp .stTabs [aria-selected="true"] p { color: #2BB673 !important; }
.stApp [data-testid="stMetric"], .stApp .card, .stApp .tile, .stApp .kpi, .stApp .crop-card { border-color: __BORDER__; }
.stApp .crop-card { border-top-color: var(--c) !important; }
__DF__
</style>
"""

PALETTE = {
    "dark": dict(BG="#0e1117", SIDE="#151b26", TEXT="#e6e9ef", FIELD="#1d2533", BORDER="#394255",
                 ALERT="rgba(255,255,255,.07)", UP="#4ade80", DOWN="#ff8a80"),
    "light": dict(BG="#ffffff", SIDE="#f0f2f6", TEXT="#1f2937", FIELD="#ffffff", BORDER="#cfd6e0",
                  ALERT="rgba(0,0,0,.05)", UP="#168a52", DOWN="#c0392b"),
}

css = BASE_CSS.replace("__DIR__", DIR).replace("__ALIGN__", ALIGN).replace("__SIDE__", "right" if AR else "left")
st.markdown(css, unsafe_allow_html=True)
if THEME_SEL != "auto":
    pal = PALETTE[EFF]
    t = THEME_CSS
    for key, val in pal.items():
        t = t.replace(f"__{key}__", val)
    # data grids are drawn on a canvas by Streamlit in the NATIVE theme: invert them when we force the other one
    t = t.replace("__DF__", '.stApp [data-testid="stDataFrame"] { filter: invert(0.92) hue-rotate(180deg); }' if MISMATCH else "")
    st.markdown(t, unsafe_allow_html=True)

INPUT_KEYS = ["p_cot", "p_rice", "p_maize", "w_cot", "w_rice", "w_maize",
              "land", "water", "rice_cap", "cot_cap", "maize_min"]
PERSIST = INPUT_KEYS + ["cmp"]
INPUT_LABELS = {
    "p_cot": L("ربح فدان القطن", "Cotton profit/feddan"), "p_rice": L("ربح فدان الأرز", "Rice profit/feddan"),
    "p_maize": L("ربح فدان الذرة", "Maize profit/feddan"), "w_cot": L("مياه القطن", "Cotton water"),
    "w_rice": L("مياه الأرز", "Rice water"), "w_maize": L("مياه الذرة", "Maize water"),
    "land": L("مساحة المزرعة", "Farm area"), "water": L("المياه المتاحة", "Available water"),
    "rice_cap": L("حد الأرز", "Rice limit"), "cot_cap": L("حد القطن", "Cotton limit"),
    "maize_min": L("حد الذرة الأدنى", "Maize minimum")}

PRESET_VALUES = {"base": PRESETS["الأساسي (قطن 8 قناطير)"], "cot7": PRESETS["قطن متحفظ (7 قناطير)"],
                 "rice25": PRESETS["أرز أقل ربحية (تقدير 25 ألف)"]}


def preset_label(k):
    return {"base": L("الأساسي (قطن 8 قناطير)", "Base (cotton 8 qintars)"),
            "cot7": L("قطن متحفظ (7 قناطير)", "Conservative cotton (7 qintars)"),
            "rice25": L("أرز أقل ربحية (تقدير 25 ألف)", "Lower rice profit (25k estimate)")}[k]


# ---- persistent settings (widgets forget their value when not on screen, so we keep a copy)
S.setdefault("stage", "intro")
S.setdefault("cfg", dict(DEFAULTS, cmp="last"))


def load_cfg():
    for k in PERSIST:
        if k not in S:
            S[k] = S["cfg"][k]


def save_cfg():
    for k in PERSIST:
        if k in S:
            S["cfg"][k] = S[k]


def go(stage):
    S["stage"] = stage


def apply_preset():
    for k, v in PRESET_VALUES[S["preset"]].items():
        S[k] = v


def reset_all():
    for k, v in DEFAULTS.items():
        S[k] = v
    S["cmp"] = "base"


def step_bar(active):
    names = [L("التعريف بالمشكلة", "Introduction"), L("ادخل البيانات", "Enter data"), L("النتيجة والخيارات", "Result & options")]
    html = ""
    for i, n in enumerate(names):
        cls = "on" if i + 1 == active else ("done" if i + 1 < active else "")
        mark = "✓" if i + 1 < active else str(i + 1)
        html += f"<div class='s {cls}'><span class='c'>{mark}</span><span class='t'>{n}</span></div>"
        if i < len(names) - 1:
            html += f"<div class='ln {'done' if i + 1 < active else ''}'></div>"
    st.markdown(f"<div class='stepper'>{html}</div>", unsafe_allow_html=True)


def top_bar():
    with st.container(key="topbar"):
        if AR:
            c3, c2, c1 = st.columns([3, 2, 5], vertical_alignment="center")
        else:
            c1, c2, c3 = st.columns([5, 2, 3], vertical_alignment="center")
        with c1:
            st.markdown(f"""<div class="brand"><div class="logo">🌾</div><div>
<div class="t">{L("نزرع إيه؟", "What to plant?")}</div>
<div class="s">{L("مشروع بحوث العمليات", "Operations Research project")}</div></div></div>""", unsafe_allow_html=True)
        with c2:
            st.radio(L("اللغة", "Language"), ["العربية", "English"], key="lang_sel", horizontal=True,
                     label_visibility="collapsed")
        with c3:
            st.radio(L("المظهر", "Theme"), ["auto", "light", "dark"], key="theme_sel", horizontal=True,
                     format_func=lambda v: {"auto": L("🖥️ تلقائي", "🖥️ Auto"), "light": L("☀️ فاتح", "☀️ Light"),
                                            "dark": L("🌙 داكن", "🌙 Dark")}[v], label_visibility="collapsed")


def page_footer():
    st.markdown(f"<div class='footer'>{L('مشروع مادة بحوث العمليات · البرمجة الخطية: Simplex وBig-M وDuality', 'Operations Research course project · Linear programming: Simplex, Big-M and Duality')}</div>",
                unsafe_allow_html=True)


def show(chart):
    """draw an Altair chart with colours that match the theme we are drawing"""
    ch = (chart.configure(font="Cairo, sans-serif")
          .configure_axis(labelColor=TXT, titleColor=TXT, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                          labelFont="Cairo, sans-serif", titleFont="Cairo, sans-serif")
          .configure_legend(labelColor=TXT, titleColor=TXT, labelFont="Cairo, sans-serif")
          .configure_view(strokeWidth=0)
          .properties(background="transparent"))
    st.altair_chart(ch, theme=None, width="stretch")


SCALE = alt.Scale(domain=CN, range=COLORS)

if S["stage"] != "results":
    st.markdown("""<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
</style>""", unsafe_allow_html=True)

top_bar()

# =============================================================================
#  STEP 1  -  INTRO
# =============================================================================
if S["stage"] == "intro":
    step_bar(1)
    st.markdown(f"""
<div class="hero">
<h1>{L("🌾 نزرع إيه؟ توزيع الأرض والمياه بين القطن والأرز والذرة",
       "🌾 What should we plant? Allocating land and water between cotton, rice and maize")}</h1>
<p>{L("أداة بتساعد على اتخاذ قرار زراعي في مشكلة حقيقية في مصر، ومحلولة بطرق مادة بحوث العمليات",
     "A decision-support tool for a real agricultural problem in Egypt, solved with the methods of the Operations Research course")}</p>
<div class="chips"><span>Simplex</span><span>Big-M</span><span>Duality</span><span>{L("بيانات 2026", "2026 data")}</span></div>
</div>
""", unsafe_allow_html=True)
    st.markdown(f"""<div class="kpis">
<div class="kpi"><div class="v">3</div><div class="l">{L("محاصيل بتتنافس", "competing crops")}</div></div>
<div class="kpi"><div class="v">5</div><div class="l">{L("قيود في النموذج", "model constraints")}</div></div>
<div class="kpi"><div class="v">2026</div><div class="l">{L("أسعار وتكاليف حديثة", "recent prices and costs")}</div></div>
<div class="kpi"><div class="v">100%</div><div class="l">{L("خوارزميات من المنهج", "course algorithms")}</div></div>
</div>""", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown(L("### إيه الموقع ده؟", "### What is this website?"))
        st.markdown(L("""
الموقع بيجاوب على سؤال واحد: **لو عندك مزرعة بمساحة ومياه محدودة في الموسم الصيفي، تزرع كام فدان من القطن والأرز والذرة عشان تكسب أكبر ربح؟**
وكمان بيقولك **قيمة المتر المكعب الإضافي من المياه** كام جنيه، وإيه اللي هيحصل لو المياه قلّت.
""", """
The site answers one question: **if your farm has limited land and water in the summer season, how many feddans of cotton, rice and maize should you plant to earn the highest profit?**
It also tells you the **value of one extra cubic metre of water**, and what happens if water becomes scarcer.
"""))
        st.markdown(L("### المشكلة الحقيقية", "### The real problem"))
        st.markdown(L("""
مصر بتعتمد على النيل في أغلب مياهها، والزراعة هي أكبر مستهلك للمياه. في الصيف بتتنافس ثلاثة محاصيل رئيسية على نفس الأرض ونفس المياه:
- **القطن:** محصول تصدير استراتيجي.
- **الأرز:** أعلى ربح للفدان، لكنه بياخد أكبر كمية مياه وعليه حدود مساحة رسمية.
- **الذرة:** أساسية للأعلاف والغذاء.

المزارع أو صاحب القرار لازم يوازن بين الربح وحدود المياه والمساحة، والتوازن ده مش واضح بالحدس، وعشان كده بنستخدم الرياضيات.
""", """
Egypt depends on the Nile for most of its water, and agriculture is its largest water user. In summer, three main crops compete for the same land and water:
- **Cotton:** a strategic export crop.
- **Rice:** the highest profit per feddan, but it uses the most water and its area is officially limited.
- **Maize:** essential for animal feed and food.

A farmer or decision-maker must balance profit against water and land limits. That balance is not obvious by intuition, so we use mathematics.
"""))
        st.markdown(L("### الفكرة العلمية (من المنهج)", "### The scientific idea (from the course)"))
        st.markdown(L("""
بنحوّل المشكلة لنموذج **برمجة خطية (Linear Programming)**: متغيرات القرار هي عدد فدادين كل محصول، والهدف أقصى ربح، والقيود هي الأرض والمياه وحدود المساحات.
وبعدين بنحله بالطرق اللي اتشرحت في المادة: <bdi>Simplex</bdi> و<bdi>Big-M</bdi>، وبنفسّر النتيجة اقتصادياً بالـ <bdi>Duality</bdi>.
""", """
We turn the problem into a **Linear Programming** model: the decision variables are the feddans of each crop, the objective is maximum profit, and the constraints are land, water and area limits.
Then we solve it with the methods taught in the course, <bdi>Simplex</bdi> and <bdi>Big-M</bdi>, and interpret the result economically with <bdi>Duality</bdi>.
"""), unsafe_allow_html=True)
    with c2:
        st.markdown(L("##### 💧 مياه الفدان لكل محصول (م³)", "##### 💧 Water per feddan by crop (m³)"))
        water_df = pd.DataFrame({"crop": CN, "m3": [DEFAULTS["w_cot"], DEFAULTS["w_rice"], DEFAULTS["w_maize"]]})
        wb = alt.Chart(water_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("crop:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=14)),
            y=alt.Y("m3:Q", title=None), color=alt.Color("crop:N", scale=SCALE, legend=None))
        wt = wb.mark_text(dy=-8, fontSize=14, fontWeight="bold", color=TXT).encode(text=alt.Text("m3:Q", format=",.0f"))
        show((wb + wt).properties(height=250))
        st.caption(L("الأرز بياخد حوالي ضعف مياه القطن والذرة، وده سبب إن المياه هي اللي بتحدد القرار. "
                     "(المصدر: بيانات CAPMAS 2009 إلى 2011 كما وردت في Shafik 2016)",
                     "Rice needs about twice the water of cotton and maize, which is why water drives the decision. "
                     "(Source: CAPMAS data 2009–2011 as reported in Shafik 2016)"))

    st.markdown(L("### إزاي تستخدم الموقع؟", "### How to use the site"))
    t1, t2, t3 = st.columns(3, gap="medium")
    t1.markdown(f"""<div class="tile"><div class="n">1</div><div class="h">{L("ادخل بيانات المزرعة", "Enter your farm data")}</div>
<div class="p">{L("مساحة الأرض والمياه المتاحة وربح واستهلاك مياه كل محصول. الأرقام الجاهزة مبنية على بيانات منشورة، وتقدر تغيّرها.",
                  "Land, available water, and each crop's profit and water use. The ready numbers are based on published data and you can change them.")}</div></div>""",
                unsafe_allow_html=True)
    t2.markdown(f"""<div class="tile"><div class="n">2</div><div class="h">{L("دوس «احسب الحل»", "Press “Calculate”")}</div>
<div class="p">{L("الموقع بيحل المسألة بـ Simplex / Big-M ويقولك تزرع كام فدان من كل محصول وأقصى ربح ممكن.",
                  "The site solves the problem with Simplex / Big-M and tells you how many feddans of each crop to plant and the maximum profit.")}</div></div>""",
                unsafe_allow_html=True)
    t3.markdown(f"""<div class="tile"><div class="n">3</div><div class="h">{L("استكشف الخيارات", "Explore the options")}</div>
<div class="p">{L("جرّب لو المياه قلّت، واعرف قيمة المتر المكعب الإضافي (Dual)، وشوف خطوات الحل والجداول بالتفصيل.",
                  "Try less water, see the value of an extra cubic metre (Dual), and view the solution steps and tables.")}</div></div>""",
                unsafe_allow_html=True)
    st.write("")
    st.markdown(f"""
<div class="note">{L("الأرقام الجاهزة <b>تقديرات متوسطة</b> مبنية على بيانات منشورة عن الزراعة في مصر (أسعار وتكاليف موسم 2026 من تصريحات جهات زراعية وصحافة متخصصة، وبيانات المياه من إحصاءات <bdi>CAPMAS</bdi> للفترة 2009 إلى 2011). بتمثّل النسب والاتجاهات الحقيقية تقريباً، لكنها مش قياسات حقلية دقيقة.",
"The ready numbers are <b>average estimates</b> based on published data about agriculture in Egypt (2026 prices and costs from statements by agricultural authorities and specialised press, and water data from <bdi>CAPMAS</bdi> statistics for 2009–2011). They approximate real proportions and trends, but they are not precise field measurements.")}</div>
""", unsafe_allow_html=True)
    st.write("")
    st.button(L("ابدأ الآن ▶", "Start now ▶"), type="primary", on_click=go, args=("inputs",), width="stretch")
    page_footer()
    st.stop()

# =============================================================================
#  STEP 2  -  INPUTS
# =============================================================================
if S["stage"] == "inputs":
    load_cfg()
    step_bar(2)
    st.markdown(f"""
<div class="hero">
<h1>{L("📝 ادخل بيانات المزرعة", "📝 Enter the farm data")}</h1>
<p>{L("الأرقام الجاهزة مبنية على بيانات منشورة، غيّر اللي يناسبك أو سيبها زي ما هي وادوس «احسب الحل»",
      "The ready numbers come from published data. Change what suits you, or keep them and press “Calculate”")}</p>
</div>
""", unsafe_allow_html=True)
    st.write("")
    st.selectbox(L("ابدأ من سيناريو جاهز", "Start from a ready scenario"), list(PRESET_VALUES), key="preset",
                 format_func=preset_label, on_change=apply_preset,
                 help=L("بيغيّر صافي ربح الفدان بس. تقدر تعدّل أي رقم بعدها.",
                        "Changes only the profit per feddan. You can edit any number afterwards."))

    st.markdown(L("#### 1) المحاصيل: ربح الفدان واستهلاكه للمياه", "#### 1) Crops: profit per feddan and water use"))
    cc = st.columns(3, gap="medium")
    for i, (col, nm) in enumerate(zip(cc, CN)):
        with col:
            st.markdown(f"<div class='tile' style='border-top:6px solid {COLORS[i]}'><div class='h'>{CROP_EMOJI[i]} {nm}</div></div>",
                        unsafe_allow_html=True)
            st.number_input(L("صافي ربح الفدان (جنيه)", "Net profit per feddan (EGP)"), step=500,
                            key=["p_cot", "p_rice", "p_maize"][i],
                            help=L("الإيراد ناقص التكلفة للفدان الواحد، بدون إيجار الأرض.",
                                   "Revenue minus cost per feddan, excluding land rent."))
            st.number_input(L("مياه الفدان (م³)", "Water per feddan (m³)"), step=50,
                            key=["w_cot", "w_rice", "w_maize"][i],
                            help=L("كمية مياه الري اللي المحصول بيحتاجها للفدان في الموسم.",
                                   "Irrigation water the crop needs per feddan in the season."))

    st.markdown(L("#### 2) الموارد المتاحة", "#### 2) Available resources"))
    r1, r2 = st.columns(2, gap="medium")
    r1.number_input(L("مساحة المزرعة (فدان)", "Farm area (feddan)"), step=10, key="land",
                    help=L("إجمالي الأرض اللي هتتوزع على المحاصيل التلاتة.", "Total land to split among the three crops."))
    r2.number_input(L("المياه المتاحة للموسم (م³)", "Water available for the season (m³)"), step=10000, key="water",
                    help=L("المتوسط الفعلي للموسم الصيفي في بيانات 2009 إلى 2011 حوالي 4,461 م³ للفدان.",
                           "The actual summer average in the 2009–2011 data is about 4,461 m³ per feddan."))

    st.markdown(L("#### 3) حدود الزراعة", "#### 3) Planting limits"))
    d1, d2, d3 = st.columns(3, gap="medium")
    d1.number_input(L("أقصى مساحة أرز (فدان)", "Maximum rice area (feddan)"), step=5, key="rice_cap",
                    help=L("تمثل التقييد الرسمي لمساحات الأرز بسبب استهلاكه العالي للمياه.",
                           "Represents the official limit on rice area because of its high water use."))
    d2.number_input(L("أقصى مساحة قطن (فدان)", "Maximum cotton area (feddan)"), step=5, key="cot_cap",
                    help=L("حد أعلى للقطن (افتراض للنمذجة).", "Upper limit for cotton (a modelling assumption)."))
    d3.number_input(L("أقل مساحة ذرة (فدان)", "Minimum maize area (feddan)"), step=5, key="maize_min",
                    help=L("حد أدنى للذرة لاحتياجات الأعلاف والغذاء. وجود قيد «أكبر من أو يساوي» هو اللي بيحتاج طريقة Big-M.",
                           "Lower limit for maize (feed and food needs). A “≥” constraint is what requires the Big-M method."))
    save_cfg()

    valid = (S.land > 0 and S.water > 0 and min(S.w_cot, S.w_rice, S.w_maize) > 0
             and min(S.rice_cap, S.cot_cap, S.maize_min) >= 0)
    if not valid:
        st.warning(L("اتأكد إن المساحة والمياه واستهلاك المياه أكبر من صفر، وإن الحدود مش سالبة.",
                     "Make sure area, water and water use are above zero, and that the limits are not negative."))
    st.write("")
    b1, b2, b3 = st.columns([2, 1, 1])
    b1.button(L("🚀 احسب الحل", "🚀 Calculate the solution"), type="primary", on_click=go, args=("results",),
              disabled=not valid, width="stretch")
    b2.button(L("↩️ الأرقام الأساسية", "↩️ Base numbers"), on_click=reset_all, width="stretch")
    b3.button(L("🏠 رجوع للتعريف", "🏠 Back to introduction"), on_click=go, args=("intro",), width="stretch")
    page_footer()
    st.stop()

# =============================================================================
#  STEP 3  -  RESULTS
# =============================================================================
load_cfg()
with st.sidebar:
    live_box = st.container()
    st.header(L("⚙️ عدّل الأرقام", "⚙️ Adjust the numbers"))
    st.caption(L("أي تغيير هنا بيحدّث النتيجة فوراً.", "Any change here updates the result instantly."))
    st.subheader(L("صافي ربح الفدان (جنيه)", "Net profit per feddan (EGP)"))
    st.number_input(CN[0], step=500, key="p_cot")
    st.number_input(CN[1], step=500, key="p_rice")
    st.number_input(CN[2], step=500, key="p_maize")
    st.subheader(L("استهلاك المياه (م³/فدان)", "Water use (m³/feddan)"))
    st.number_input(CN[0] + " ", step=50, key="w_cot")
    st.number_input(CN[1] + " ", step=50, key="w_rice")
    st.number_input(CN[2] + " ", step=50, key="w_maize")
    st.subheader(L("الموارد والحدود", "Resources and limits"))
    st.number_input(L("مساحة المزرعة (فدان)", "Farm area (feddan)"), step=10, key="land")
    st.number_input(L("المياه المتاحة (م³)", "Available water (m³)"), step=10000, key="water")
    st.number_input(L("حد أقصى للأرز (فدان)", "Maximum rice (feddan)"), step=5, key="rice_cap")
    st.number_input(L("حد أقصى للقطن (فدان)", "Maximum cotton (feddan)"), step=5, key="cot_cap")
    st.number_input(L("حد أدنى للذرة (فدان)", "Minimum maize (feddan)"), step=5, key="maize_min")
    st.radio(L("قارن النتيجة بـ", "Compare the result with"), ["last", "base"], key="cmp", horizontal=True,
             format_func=lambda v: {"last": L("آخر تعديل", "Last change"), "base": L("السيناريو الأساسي", "Base scenario")}[v])
    st.button(L("↩️ رجّع الأرقام الأساسية", "↩️ Reset to base numbers"), on_click=reset_all, width="stretch")
save_cfg()

step_bar(3)
n1, n2 = st.columns([1, 1])
n1.button(L("✏️ شاشة إدخال البيانات", "✏️ Data entry page"), on_click=go, args=("inputs",), width="stretch")
n2.button(L("🏠 الصفحة الرئيسية", "🏠 Home"), on_click=go, args=("intro",), width="stretch")

params = tuple(S[k] for k in INPUT_KEYS)
model = build_model(*params)
res = solve_simplex(model)
dual_model = to_dual(model)
dual_res = solve_simplex(dual_model)
OK_CASES = ("unique", "multiple", "multiple-unbounded")


def summarize(r, prm):
    if r["case"] not in OK_CASES:
        return None
    x = [float(v) for v in r["x"]]
    return dict(x=x, z=float(r["z"]), water=x[0] * prm[3] + x[1] * prm[4] + x[2] * prm[5])


@st.cache_data(show_spinner=False)
def baseline_summary():
    prm = tuple(DEFAULTS[k] for k in INPUT_KEYS)
    return summarize(solve_simplex(build_model(*prm)), prm)


cur_inputs = dict(zip(INPUT_KEYS, params))
cur = summarize(res, params)

if "last" not in S:
    S["last"], S["prev"] = dict(inputs=cur_inputs, summ=cur), None
elif S["last"]["inputs"] != cur_inputs:
    S["prev"] = S["last"]
    S["last"] = dict(inputs=cur_inputs, summ=cur)
    st.toast(L("✅ النتيجة اتحدّثت حسب التغيير", "✅ Result updated after your change"), icon="🔄")

if S["cmp"] == "last":
    ref = S["prev"]["summ"] if S["prev"] else None
    ref_inputs = S["prev"]["inputs"] if S["prev"] else None
    ref_name = L("الوضع قبل آخر تعديل", "the state before the last change")
else:
    ref, ref_inputs, ref_name = baseline_summary(), dict(DEFAULTS), L("السيناريو الأساسي", "the base scenario")
changed = []
if ref_inputs:
    changed = [f"{INPUT_LABELS[k]}: {ref_inputs[k]:,.0f} ← {cur_inputs[k]:,.0f}"
               for k in INPUT_KEYS if ref_inputs[k] != cur_inputs[k]]

UNIT = L("فدان", "feddan")
EGP = L("جنيه", "EGP")


def chip(delta, fmt, unit=""):
    if delta is None or abs(delta) < 1e-6:
        return ""
    cls, arrow = ("up", "▲") if delta > 0 else ("down", "▼")
    return f"<span class='chip {cls}'>{arrow} {fmt.format(abs(delta))}{unit}</span>"


def delta_of(i):
    return None if (ref is None or cur is None) else cur["x"][i] - ref["x"][i]


def delta_z():
    return None if (ref is None or cur is None) else cur["z"] - ref["z"]


with live_box:
    if cur:
        rows_html = "".join(
            f"<div class='r'><span>{CROP_EMOJI[i]} {CN[i]}</span><span><b>{cur['x'][i]:.1f}</b> {UNIT}"
            f"{chip(delta_of(i), '{:.1f}')}</span></div>" for i in range(3))
        rows_html += (f"<div class='r total'><span>{L('💰 الربح', '💰 Profit')}</span><span>{cur['z']:,.0f}"
                      f"{chip(delta_z(), '{:,.0f}')}</span></div>")
        st.markdown(f"<div class='mini'><div class='t'>{L('📌 النتيجة الحالية', '📌 Current result')}</div>{rows_html}</div>",
                    unsafe_allow_html=True)
        if changed:
            st.caption(L(f"الفرق المعروض مقابل «{ref_name}». اللي اتغيّر: ", f"Differences shown versus “{ref_name}”. What changed: ")
                       + ("، " if AR else "; ").join(changed))
        elif ref is None:
            st.caption(L("غيّر أي رقم تحت وهتشوف الفرق هنا فوراً.", "Change any number below and you'll see the difference here instantly."))
    else:
        st.error(L("مفيش حل ممكن بالأرقام دي", "No feasible solution with these numbers"))

st.markdown(f"""
<div class="hero">
<h1>{L("✅ الخطة المثلى: نزرع إيه؟", "✅ The optimal plan: what do we plant?")}</h1>
<p>{L("النتيجة محسوبة بطريقة <bdi>Simplex</bdi> و<bdi>Big-M</bdi> من المنهج. وتحتها خيارات تانية تستكشفها.",
      "The result is computed with the <bdi>Simplex</bdi> and <bdi>Big-M</bdi> methods from the course. More options to explore are below.")}</p>
</div>
""", unsafe_allow_html=True)
st.write("")


# =============================================================== RESULT PANEL =
def result_panel():
    if not cur:
        st.error(L("المسألة غير ممكنة (Infeasible) بالأرقام الحالية: مفيش توزيع بيحقق كل القيود مع بعض. "
                   "جرّب تقلل الحد الأدنى للذرة أو تزود المياه أو الأرض.",
                   "The problem is infeasible with the current numbers: no allocation satisfies all constraints together. "
                   "Try lowering the minimum maize area or increasing water or land."))
        return
    x, z = cur["x"], cur["z"]
    parts = [L(f"<b>{x[i]:.1f}</b> فدان {BARE[i]}", f"<b>{x[i]:.1f}</b> feddan of {BARE[i]}") for i in range(3) if x[i] > 0.05]
    if AR:
        sentence = " و".join(parts)
    else:
        sentence = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    zero = [CN[i] if AR else BARE[i] for i in range(3) if x[i] <= 0.05]
    zero_txt = (L(f"<br>ومتزرعش: <b>{'، '.join(zero)}</b> (مش مجدي بالأرقام دي).",
                  f"<br>Not planted: <b>{', '.join(zero)}</b> (not worthwhile with these numbers).") if zero else "")
    st.markdown(f"""
<div class="answer">
<div class="label">{L("✅ الخطة المثلى (اللي هتحقق أعلى ربح)", "✅ Optimal plan (highest profit)")}</div>
<div class="big">{L("ازرع", "Plant")} {sentence}</div>
<div class="sub">{L("أقصى صافي ربح", "Maximum net profit")}: <b>{z:,.0f} {EGP}</b> {chip(delta_z(), '{:,.0f}', ' ' + EGP)}
&nbsp;|&nbsp; {L("المياه المستخدمة", "Water used")}: <b>{cur['water']:,.0f} m³</b> {L("من", "of")} {S.water:,.0f}{zero_txt}</div>
</div>
""", unsafe_allow_html=True)
    if res["case"] == "multiple" and res["alt_x"] is not None:
        a = [float(v) for v in res["alt_x"]]
        st.info(L(f"فيه خطة تانية بنفس الربح بالظبط: قطن {a[0]:.1f} / أرز {a[1]:.1f} / ذرة {a[2]:.1f} "
                  "(حلول مثلى متعددة، نفس حالة المحاضرة 5).",
                  f"There is another plan with exactly the same profit: cotton {a[0]:.1f} / rice {a[1]:.1f} / maize {a[2]:.1f} "
                  "(multiple optimal solutions, the same case as Lecture 5)."))
    st.write("")

    cols = st.columns(3)
    for i, col in enumerate(cols):
        w_used = x[i] * params[3 + i]
        profit_i = x[i] * params[i]
        share = 100 * x[i] / max(S.land, 1e-9)
        off = "off" if x[i] <= 0.05 else ""
        status = "" if x[i] > 0.05 else f"<div class='meta'>{L('❌ مش مطلوب زراعته', '❌ Not needed')}</div>"
        col.markdown(f"""
<div class="crop-card {off}" style="--c:{COLORS[i]}">
<div class="nm">{CROP_EMOJI[i]} {CN[i]}</div>
<div><span class="val">{x[i]:.1f}</span> <span class="unit">{UNIT}</span> {chip(delta_of(i), '{:.1f}')}</div>
<div class="meta">{share:.0f}% {L("من المزرعة", "of the farm")}<br>{L("مياه", "Water")}: {w_used:,.0f} m³<br>{L("ربح", "Profit")}: {profit_i:,.0f} {EGP}</div>
{status}
</div>""", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(L("##### 🗺️ كام فدان من كل محصول؟", "##### 🗺️ How many feddans of each crop?"))
        df = pd.DataFrame({"crop": CN, "feddan": x})
        dom = alt.Scale(domain=[0, max(S.land, 1)])
        bars = alt.Chart(df).mark_bar(cornerRadiusEnd=8, size=34).encode(
            y=alt.Y("crop:N", sort=None, title=None, axis=alt.Axis(labelFontSize=15, labelLimit=200)),
            x=alt.X("feddan:Q", title=UNIT, scale=dom),
            color=alt.Color("crop:N", scale=SCALE, legend=None),
            tooltip=["crop", alt.Tooltip("feddan:Q", format=".1f")])
        labels = alt.Chart(df).mark_text(align="left", dx=6, fontSize=15, fontWeight="bold", color=TXT).encode(
            y=alt.Y("crop:N", sort=None), x=alt.X("feddan:Q", scale=dom), text=alt.Text("feddan:Q", format=".1f"))
        show((bars + labels).properties(height=190))
    with c2:
        st.markdown(L("##### 💧 نصيب كل محصول من الأرض ومن المياه (%)", "##### 💧 Share of land and water by crop (%)"))
        wat = [x[0] * params[3], x[1] * params[4], x[2] * params[5]]
        tot_w, tot_l = max(sum(wat), 1e-9), max(sum(x), 1e-9)
        k_land, k_water = L("الأرض", "Land"), L("المياه", "Water")
        df2 = pd.DataFrame({"crop": CN * 2, "kind": [k_land] * 3 + [k_water] * 3,
                            "pct": [100 * v / tot_l for v in x] + [100 * v / tot_w for v in wat]})
        ch = alt.Chart(df2).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("crop:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=14)),
            xOffset="kind:N", y=alt.Y("pct:Q", title="%"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=[k_land, k_water], range=["#a47148", "#3b9ae1"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["crop", "kind", alt.Tooltip("pct:Q", format=".0f")])
        show(ch.properties(height=190))
    st.caption(L("لو عمود المياه أطول من عمود الأرض لمحصول معين، يبقى المحصول ده بيستهلك مياه أكتر من حصته من الأرض.",
                 "If a crop's water bar is taller than its land bar, that crop uses more than its fair share of water."))

    land_used, water_used = sum(x), cur["water"]
    slack = [S.land - land_used, S.water - water_used, S.rice_cap - x[1], S.cot_cap - x[0], x[2] - S.maize_min]
    names = [L("الأرض (فدان)", "Land (feddan)"), L("المياه (م³)", "Water (m³)"), L("حد الأرز (فدان)", "Rice limit (feddan)"),
             L("حد القطن (فدان)", "Cotton limit (feddan)"), L("الحد الأدنى للذرة (فدان)", "Maize minimum (feddan)")]
    yvals = [float(v) for v in dual_res["x"]] if dual_res["case"] in ("unique", "multiple") else [None] * 5
    c_con, c_st, c_rem, c_val = (L("القيد", "Constraint"), L("الحالة", "Status"), L("المتبقي", "Remaining"),
                                 L("قيمة زيادة وحدة منه (جنيه)", "Value of one more unit (EGP)"))
    rows = []
    for nm, sl, yv in zip(names, slack, yvals):
        rows.append({c_con: nm, c_st: L("🔒 وصل للحد", "🔒 Binding") if abs(sl) < 1e-6 else L("🟢 فيه متسع", "🟢 Slack"),
                     c_rem: f"{sl:,.1f}", c_val: f"{yv:,.2f}" if yv is not None else "-"})
    with st.expander(L("🔎 إيه اللي بيحدد النتيجة؟ (القيود اللي وصلت للحد)",
                       "🔎 What determines the result? (constraints that are binding)"), expanded=True):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(L("القيد اللي «وصل للحد» هو اللي بيمنع الربح يزيد. العمود الأخير هو الـ Dual (سعر الظل): "
                     "لو زوّدنا الحد ده بوحدة واحدة، الربح يزيد بالقيمة دي.",
                     "A “binding” constraint is what stops profit from rising. The last column is the Dual (shadow price): "
                     "if we increase that limit by one unit, profit rises by that value."))


result_panel()

st.write("")
st.markdown(f"""
<div class="note">{L("الأرقام هنا <b>تقديرات متوسطة</b> مبنية على بيانات منشورة عن الزراعة في مصر (أسعار وتكاليف موسم 2026 من تصريحات جهات زراعية وصحافة متخصصة، وبيانات المياه من إحصاءات <bdi>CAPMAS</bdi> للفترة 2009 إلى 2011). بتمثّل النسب والاتجاهات الحقيقية تقريباً، لكنها مش قياسات حقلية دقيقة.",
"These numbers are <b>average estimates</b> based on published data about agriculture in Egypt (2026 prices and costs from statements by agricultural authorities and specialised press, and water data from <bdi>CAPMAS</bdi> statistics for 2009–2011). They approximate real proportions and trends, but they are not precise field measurements.")}</div>
""", unsafe_allow_html=True)
st.write("")
st.markdown(L("## 🔍 استكشف خيارات تانية", "## 🔍 Explore other options"))
st.markdown(L("جرّب لو المياه قلّت، واعرف قيمة المتر المكعب الإضافي (Dual)، وشوف خطوات الحل بالتفصيل، والبيانات والمصادر.",
              "Try less water, find the value of an extra cubic metre (Dual), and see the solution steps, data and sources."))
tabs = st.tabs([L("📈 لو المياه قلّت؟", "📈 What if water drops?"), L("🔁 الـ Dual (قيمة المياه)", "🔁 Dual (value of water)"),
                L("📋 خطوات الحل", "📋 Solution steps"), L("🧮 النموذج الرياضي", "🧮 Mathematical model"),
                L("🌾 البيانات والمصادر", "🌾 Data & sources"), L("📚 المنهج المستخدم", "📚 Course methods used"),
                L("🛠️ أداة عامة", "🛠️ General tool")])
t_water, t_dual, t_steps, t_model, t_data, t_cur, t_tool = tabs

# ================================================================== WATER ====
with t_water:
    st.subheader(L("لو المياه قلّت؟ تحليل الحساسية", "What if water drops? Sensitivity analysis"))
    st.markdown(L("بنحل النموذج لمستويات مختلفة من المياه، ونشوف التوزيع الأمثل والربح و**سعر المتر المكعب الإضافي** عند كل مستوى. "
                  "الخط الرأسي الأحمر هو مستوى المياه الحالي في المدخلات.",
                  "We solve the model for different water levels and see the optimal allocation, the profit and **the price of one extra cubic metre** at each level. "
                  "The red dashed vertical line is the current water level from your inputs."))
    lo, hi = st.slider(L("نطاق المياه المتاحة (م³)", "Water range (m³)"), 250000, 600000, (320000, 480000), step=10000)
    sweep = water_sweep(params, float(lo), float(hi), 16).dropna()
    if sweep.empty:
        st.warning(L("مفيش حل ممكن في النطاق ده.", "No feasible solution in this range."))
    else:
        rule = alt.Chart(pd.DataFrame({"w": [float(S.water)]})).mark_rule(color="#e74c3c", strokeDash=[6, 4], size=2).encode(x="w:Q")
        long = sweep.melt(id_vars="water", value_vars=["cotton", "rice", "maize"], var_name="crop", value_name="feddan")
        long["crop_n"] = long["crop"].map(dict(zip(["cotton", "rice", "maize"], CN)))
        w_title = L("المياه المتاحة (م³)", "Available water (m³)")
        st.markdown(L("##### التوزيع الأمثل للمساحة مع تغيّر المياه", "##### Optimal land allocation as water changes"))
        area = alt.Chart(long).mark_area(opacity=0.85).encode(
            x=alt.X("water:Q", title=w_title), y=alt.Y("feddan:Q", title=UNIT, stack="zero"),
            color=alt.Color("crop_n:N", scale=SCALE, legend=alt.Legend(title=None, orient="top")),
            tooltip=["crop_n", alt.Tooltip("water:Q", format=",.0f"), alt.Tooltip("feddan:Q", format=".1f")])
        show((area + rule).properties(height=320))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(L("##### أقصى ربح (جنيه)", "##### Maximum profit (EGP)"))
            line = alt.Chart(sweep).mark_line(point=True, color="#2BB673", strokeWidth=3).encode(
                x=alt.X("water:Q", title=w_title), y=alt.Y("profit:Q", title="Z", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("water:Q", format=",.0f"), alt.Tooltip("profit:Q", format=",.0f")])
            show((line + rule).properties(height=280))
        with c2:
            st.markdown(L("##### سعر المتر المكعب الإضافي (جنيه/م³) = الـ Dual", "##### Price of one extra m³ (EGP/m³) = the Dual"))
            line = alt.Chart(sweep).mark_line(point=True, color="#F2B134", strokeWidth=3).encode(
                x=alt.X("water:Q", title=w_title), y=alt.Y("shadow:Q", title=L("جنيه/م³", "EGP/m³")),
                tooltip=[alt.Tooltip("water:Q", format=",.0f"), alt.Tooltip("shadow:Q", format=".2f")])
            show((line + rule).properties(height=280))
        st.markdown(f"""<div class="card">{L("كل ما المياه تقل، <b>الأرز بيتقلّص</b> وبتحل محله الذرة لأنها أقل استهلاكاً للمياه. وعندما تكون المياه أكتر من احتياج الخطة المثلى، <b>سعر المتر الإضافي بيبقى صفر</b> لأن المياه مش هي القيد المانع.",
        "As water decreases, <b>rice shrinks</b> and maize replaces it because maize uses less water. When water exceeds what the optimal plan needs, <b>the price of an extra m³ is zero</b> because water is not the binding constraint.")}</div>""",
                    unsafe_allow_html=True)
        st.dataframe(sweep.rename(columns={"water": L("المياه", "Water"), "cotton": CN[0], "rice": CN[1], "maize": CN[2],
                                           "profit": L("الربح", "Profit"), "shadow": L("سعر الظل", "Shadow price")}).round(2),
                     hide_index=True, width="stretch")

# ================================================================== DUAL =====
with t_dual:
    st.subheader(L("الـ Dual وتفسيره الاقتصادي (Lecture 6)", "The Dual and its economic meaning (Lecture 6)"))
    st.markdown(L("بنحوّل المشكلة (Primal) لمشكلتها المقابلة (Dual) بقواعد المحاضرة 6، وبنحلها بنفس Simplex/Big-M.",
                  "We convert the problem (Primal) into its opposite problem (Dual) with the rules of Lecture 6, and solve it with the same Simplex / Big-M."))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Primal**")
        st.code(lp_text(model, "x"))
    with c2:
        st.markdown("**Dual**")
        st.code(lp_text(dual_model, "y"))
    if res["case"] in ("unique", "multiple") and dual_res["case"] in ("unique", "multiple"):
        zp, wd = float(res["z"]), float(dual_res["z"])
        ok = abs(zp - wd) < 1e-6
        m = st.columns(3)
        m[0].metric("Z (Primal)", f"{zp:,.0f}")
        m[1].metric("W (Dual)", f"{wd:,.0f}")
        m[2].metric(L("متساويين؟", "Equal?"), L("✅ نعم", "✅ Yes") if ok else L("❌ لا", "❌ No"))
        st.caption(L("نظرية الـ Duality: قيمة الهدف عند الحل الأمثل للـ Primal تساوي قيمتها للـ Dual.",
                     "Duality theorem: at the optimum the Primal and Dual objective values are equal."))
        y = [float(v) for v in dual_res["x"]]
        meaning = [
            ("y1", L("الأرض", "Land"), L("قيمة فدان إضافي من الأرض (جنيه/فدان)", "Value of one extra feddan of land (EGP/feddan)")),
            ("y2", L("المياه", "Water"), L("قيمة متر مكعب إضافي من المياه (جنيه/م³)", "Value of one extra cubic metre of water (EGP/m³)")),
            ("y3", L("حد الأرز", "Rice limit"), L("قيمة رفع حد مساحة الأرز فدان واحد (جنيه)", "Value of raising the rice limit by one feddan (EGP)")),
            ("y4", L("حد القطن", "Cotton limit"), L("قيمة رفع حد مساحة القطن فدان واحد (جنيه)", "Value of raising the cotton limit by one feddan (EGP)")),
            ("y5", L("حد أدنى للذرة", "Maize minimum"), L("أثر رفع الحد الأدنى للذرة فدان واحد على الربح (جنيه)", "Effect on profit of raising the maize minimum by one feddan (EGP)")),
        ]
        table = pd.DataFrame({L("المتغير", "Variable"): [m_[0] for m_ in meaning],
                              L("المورد/القيد", "Resource / constraint"): [m_[1] for m_ in meaning],
                              L("القيمة", "Value"): [round(v, 3) for v in y],
                              L("المعنى", "Meaning"): [m_[2] for m_ in meaning]})
        st.dataframe(table, hide_index=True, width="stretch")
        if y[1] < 1e-9:
            summary = L("المياه هنا مش قيد مانع، فسعرها صفر.", "Water is not a binding constraint here, so its price is zero.")
        else:
            summary = L("ده معناه إن أي مشروع لتوفير المياه (ري حديث مثلاً) بيستاهل لو تكلفة توفير المتر أقل من الرقم ده.",
                        "This means any water-saving project (e.g. modern irrigation) is worthwhile if saving one cubic metre costs less than this number.")
        st.markdown(f"""<div class="card"><b>{L("الخلاصة", "Summary")}:</b> {L("المتر المكعب الإضافي من المياه قيمته حوالي", "One extra cubic metre of water is worth about")} <b>{y[1]:.2f} {EGP}</b> {L("عند الوضع الحالي.", "in the current situation.")}
{summary}
<br>{L("القيمة الصفر لقيد معناها إنه مش مانع للتحسين، والقيمة الموجبة معناها إن تخفيفه بيزوّد الربح.",
        "A zero value means the constraint is not holding back the profit; a positive value means relaxing it increases profit.")}</div>""",
                    unsafe_allow_html=True)
    else:
        st.warning(L("الـ Primal أو الـ Dual مالهمش حل أمثل بالأرقام الحالية.", "The Primal or the Dual has no optimal solution with the current numbers."))
    with st.expander(L("جداول حل الـ Dual (Big-M)", "Dual solution tables (Big-M)")):
        for n in dual_res["notes"]:
            st.markdown(f"- {n}")
        for t in dual_res["tables"]:
            st.markdown(f"**{t['title']}**")
            st.dataframe(t["df"], width="stretch")

# ================================================================== STEPS ====
with t_steps:
    st.subheader(L("الحل بطريقة Simplex / Big-M (Lecture 4 و5 و6)", "Solving with Simplex / Big-M (Lectures 4, 5, 6)"))
    case = res["case"]
    labels_case = {"unique": L("حل أمثل وحيد (Unique optimal)", "Unique optimal solution"),
                   "multiple": L("حلول مثلى متعددة (Multiple optimal)", "Multiple optimal solutions"),
                   "multiple-unbounded": L("حلول مثلى متعددة وممتدة", "Multiple optimal solutions (unbounded edge)"),
                   "infeasible": L("غير ممكن (Infeasible)", "Infeasible"),
                   "unbounded": L("غير محدود (Unbounded)", "Unbounded"), "stopped": L("توقف الحل", "Stopped")}
    (st.success if case in OK_CASES else st.error)(L("نوع الحل", "Solution type") + f": {labels_case[case]}")
    st.caption(L("العمود الأزرق = المتغير الداخل، الصف الأصفر = المتغير الخارج، الخلية البرتقالية = العنصر المحوري (pivot).",
                 "Blue column = entering variable, yellow row = leaving variable, orange cell = the pivot."))
    for n in res["notes"]:
        st.markdown(f"- {n}")
    for t in res["tables"]:
        st.markdown(f"**{t['title']}**")
        df = t["df"]
        if t["hl"] is not None:
            col, row = t["hl"]

            def paint(data, col=col, row=row):
                out = pd.DataFrame("", index=data.index, columns=data.columns)
                out[col] = "background-color:#cfe8ff; color:#111"
                if row is not None:
                    out.loc[row, :] = "background-color:#fff3c4; color:#111"
                    out.loc[row, col] = "background-color:#ffb347; font-weight:bold; color:#111"
                return out

            st.dataframe(df.style.apply(paint, axis=None), width="stretch")
        else:
            st.dataframe(df, width="stretch")
        for n in t["notes"]:
            st.markdown(f"<div style='direction:ltr;text-align:left;font-size:0.92rem'>• {n}</div>", unsafe_allow_html=True)
        st.write("")

# ================================================================== MODEL ====
with t_model:
    st.subheader(L("صياغة النموذج الرياضي (Lecture 1 و2)", "The mathematical model (Lectures 1 and 2)"))
    st.markdown(L("**متغيرات القرار:** عدد الفدادين من كل محصول.", "**Decision variables:** the number of feddans of each crop."))
    st.latex(r"x_1=\text{cotton (feddan)},\quad x_2=\text{rice (feddan)},\quad x_3=\text{maize (feddan)}")
    st.markdown(L("**دالة الهدف:** تعظيم صافي الربح.", "**Objective:** maximise the net profit."))
    st.latex(rf"\max Z = {S.p_cot:,.0f}\,x_1 + {S.p_rice:,.0f}\,x_2 + {S.p_maize:,.0f}\,x_3")
    st.markdown(L("**القيود:**", "**Constraints:**"))
    st.latex(rf"""\begin{{aligned}}
x_1+x_2+x_3 &\le {S.land:,.0f} &&\text{{(land)}}\\
{S.w_cot:,.0f}\,x_1+{S.w_rice:,.0f}\,x_2+{S.w_maize:,.0f}\,x_3 &\le {S.water:,.0f} &&\text{{(water, m}}^3\text{{)}}\\
x_2 &\le {S.rice_cap:,.0f} &&\text{{(rice area limit)}}\\
x_1 &\le {S.cot_cap:,.0f} &&\text{{(cotton cap)}}\\
x_3 &\ge {S.maize_min:,.0f} &&\text{{(maize minimum)}}\\
x_1,x_2,x_3 &\ge 0
\end{{aligned}}""")
    st.markdown(L("""
- قيد **الأرض** والمياه: موارد محدودة (نوع ≤).
- قيد **الأرز**: بيمثل التقييد الرسمي لمساحات الأرز بسبب استهلاكه العالي للمياه.
- قيد **الذرة (≥)**: بيمثل الحاجة الغذائية والعلفية. وجوده بيخلّي المسألة بحاجة لـ <bdi>Big-M</bdi> لأن القيد من نوع ≥.
""", """
- **Land** and **water** constraints: limited resources (type ≤).
- **Rice** constraint: represents the official limit on rice area because of its high water use.
- **Maize (≥)** constraint: represents food and feed needs. Because it is a ≥ constraint, the problem needs the <bdi>Big-M</bdi> method.
"""), unsafe_allow_html=True)
    with st.expander(L("شكل النموذج كنص (زي المحاضرات)", "The model as text (as in the lectures)")):
        st.code(lp_text(model, "x"))

# ================================================================== DATA =====
with t_data:
    st.subheader(L("البيانات المستخدمة (للفدان، بدون إيجار الأرض)", "Data used (per feddan, excluding land rent)"))
    data = pd.DataFrame({
        L("المحصول", "Crop"): CN,
        L("الإنتاجية المرجعية", "Reference yield"): [
            L("6.5 إلى 7 قنطار (مستهدف رسمي)، وحقلياً 8 إلى 12", "6.5 to 7 qintars (official target); 8 to 12 in the field"),
            L("حوالي 4 طن", "about 4 tonnes"), L("3.5 إلى 4 طن", "3.5 to 4 tonnes")],
        L("السعر المرجعي 2026", "Reference price 2026"): [
            L("حوالي 10,000 إلى 10,800 جنيه/قنطار (مزادات الدلتا)", "about 10,000 to 10,800 EGP/qintar (Delta auctions)"),
            L("13,700 إلى 14,000 جنيه/طن شعير رفيع", "13,700 to 14,000 EGP/tonne (thin paddy)"),
            L("حوالي 1,850 جنيه/أردب (140 كجم)", "about 1,850 EGP/ardeb (140 kg)")],
        L("التكلفة المرجعية", "Reference cost"): [
            L("حوالي 55 ألف (تقدير مزارعين)", "about 55k (farmers' estimate)"), L("17 إلى 20 ألف", "17k to 20k"),
            L("13 إلى 16 ألف", "13k to 16k")],
        L("صافي الربح المستخدم", "Net profit used"): [f"{S.p_cot:,.0f}", f"{S.p_rice:,.0f}", f"{S.p_maize:,.0f}"],
        L("المياه م³/فدان", "Water m³/feddan"): [f"{S.w_cot:,.0f}", f"{S.w_rice:,.0f}", f"{S.w_maize:,.0f}"],
    })
    st.dataframe(data, hide_index=True, width="stretch")
    per_feddan = pd.DataFrame({"crop": CN, "net": [S.p_cot, S.p_rice, S.p_maize]})
    per_m3 = pd.DataFrame({"crop": CN, "v": [S.p_cot / S.w_cot, S.p_rice / S.w_rice, S.p_maize / S.w_maize]})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(L("##### صافي ربح الفدان (جنيه)", "##### Net profit per feddan (EGP)"))
        show(alt.Chart(per_feddan).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("crop:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("net:Q", title=None),
            color=alt.Color("crop:N", scale=SCALE, legend=None),
            tooltip=["crop", alt.Tooltip("net:Q", format=",.0f")]).properties(height=260))
    with c2:
        st.markdown(L("##### الربح لكل متر مكعب مياه (جنيه/م³)", "##### Profit per cubic metre of water (EGP/m³)"))
        show(alt.Chart(per_m3).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("crop:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("v:Q", title=None),
            color=alt.Color("crop:N", scale=SCALE, legend=None),
            tooltip=["crop", alt.Tooltip("v:Q", format=".2f")]).properties(height=260))
    st.markdown(f"""<div class="card">{L("الأرز أعلى ربحاً للفدان لكنه الأقل كفاءة في استخدام المياه، وده السبب في إن المياه المحدودة هي اللي بتحدد توزيع المحاصيل.",
        "Rice has the highest profit per feddan but the lowest efficiency in water use, which is why limited water is what determines the crop mix.")}</div>""",
                unsafe_allow_html=True)
    with st.expander(L("📎 المصادر وملاحظات الدقة", "📎 Sources and accuracy notes")):
        st.markdown(L("""
- **الأرز (إنتاجية وسعر وتكلفة وصافي المالك):** تصريحات د. بسيوني زايد، رئيس قسم بحوث الأرز بمركز البحوث الزراعية، نوفمبر 2026 (مصراوي، شوف نيوز). تقدير آخر أقل (صافي حوالي 25 ألف) في فيتو، وتقدير تكلفة أعلى (حوالي 40 ألف) من شعبة الأرز.
- **القطن (مستهدف الإنتاجية):** وزارة الزراعة، موسم 2026/2027 (اليوم السابع). الإنتاجية الحقلية 8 إلى 12 قنطار من مديريات الشرقية والمنوفية. أسعار المزادات: الشرقية والمنوفية أكتوبر ونوفمبر 2026. تكلفة 55 ألف: تقدير مزارعين (مش رقم رسمي).
- **الذرة:** أسعار الأردب (أجري توداي 2026)، إنتاجية وتكلفة (دراسات جدوى منشورة)، وصافي 15 إلى 20 ألف شامل الإيجار (مديرية زراعة المنيا).
- **المياه:** Shafik (2016), *Economic analysis and allocation of water resources among competing crops in Egypt*, Global Journal of Agricultural Economics and Econometrics، ببيانات CAPMAS ووزارة الزراعة 2009 إلى 2011. بعض المصادر الحديثة بتقول إن أصناف الأرز المبكرة بتحتاج مياه أقل.
- **حدود مساحة الأرز:** 1,074,200 فدان في 2025/26 (OECD/USDA)، وفي مصدر آخر 724,200 فدان بقرار وزاري 32 لسنة 2026. الرقمين مختلفين فراجعوا القرار الأصلي.
- **حدود النموذج (أرز 40 وقطن 20 وذرة 40 كحد أدنى):** افتراضات للنمذجة. حد الأرز مبني تقريباً على نسبته بين المحاصيل التلاتة في نمط الزراعة الفعلي 2009 إلى 2011 (حوالي 41%)، وحد القطن تقدير مش مصدره رقم رسمي.
""", """
- **Rice (yield, price, cost, owner's net):** statements by Dr. Bassiouni Zayed, head of the Rice Research Department at the Agricultural Research Center, November 2026 (Masrawy, Shof News). A lower estimate (net about 25k) appeared in Vetogate, and a higher cost estimate (about 40k) came from the rice division.
- **Cotton (yield target):** Ministry of Agriculture, 2026/2027 season (Youm7). Field yields of 8 to 12 qintars from the Sharqia and Menoufia directorates. Auction prices: Sharqia and Menoufia, October–November 2026. The 55k cost is a farmers' estimate (not an official figure).
- **Maize:** ardeb prices (Agri Today 2026), yield and cost from published feasibility studies, and net of 15k to 20k including rent (Minya agriculture directorate).
- **Water:** Shafik (2016), *Economic analysis and allocation of water resources among competing crops in Egypt*, Global Journal of Agricultural Economics and Econometrics, using CAPMAS and Ministry of Agriculture data for 2009–2011. Some recent sources say early-maturing rice varieties need less water.
- **Rice area limits:** 1,074,200 feddans in 2025/26 (OECD/USDA); another source gives 724,200 feddans under Ministerial Decree 32 of 2026. The two figures differ, so check the original decree.
- **Model limits (rice 40, cotton 20, maize minimum 40):** modelling assumptions. The rice limit is loosely based on its share among the three crops in the actual 2009–2011 cropping pattern (about 41%); the cotton limit is an estimate, not an official figure.
"""))

# ================================================================== COURSE ===
with t_cur:
    st.subheader(L("إيه اللي اتطبّق من المنهج؟", "What from the course is applied?"))
    curriculum = pd.DataFrame([
        (L("Lecture 1 و2", "Lectures 1 & 2"), L("صياغة النموذج: متغيرات القرار، دالة الهدف، القيود", "Modelling: decision variables, objective function, constraints"),
         L("تاب «النموذج الرياضي»", "“Mathematical model” tab")),
        ("Lecture 3", L("أنواع الحلول: unique / multiple / unbounded / infeasible", "Solution types: unique / multiple / unbounded / infeasible"),
         L("الكود بيكتشف النوع ويعرضه في تاب «خطوات الحل»", "The code detects the type and shows it in the “Solution steps” tab")),
        ("Lecture 4", L("Simplex: slack، المتغير الداخل والخارج، اختبار النسبة (ratio test)", "Simplex: slack variables, entering/leaving variable, ratio test"),
         L("الجداول المتتابعة في تاب «خطوات الحل»", "The successive tableaus in the “Solution steps” tab")),
        ("Lecture 5", L("الحالات الخاصة: حلول متعددة (صفر في صف Z لمتغير غير أساسي)، unbounded، degeneracy", "Special cases: multiple optima (zero in the Z row for a non-basic variable), unbounded, degeneracy"),
         L("ملاحظات تحت كل جدول", "Notes under each tableau")),
        (L("Lecture 5 و6", "Lectures 5 & 6"), L("Big-M: surplus + artificial variable، التخلص من M في صف Z", "Big-M: surplus + artificial variable, eliminating M from the Z row"),
         L("قيد الذرة (≥) والـ Dual", "The maize (≥) constraint and the Dual")),
        ("Lecture 6", L("Duality: قواعد التحويل من Primal لـ Dual، ونظرية Z = W", "Duality: Primal-to-Dual conversion rules and the theorem Z = W"),
         L("تاب «الـ Dual» وجدول القيود في صفحة النتيجة", "The “Dual” tab and the constraints table on the result page")),
    ], columns=[L("المحاضرة", "Lecture"), L("الفكرة", "Idea"), L("فين في التطبيق", "Where in the app")])
    st.dataframe(curriculum, hide_index=True, width="stretch")
    st.markdown(L("""
- **مفيش مكتبة حل جاهزة:** كل الحل مكتوب بإيدينا بخوارزميات المحاضرات (Fractions عشان الجداول تطلع كسور زي الشرائح). Streamlit وpandas وaltair بس للعرض.
- **الأرقام الكسرية في الفدادين:** مقبولة هنا لأن المساحة قيمة مستمرة (ينفع نص فدان). لو قيود تانية احتاجت أعداد صحيحة بنستخدم Integer Programming (Lecture 8).
- **للتوسّع:** لو أضفنا قيد جديد على الحل الأمثل (مثلاً حد جديد للمياه) نقدر نكمل بـ Dual Simplex (Lecture 7).
""", """
- **No ready-made solver:** the whole solution is written by us with the lecture algorithms (using Fractions so the tableaus show fractions like the slides). Streamlit, pandas and altair are used only for display.
- **Fractional feddans:** acceptable here because area is a continuous quantity (half a feddan is fine). If other constraints needed whole numbers we would use Integer Programming (Lecture 8).
- **Extension:** if we add a new constraint to the optimal solution (for example a new water limit) we can continue with the Dual Simplex (Lecture 7).
"""))

# ================================================================== TOOL =====
with t_tool:
    st.subheader(L("أداة عامة: حل أي مسألة LP أو تحويلها لـ Dual", "General tool: solve any LP or convert it to its Dual"))
    st.markdown(L("اكتب أي مسألة بنفس شكل أمثلة المحاضرات.", "Enter any problem in the same format as the lecture examples."))
    g1, g2 = st.columns([1, 2])
    with g1:
        gkind = st.radio(L("نوع المسألة", "Problem type"), ["max", "min"], horizontal=True)
        gobj = st.text_input(L("معاملات دالة الهدف", "Objective coefficients"), "2 3")
        gvs = st.text_input(L("إشارات المتغيرات (>=0 أو <=0 أو urs) أو اتركها فاضية", "Variable signs (>=0, <=0 or urs), or leave empty"), "")
    with g2:
        gcons = st.text_area(L("القيود (قيد في كل سطر: المعاملات ثم العلامة ثم الطرف الأيمن)",
                               "Constraints (one per line: coefficients, then the sign, then the right-hand side)"),
                             "1 -1 >= 4\n1 0 <= 3", height=130)
    b1, b2 = st.columns(2)
    do_solve = b1.button(L("حل بـ Simplex / Big-M", "Solve with Simplex / Big-M"), type="primary", width="stretch")
    do_dual = b2.button(L("حوّل لـ Dual", "Convert to Dual"), width="stretch")
    if do_solve or do_dual:
        try:
            c = [F(t) for t in gobj.split()]
            n = len(c)
            A, signs, b = [], [], []
            for line in gcons.strip().splitlines():
                parts = line.replace("≤", "<=").replace("≥", ">=").split()
                assert len(parts) == n + 2 and parts[n] in ("<=", ">=", "=")
                A.append([F(t) for t in parts[:n]])
                signs.append(parts[n])
                b.append(F(parts[n + 1]))
            vs = gvs.split() or [">=0"] * n
            assert len(vs) == n and all(s in (">=0", "<=0", "urs") for s in vs)
            gp = dict(kind=gkind, c=c, A=A, signs=signs, b=b, vsign=vs)
        except Exception:
            st.error(L("الصيغة غلط. مثال للقيد: 1 -1 >= 4  (المعاملات ثم العلامة ثم الرقم).",
                       "Wrong format. Example constraint: 1 -1 >= 4  (coefficients, then the sign, then the number)."))
            gp = None
        if gp:
            st.code(lp_text(gp, "x"))
            if do_dual:
                st.markdown(L("**الـ Dual:**", "**The Dual:**"))
                st.code(lp_text(to_dual(gp), "y"))
            if do_solve:
                gres = solve_simplex(gp)
                msg = {"unique": L("حل أمثل وحيد", "Unique optimal solution"), "multiple": L("حلول مثلى متعددة", "Multiple optimal solutions"),
                       "multiple-unbounded": L("حلول مثلى متعددة وممتدة", "Multiple optimal solutions (unbounded edge)"),
                       "unbounded": L("Unbounded: الهدف بيتحسّن بلا حد", "Unbounded: the objective improves without limit"),
                       "infeasible": L("Infeasible: مفيش حل ممكن", "Infeasible: no feasible solution"),
                       "stopped": L("توقف الحل", "Stopped")}[gres["case"]]
                (st.success if gres["x"] is not None else st.error)(msg)
                if gres["x"] is not None:
                    st.write({f"x{j + 1}": num(v) for j, v in enumerate(gres["x"])} | {"Z": num(gres["z"])})
                    if gres["alt_x"] is not None:
                        st.write(L("حل أمثل تاني:", "Another optimal solution:"), {f"x{j + 1}": num(v) for j, v in enumerate(gres["alt_x"])})
                for n_ in gres["notes"]:
                    st.markdown(f"- {n_}")
                for t in gres["tables"]:
                    st.markdown(f"**{t['title']}**")
                    st.dataframe(t["df"], width="stretch")
                    for n_ in t["notes"]:
                        st.markdown(f"<div style='direction:ltr;text-align:left;font-size:0.92rem'>• {n_}</div>",
                                    unsafe_allow_html=True)

page_footer()
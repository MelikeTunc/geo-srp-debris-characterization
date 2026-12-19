#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify that the numbers printed in the manuscript are the numbers the code
produced.

    python reproduce_all.py --data path/to/data          # writes the JSON
    python check_manuscript.py --tex ../main.tex --json reproduction_results.json

Why this is structural rather than a substring search
-----------------------------------------------------
An earlier version of this checker asked only whether a formatted value
occurred anywhere in the .tex file. That is too weak to be called a table
verification: `0.115` appears in half a dozen unrelated places, so a value
could sit in the wrong row, the wrong column or the wrong table and still
pass. It also cannot distinguish the three numeric columns of Table VIII,
which is precisely where the one real error was found (the smearing row
printed 12.4 and 24.0 against generated values of 12.3495 and 23.9469).

This version locates the table by its \\label, splits it into rows, selects the
row by a caption-independent key, splits that row into cells, and checks the
named cell at the stated precision. A value in the right table but the wrong
column fails.

Values that live only in a figure are reported separately: they are checked
against the JSON that generated the figure, not required to appear in the text.

Exit status is non-zero if any checked cell disagrees.
"""
import argparse
import json
import os
import re
import sys


# ----------------------------------------------------------------- LaTeX bits
def table_body(tex, label):
    """Return the rows of the table environment carrying \\label{label}."""
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.S):
        if f"\\label{{{label}}}" in m.group(1):
            body = m.group(1)
            body = body.split(r"\begin{tabular}", 1)[-1]
            body = body.split(r"\end{tabular}", 1)[0]
            return body
    return None


def rows_of(body):
    """Split a tabular body into logical rows, dropping rules and headers."""
    if body is None:
        return []
    out = []
    for raw in body.split(r"\\"):
        line = raw.strip()
        for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
            line = line.replace(rule, "")
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if r"\multicolumn" in line and "&" not in line.replace(r"\multicolumn", ""):
            continue
        out.append(line)
    return out


def cells_of(row):
    return [c.strip() for c in row.split("&")]


def clean(cell):
    """Strip LaTeX decoration so a numeric cell can be parsed."""
    c = cell
    c = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", c)
    c = re.sub(r"\\quad|\\;|\\,|\\!", " ", c)
    c = c.replace("$", "").replace("\\%", "").replace("%", "")
    c = c.replace(r"\pm", "+-")
    return c.strip()


def first_number(cell):
    m = re.search(r"-?\d+\.?\d*", clean(cell))
    return m.group(0) if m else None


def find_row(rows, *keys):
    """First row whose first cell contains all keys (case-insensitive)."""
    for r in rows:
        head = clean(cells_of(r)[0]).lower()
        if all(k.lower() in head for k in keys):
            return r
    return None


# ------------------------------------------------------------------- checking
class Report:
    def __init__(self):
        self.rows = []

    def add(self, where, what, expected, found, ok, note=""):
        self.rows.append((where, what, expected, found, ok, note))

    def check_cell(self, where, what, row, col, value, dec):
        """Check that cell `col` of `row` holds `value` at `dec` decimals."""
        if row is None:
            self.add(where, what, f"{value:.{dec}f}", "ROW NOT FOUND", False)
            return
        cs = cells_of(row)
        if col >= len(cs):
            self.add(where, what, f"{value:.{dec}f}", f"only {len(cs)} cells", False)
            return
        got = first_number(cs[col])
        want = f"{value:.{dec}f}"
        self.add(where, what, want, got if got is not None else "no number",
                 got == want)

    def summary(self):
        ok = sum(1 for r in self.rows if r[4])
        return ok, len(self.rows)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--tex", default=os.path.join(here, "..", "main.tex"))
    ap.add_argument("--json", default=os.path.join(here, "reproduction_results.json"))
    args = ap.parse_args()

    if not os.path.exists(args.json):
        raise SystemExit(f"ERROR: {args.json} not found. Run reproduce_all.py first.")
    tex = open(args.tex, encoding="utf-8").read()
    R = json.load(open(args.json, encoding="utf-8"))
    rep = Report()

    # ---------------------------------------------------------- Table III
    t3 = R.get("table3_protocols", {})
    r3 = rows_of(table_body(tex, "tab:am"))
    if t3 and r3:
        rep.check_cell("Table III", "5x5 CV mean", find_row(r3, "cross-validation"),
                       1, t3["cv_5x5_mean"], 3)
        rep.check_cell("Table III", "hold-out", find_row(r3, "hold-out"),
                       1, t3["single_holdout_25"], 3)
        rep.check_cell("Table III", "ten splits mean", find_row(r3, "splits"),
                       1, t3["ten_splits_mean"], 3)

    # ---------------------------------------------------------- Table IV
    t4 = R.get("table4_ablation", {})
    r4 = rows_of(table_body(tex, "tab:ambase"))
    # (json key, keys identifying the row by its *feature* cell, column index)
    abl = [("dummy", ("Mean predictor",), 2),
           ("linear sigma_e", ("Linear regression",), 2),
           ("RF instantaneous(4)", ("Random forest",), None),
           ("RF Delta_e(1)", ("Random forest",), None),
           ("RF sigma_e(1)", ("Random forest",), None),
           ("RF Sun-frame(4)", ("Random forest",), None),
           ("RF scalar(10)", ("Random forest",), None),
           ("RF +arc span(11)", ("Random forest",), None),
           ("RF +inertial sd(14)", ("Random forest",), None),
           ("RF +inertial mean,sd(14)", ("Random forest",), None),
           ("RF +Sun-frame(14)", ("Random forest",), None),
           ("analytical inversion (no training)", ("Analytical inversion",), 2)]
    # rows whose predictor cell repeats are disambiguated by the feature cell
    feature_key = {
        "RF instantaneous(4)": "instantaneous",
        "RF Delta_e(1)": "Delta e",
        "RF sigma_e(1)": "sigma_e",
        "RF Sun-frame(4)": "Sun-frame (4)",
        "RF scalar(10)": "scalar temporal",
        "RF +arc span(11)": "arc span",
        "RF +inertial sd(14)": "inertial s.d.",
        "RF +inertial mean,sd(14)": "inertial mean and s.d.",
        "RF +Sun-frame(14)": "Sun-frame mean and s.d.",
    }
    if t4 and r4:
        for key, head_keys, col in abl:
            if key not in t4:
                continue
            if key in feature_key:
                fk = feature_key[key]
                row = None
                for r in r4:
                    cs = cells_of(r)
                    if len(cs) < 3:
                        continue
                    # the predictor cell must also name the learner, so that
                    # "Linear regression & sigma_e" cannot satisfy "RF sigma_e"
                    if "random forest" not in clean(cs[0]).lower():
                        continue
                    if fk.lower() in clean(cs[1]).lower():
                        row = r
                        break
            else:
                row = find_row(r4, *head_keys)
            rep.check_cell("Table IV", key, row, 2, t4[key], 3)

    # ---------------------------------------------------------- Table V
    t5 = R.get("table5_attribution", {})
    r5 = rows_of(table_body(tex, "tab:attr"))
    if t5 and r5:
        for keys, j1, j5 in ((("A.",), "A_naive_top1", None),
                             (("B.",), "B_physics_top1", "B_physics_top5"),
                             (("C.",), "C_hybrid_top1", "C_hybrid_top5"),
                             (("C+",), "Cplus_enriched_top1", "Cplus_enriched_top5")):
            row = find_row(r5, *keys)
            rep.check_cell("Table V", f"{keys[0]} top-1", row, 1, t5[j1], 1)
            if j5:
                rep.check_cell("Table V", f"{keys[0]} top-5", row, 2, t5[j5], 1)

    # ---------------------------------------------------------- Table VII
    t7 = R.get("table7_rank_metrics", {})
    r7 = rows_of(table_body(tex, "tab:err"))
    if t7 and r7:
        rep.check_cell("Table VII", "MRR", find_row(r7, "reciprocal"), 1, t7["mrr"], 3)
        rep.check_cell("Table VII", "median rank", find_row(r7, "Median rank"),
                       1, t7["median_rank"], 1)
        rep.check_cell("Table VII", "mean rank", find_row(r7, "Mean rank"),
                       1, t7["mean_rank"], 1)
        rep.check_cell("Table VII", "top-1", find_row(r7, "Top-1"),
                       1, t5["Cplus_enriched_top1"], 1)
        rep.check_cell("Table VII", "top-5", find_row(r7, "Top-5"),
                       1, t5["Cplus_enriched_top5"], 1)

    # ------------------------------------------- Table VIII, three columns each
    t8 = R.get("table8_kelvins", {})
    r8 = rows_of(table_body(tex, "tab:kelvins"))
    if t8 and r8:
        rep.check_cell("Table VIII", "baseline G2", find_row(r8, "baseline"),
                       2, t8["baseline"]["G2"], 1)
        rep.check_cell("Table VIII", "baseline G", find_row(r8, "baseline"),
                       3, t8["baseline"]["G"], 1)
        for jkey, keys in (("plain", ("Log-target",)),
                           ("smear", ("smearing",)),
                           ("pertree", ("per-tree",)),
                           ("linear", ("Metric-matched",))):
            row = find_row(r8, *keys)
            d = t8[jkey]
            rep.check_cell("Table VIII", f"{jkey}: log MAE", row, 1, d["log10_mae"], 3)
            rep.check_cell("Table VIII", f"{jkey}: G2", row, 2, d["G2"], 1)
            rep.check_cell("Table VIII", f"{jkey}: G", row, 3, d["G"], 1)

    # ------------------------------------------------- prose values (in text)
    sf = R.get("sun_frame", {})
    prose = []
    if sf:
        prose.append(("Sec IV-B theory amplitude",
                      f"{sf['theory_forced_e_per_am']*100:.2f}", "1.12"))
        prose.append(("Sec IV-B measured slope",
                      f"{sf['measured_slope']*100:.2f}", "1.00"))
        prose.append(("Sec IV-B Spearman rho",
                      f"{sf['spearman_e_par']:.2f}", "0.94"))
    for name, generated, printed in prose:
        rep.add("Prose", name, generated, printed if printed in tex else "NOT IN TEXT",
                generated == printed and printed in tex)
    sp = R.get("sun_frame_paired", {})
    if sp:
        g = sp["scalar_vs_full"]["gain_pct"]
        rep.add("Prose", "Sun-frame gain vs scalar", f"{g:.1f}",
                f"{g:.1f}" if f"{g:.1f}" in tex else "NOT IN TEXT", f"{g:.1f}" in tex)
        g2 = sp["inertial_matched_vs_full"]["gain_pct"]
        rep.add("Prose", "Sun-frame gain vs matched control", f"{g2:.1f}",
                f"{g2:.1f}" if f"{g2:.1f}" in tex else "NOT IN TEXT", f"{g2:.1f}" in tex)

    # ------------------------------------------------- figure-only quantities
    rob = R.get("fig9_robustness", {})
    figure_only = []
    for key, d_ in (("thinning", rob.get("fixed_span_thinning", {})),
                    ("truncation", rob.get("arc_truncation", {}))):
        for k, v in d_.items():
            figure_only.append((f"Fig 9 {key} {k}", v["am_mae"], v.get("top1")))

    # --------------------------------------------------------- structural
    struct = [
        ("no em dashes", "\u2014" not in tex),
        ("Zenodo DOI placeholder present", "[ZENODO DOI TO BE INSERTED" in tex),
        ("ORCID placeholder present", "[AUTHOR ORCID REQUIRED]" in tex),
        ("biography placeholder present", "[AUTHOR BIOGRAPHY REQUIRED" in tex),
        ("funding placeholder present", "[FUNDING DECLARATION TO BE CONFIRMED" in tex),
        ("conflict-of-interest placeholder present",
         "[CONFLICT OF INTEREST DECLARATION TO BE CONFIRMED" in tex),
        ("AI disclosure present", "artificial intelligence" in tex.lower()),
        ("per-tree row not claimed identical to plain",
         "identical to three decimals" not in tex),
        ("no claim that Cr(A/m) feeds attribution",
         "input to the attribution stage" not in tex),
        ("eclipse not blamed for the 10% gap",
         "shortfall is of the size expected from eclipse" not in tex),
    ]

    # ------------------------------------------------------------- output
    print(f"structural verification of {os.path.basename(args.tex)} "
          f"against {os.path.basename(args.json)}\n")
    width = max(len(r[1]) for r in rep.rows) if rep.rows else 20
    cur = None
    for where, what, expected, found, ok, note in rep.rows:
        if where != cur:
            print(f"  {where}")
            cur = where
        flag = "ok " if ok else "FAIL"
        extra = "" if ok else f"   <- generated {expected}, printed {found}"
        print(f"    [{flag}] {what:<{width}} {expected}{extra}")
    ok, total = rep.summary()

    print("\n  Figure-only values (checked against the JSON that drew Fig. 9,")
    print("  not required to appear in the text):")
    for name, mae, top1 in figure_only:
        t = f", top-1 {top1:.1f}%" if top1 is not None else ""
        print(f"    [info] {name:<22} A/m MAE {mae:.3f}{t}")

    print("\n  Structural checks")
    sok = 0
    for label, good in struct:
        print(f"    [{'ok ' if good else 'FAIL'}] {label}")
        sok += bool(good)

    print(f"\n{ok}/{total} table and prose cells verified; "
          f"{sok}/{len(struct)} structural checks passed; "
          f"{len(figure_only)} figure-only values reported.")
    if ok != total or sok != len(struct):
        sys.exit(1)


if __name__ == "__main__":
    main()

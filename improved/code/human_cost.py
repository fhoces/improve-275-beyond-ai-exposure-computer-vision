"""Cost of the human labour a system would replace (equation 4), the occupation fraction, and the OEWS wage table.

  C_H = sum_{t=0}^{L-1} w * r * v * n / (1+d)^t           w: mean wage of the occupation in the industry,
                                                           r: wage-to-compensation ratio, v: task weight,
                                                           n: workers who do the task
  n_ij = size_i * occ_i,   occ_i = 1 / (10 * lambda_i ** (1/4))      lambda_i: establishments of the firm
"""
import math
import numpy as np
import pandas as pd
from machine_cost import Params, pv_sum


def human_cost(w, v, n, p: Params = Params()):
    """Present value of the compensation paid for the task. Works on numbers or numpy arrays."""
    return p.value_scale * np.asarray(w) * p.wage_to_comp * np.asarray(v) * np.asarray(n) * pv_sum(p.d, p.L)


def occupation_fraction(establishments):
    """occ_i = 1 / (10 * lambda ** 0.25). 10 SOC-6 occupations per establishment (Appendix A.2.2)."""
    return 1.0 / (10.0 * np.asarray(establishments, dtype=float) ** 0.25)


def occupations_in_firm(establishments):
    """Number of occupations the formula implies: 10 * lambda ** 0.25 (35,000 establishments give 136.8)."""
    return 10.0 * np.asarray(establishments, dtype=float) ** 0.25


def workers(size, establishments):
    """n_ij = size_i * occ_i (the same for every occupation of the firm: the paper's own assumption)."""
    return np.asarray(size, dtype=float) * occupation_fraction(establishments)


SECTOR = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}


def clean_naics(code):
    """One way to write a code in both tables: no zeros at the end (OEWS writes 311100 for 3111), sectors as 31-33, 44-45
    and 48-49, "00" for the whole economy (SUSB writes "--"). A grouped OEWS code (with a letter) is refused."""
    c = str(code).strip()
    if c == "--" or c.strip("0") == "":
        return "00"
    if c in SECTOR.values():
        return c
    if not c.isdigit():
        raise ValueError(f"NAICS code {c!r}: replace a grouped code by the codes it holds, or leave it out")
    return c.rstrip("0") if len(c.rstrip("0")) >= 2 else c[:2]


def sector_of(code):
    return code if "-" in code else SECTOR.get(code[:2], code[:2])


def parent_naics(code, codes):
    """Longest proper prefix of a NAICS code that is itself a code of the table (31, 32 and 33 belong to the sector 31-33, and
    so on); None for a top code."""
    if "-" in code:
        return None
    for k in range(len(code) - 1, 1, -1):
        if code[:k] in codes:
            return code[:k]
    return sector_of(code) if sector_of(code) != code and sector_of(code) in codes else None


def leaves(codes):
    """Most detailed codes of a table (codes that are no other code's parent), without the whole-economy row."""
    codes = set(codes)
    has_child = {parent_naics(c, codes) for c in codes}
    return sorted(c for c in codes if c not in has_child and c != "00")


def susb_codes_for(naics, susb_codes):
    """SUSB codes whose firms make up an OEWS industry: the same code, or else the most detailed codes below it. Empty
    when SUSB does not cover the industry (the paper leaves those industries out, footnote 23 of the 2026 version)."""
    if naics in susb_codes:
        return [naics]
    return [c for c in leaves(susb_codes) if c.startswith(naics) or ("-" in naics and sector_of(c) == naics)]


def impute_oews(oews: pd.DataFrame, rule="parent"):
    """OEWS table with columns naics, soc, employment, a_mean. Rows with a missing employment or wage are suppressed
    cells. The paper cites Murphy (1998) and prints no rule; the 2023 thesis of the first author (p. 32) says in words:
    sums from below, then employment distributed from above, and wages taken from above. Switch oews_impute:
      "none"    drop the rows with a missing value
      "parent"  a missing wage becomes the wage of the same occupation in the nearest parent industry that has one;
                a missing employment of a parent becomes the sum of its children when all are known; then, from the top
                down, a missing employment becomes the part of the parent's employment not held by the known children,
                shared equally between the children with a missing value (equal shares are our choice).
    A row that is absent from the table is an occupation that is not in the industry: it is not filled in. Rows that
    still miss a value are dropped; run_chain.py prints how many."""
    df = oews.reset_index(drop=True).copy()
    df["naics"] = df["naics"].astype(str)
    if rule == "parent":
        codes = set(df["naics"])
        key = {(r.naics, r.soc): i for i, r in enumerate(df.itertuples())}
        kids = {}
        for i, r in df.iterrows():
            par = parent_naics(r["naics"], codes)
            j = key.get((par, r["soc"]))
            while par is not None and j is None:          # the nearest parent that has the occupation
                par = parent_naics(par, codes)
                j = key.get((par, r["soc"]))
            if j is not None:
                kids.setdefault(j, []).append(i)
        depth = lambda j: 0 if "-" in df.at[j, "naics"] else len(df.at[j, "naics"])
        for j in sorted(kids, key=depth, reverse=True):   # from below
            if pd.isna(df.at[j, "employment"]) and df.loc[kids[j], "employment"].notna().all():
                df.at[j, "employment"] = df.loc[kids[j], "employment"].sum()
        for j in sorted(kids, key=depth):                 # from above
            emp = df.loc[kids[j], "employment"]
            missing = emp.index[emp.isna()]
            if len(missing) and not pd.isna(df.at[j, "employment"]):
                df.loc[missing, "employment"] = max(df.at[j, "employment"] - emp.sum(), 0.0) / len(missing)
            for i in kids[j]:
                if pd.isna(df.at[i, "a_mean"]):
                    df.at[i, "a_mean"] = df.at[j, "a_mean"]
    elif rule != "none":
        raise ValueError(f"oews_impute {rule!r} unknown")
    return df.dropna(subset=["employment", "a_mean"]).reset_index(drop=True)


def covered_industries(oews: pd.DataFrame, susb_codes):
    """The rows the shares are computed on: the most detailed industries of the OEWS table that SUSB covers."""
    ok = {c for c in leaves(oews["naics"]) if susb_codes_for(c, set(susb_codes))}
    return oews[oews["naics"].isin(ok)].reset_index(drop=True)

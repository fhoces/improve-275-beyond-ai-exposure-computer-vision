"""Imputation of firm sizes (Appendix B, "Imputing Firm Size Data"). Input: the SUSB table, one row per NAICS code and
enterprise size class, with columns naics, lower, upper, firms, establishments, employment (upper empty for the
catch-all class of more than 5,000 employees).

Step 1  each finite class is split into 10 bins with edges equally spaced in the log of the size (our reading, switch
        bin_spacing); firms are shared equally; the
        size of a firm in a bin is the mean of the bin's bounds, scaled so that employment adds up to the class's;
        establishments per firm are the class's average.
Step 2  the catch-all class is split into 30 log-spaced bins from 5,000 to 1,600,000 employees; firms follow a power law
        log10(firms_k) = c + s * log10(size_k) fitted by minimising
            (employment predicted - employment)^2 + 10000 * (firms predicted - firms)^2
        with c >= 0 and s < 0 at the top code, and c and s no larger than the parent's at a child code (so that the
        firms of each bin cannot exceed the parent's). Employment is then corrected to the class's by rescaling sizes.
        SUSB classes a firm by its total employment and counts its employment in the industry only, so the class's
        employment per firm can be below 5,000 in a detailed industry. The fitted number of firms is then below the
        class's; the employment always adds up.
Step 3  sizes are multiplied by 1.07 (growth of the non-farm economy 2020 to 2022).
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from human_cost import parent_naics

ROOT = "00"   # code of the whole non-farm economy in the table (SUSB prints "--")
TOP_LOWER = 5000.0
TOP_UPPER = 1_600_000.0


def _edges(lo, hi, n, spacing="log"):
    if spacing == "log":
        return np.geomspace(lo, hi, n + 1)
    if spacing == "linear":
        return np.linspace(lo, hi, n + 1)
    raise ValueError(f"bin_spacing {spacing!r} unknown")


def split_finite(lower, upper, firms, estabs, employment, n_bins=10, spacing="log"):
    """Split one finite class. Returns arrays size (employees per firm), nfirms, lam (establishments per firm)."""
    lo = max(float(lower), 1.0)
    e = _edges(lo, float(upper), n_bins, spacing)
    mids = (e[:-1] + e[1:]) / 2.0
    nf = np.full(n_bins, firms / n_bins)
    if employment > 0 and firms > 0:
        scale = employment / float((nf * mids).sum())
    else:
        scale = 1.0
    lam = np.full(n_bins, estabs / firms if firms > 0 else 1.0)
    return mids * scale, nf, lam


def fit_top(firms, estabs, employment, parent=None, n_bins=30, spacing="log", weight=10000.0):
    """Split the catch-all class. parent = (c, s) of the parent code or None. Returns size, nfirms, lam, (c, s)."""
    e = _edges(TOP_LOWER, TOP_UPPER, n_bins, spacing)
    mids = (e[:-1] + e[1:]) / 2.0
    lm = np.log10(mids)

    def pred(x):
        return 10.0 ** (x[0] + x[1] * lm)

    def resid(x):
        f = pred(x)
        # the two terms of the loss, both divided by the employment, so that the sum of squares is the paper's loss / E^2
        return np.array([((f * mids).sum() - employment) / employment, weight ** 0.5 * (f.sum() - firms) / employment])

    c_hi = 12.0 if parent is None else parent[0]
    s_hi = -1e-6 if parent is None else min(parent[1], -1e-6)
    best = None
    c0 = float(np.log10(max(firms, 1.0)))
    for s_start in sorted({min(s, s_hi) for s in (-0.5, -1.0, -2.0, -3.0)}):
        x0 = np.array([min(c0 + 2.0, c_hi), s_start])
        res = least_squares(resid, x0, bounds=([0.0, -12.0], [c_hi, s_hi]), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
        if best is None or res.cost < best.cost:
            best = res
    c, s = best.x
    nf = pred(best.x)
    emp = (nf * mids).sum()
    sizes = mids * (employment / emp if emp > 0 else 1.0)   # employment corrected afterwards, firms as fitted
    lam = np.full(n_bins, estabs / firms if firms > 0 else 1.0)
    return sizes, nf, lam, (float(c), float(s))


def impute_table(susb: pd.DataFrame, growth=1.07, spacing="log"):
    """Impute every NAICS code of the table. Returns a table naics, size, nfirms, lam (one row per imputed bin).
    Codes are processed from the shortest, so that a child code can be bounded by its parent's fit."""
    susb = susb.copy()
    susb["naics"] = susb["naics"].astype(str)
    codes = sorted(set(susb["naics"]), key=lambda c: (0 if "-" in c or c == ROOT else len(c), c))
    cs = set(codes)
    fits = {}
    out = []
    for code in codes:
        g = susb[susb["naics"] == code]
        par = parent_naics(code, cs) or (ROOT if (ROOT in cs and code != ROOT) else None)
        for r in g.itertuples():
            if pd.isna(r.upper):
                if r.firms <= 0 or r.employment <= 0:
                    continue
                parent_fit = fits.get(par) if par is not None else None
                size, nf, lam, fit = fit_top(r.firms, r.establishments, r.employment, parent=parent_fit, spacing=spacing)
                fits[code] = fit
            else:
                if r.firms <= 0:
                    continue
                size, nf, lam = split_finite(r.lower, r.upper, r.firms, r.establishments, r.employment, spacing=spacing)
            out.append(pd.DataFrame({"naics": code, "size": size * growth, "nfirms": nf, "lam": lam}))
    return pd.concat(out, ignore_index=True)

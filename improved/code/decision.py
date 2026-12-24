"""The firm-level decision (equation 1), the share F (equation 2), the jobs share of Figure 4a, and the deployment
levels of section 3.1 (firm, industry group, subsector, sector, nation).

  E_ij = T_j and (C_M_ij < C_H_ij)         attractive when the machine costs less than the human labour
  F    = sum over i, j of E_ij * C_H_ij  /  sum over i, j of C_H_ij       (our reading of the denominator: the
                                                                           words of the paper, see choices.tsv)

C_M = fixed_j + run_factor * v_j * n_ij and C_H = w * r * v_j * n_ij * A, so that
E_ij  <=>  fixed_j < v_j * n_ij * (w * r * A * value_scale - run_factor).

From firms to the economy (our reading): a firm holds 10 * lambda ** (1/4) occupations, not all of them. The workers of an
occupation in an industry are the OEWS employment E_io; they are spread over the firm-size bins in proportion to the bins'
employment. (With every occupation equally likely to be in a firm, the chance that a firm holds it rises with
lambda ** (1/4) and the workers it then has fall with it, so lambda drops out of the weights and stays in n_ij.)
The compensation of vision tasks then adds up to OEWS employment * wage * r * v.
"""
import numpy as np
import pandas as pd
from machine_cost import Params, class_count, class_probability, task_fixed_cost, pv_sum
from human_cost import workers, covered_industries, susb_codes_for, sector_of


def build_tasks(vision, survey, bounds, types, weights, soc_map, p: Params = Params()):
    """One row per vision task j with soc, v, accuracy, p_data, the cost parts that do not depend on the firm.

    vision    columns onet_soc, task_id, dwa_id         (the authors' list of 414 tasks: not published)
    survey    columns task_key, accuracy, data_cost     (survey means: not published)
    bounds    columns task_key, lower, upper            (class bounds: not published)
    types     columns task_key, type                    (0 classification, 1 segmentation: not published)
    task_key  is onet_soc|task_id|dwa_id.
    A task without survey answers gets the mean of the others (the paper does this for 33 tasks, accuracy 92%).
    attrs["dropped"] lists the tasks left out: occupation not kept or not in OEWS, or no task weight in O*NET."""
    t = vision.copy()
    t["dwa_id"] = t["dwa_id"].fillna("").astype(str)
    t["task_id"] = t["task_id"].astype(str)
    t["task_key"] = t["onet_soc"] + "|" + t["task_id"] + "|" + t["dwa_id"]
    all_keys = list(t["task_key"])
    t["soc"] = t["onet_soc"].map(soc_map)
    t = t.dropna(subset=["soc"])
    w = weights.copy()
    w["task_id"] = w["task_id"].astype(str)
    w["dwa_id"] = w["dwa_id"].fillna("").astype(str)
    w = w.groupby(["soc", "task_id", "dwa_id"], as_index=False)["v"].sum()
    t = t.merge(w, on=["soc", "task_id", "dwa_id"], how="inner")
    t = t.merge(survey, on="task_key", how="left").merge(bounds, on="task_key", how="left").merge(types, on="task_key", how="left")
    if t[["lower", "upper"]].isna().any(axis=None):
        raise ValueError("no class bounds for: " + ", ".join(t.loc[t[["lower", "upper"]].isna().any(axis=1), "task_key"]))
    for col in ("accuracy", "data_cost"):
        t[col] = t[col].fillna(t[col].mean())
    t["type"] = t["type"].fillna(0).astype(int)
    fixed = []
    run_factor = 0.0
    for r in t.itertuples():
        k = class_count(r.lower, r.upper, p.class_rule, p.max_classes)
        e = class_probability(k)
        f, run_factor = task_fixed_cost(r.accuracy, e, r.type, r.data_cost, p)
        fixed.append(f)
    t["fixed"] = fixed
    t.attrs["run_factor"] = run_factor
    t.attrs["dropped"] = sorted(set(all_keys) - set(t["task_key"]))
    return t.reset_index(drop=True)


def advantage(fixed, run_factor, v, n, w, p: Params = Params()):
    """E_ij as a boolean array: machine cost below human cost."""
    A = pv_sum(p.d, p.L)
    ch = p.value_scale * np.asarray(w) * p.wage_to_comp * np.asarray(v) * np.asarray(n) * A
    cm = np.asarray(fixed) + run_factor * np.asarray(v) * np.asarray(n)
    return cm < ch


def firm_level(tasks, bins, oews, p: Params = Params()):
    """Deployment at the firm: i is a firm of an imputed size bin of an industry.
    bins: columns naics, size, nfirms, lam (output of firm_sizes.impute_table); oews: imputed OEWS table.
    Returns a dict with the shares and a table by industry."""
    run_factor = tasks.attrs["run_factor"]
    codes = set(bins["naics"])
    o = covered_industries(oews, codes)
    if o.empty:
        raise ValueError("no industry of the OEWS table is in the SUSB table: check how the NAICS codes are written")
    by_soc = {s: g for s, g in tasks.groupby("soc")}
    total_comp = float((o["employment"] * o["a_mean"]).sum() * p.wage_to_comp)
    total_jobs = float(o["employment"].sum())
    jobs_exposed = jobs_attr = tot_cnt = att_cnt = 0.0
    rows = []
    for naics, g in o.groupby("naics"):
        b = bins[bins["naics"].isin(susb_codes_for(naics, codes))]
        size = b["size"].to_numpy()
        n = workers(size, b["lam"].to_numpy())                    # workers of an occupation in a firm of the bin
        share = size * b["nfirms"].to_numpy()
        share = share / share.sum()                               # share of the industry's employment in the bin
        vis = att = 0.0
        for r in g.itertuples():
            tk = by_soc.get(r.soc)
            if tk is None:
                continue
            v = tk["v"].to_numpy()[:, None]
            E = advantage(tk["fixed"].to_numpy()[:, None], run_factor, v, n[None, :], r.a_mean, p)       # tasks x bins
            people = r.employment * share                         # workers of the occupation, by bin
            comp = r.a_mean * p.wage_to_comp * v * people[None, :]          # yearly compensation
            vis += comp.sum(); att += (comp * E).sum()
            jobs_exposed += r.employment
            jobs_attr += (people * E.any(axis=0)).sum()
            firms = np.divide(people, n, out=np.zeros_like(people), where=n > 0)     # firms that hold the occupation
            tot_cnt += firms.sum() * len(tk); att_cnt += (firms[None, :] * E).sum()
        rows.append((naics, vis, att))
    out = pd.DataFrame(rows, columns=["naics", "vision_comp", "attractive_comp"])
    vision_comp, attractive_comp = float(out["vision_comp"].sum()), float(out["attractive_comp"].sum())
    nan = float("nan")
    if p.f_rule == "compensation":
        F = attractive_comp / vision_comp if vision_comp > 0 else nan
    elif p.f_rule == "count":
        F = float(att_cnt / tot_cnt) if tot_cnt > 0 else nan
    else:
        raise ValueError(f"f_rule {p.f_rule!r} unknown")
    return dict(
        F=F,
        vision_comp=vision_comp, attractive_comp=attractive_comp,
        vision_share_of_compensation=vision_comp / total_comp, attractive_share_of_compensation=attractive_comp / total_comp,
        exposed_share_of_jobs=jobs_exposed / total_jobs, attractive_share_of_jobs=float(jobs_attr / total_jobs),
        jobs_ratio=float(jobs_attr / jobs_exposed) if jobs_exposed > 0 else nan,
        by_industry=out,
    )


def scope_level(tasks, oews, susb_codes, prefix_len, p: Params = Params()):
    """Deployment at a scope larger than the firm: prefix_len 4 (industry group), 3 (subsector), 2 (sector) or None (nation).
    i is the scope: one system serves the whole scope, so n is the number of workers of the occupation in the scope (OEWS
    employment of the same industries as in firm_level) and w their mean wage."""
    o = covered_industries(oews, susb_codes).copy()
    if prefix_len is None:
        o["scope"] = "all"
    elif prefix_len == 2:
        o["scope"] = o["naics"].map(sector_of)
    else:
        o["scope"] = [c if "-" in c else c[:prefix_len] for c in o["naics"]]
    o["pay"] = o["employment"] * o["a_mean"]
    g = o.groupby(["scope", "soc"], as_index=False)[["employment", "pay"]].sum()
    g = g[g["employment"] > 0].copy()
    g["w"] = g["pay"] / g["employment"]
    m = tasks.merge(g, on="soc", how="inner")
    E = advantage(m["fixed"].to_numpy(), tasks.attrs["run_factor"], m["v"].to_numpy(), m["employment"].to_numpy(), m["w"].to_numpy(), p)
    comp = (m["w"] * p.wage_to_comp * m["v"] * m["employment"]).to_numpy()          # yearly compensation
    return dict(F=float((comp * E).sum() / comp.sum()) if comp.sum() > 0 else float("nan"),
                vision_comp=float(comp.sum()), attractive_comp=float((comp * E).sum()))

"""Task weights v_j, the O*NET-SOC to SOC rule, and Table B.1 of the paper.

v_j = (Phi_Y(j) / q_Y(j)) / sum over the O*NET tasks Q of the occupation of Phi_Q
with Phi the O*NET Task Importance score and q the number of direct work activities (DWAs) of the O*NET task.
"""
import pandas as pd

# Table B.1 of the version of 2026 (Table 5 of the working paper), typed as printed. None: "Not in OEWS".
TABLE_B1 = {
    "13-1021": "13-1020", "13-1022": "13-1020", "13-1023": "13-1020",
    "13-2022": "13-2020", "13-2023": "13-2020",
    "21-1011": "21-1018", "21-1014": "21-1018",
    "25-2055": "25-2052", "25-2056": "25-2052",
    "25-9042": "25-9045", "25-9043": "25-9045", "25-9049": "25-9045",
    "29-2011": "29-2010", "29-2012": "29-2010",
    "31-1121": "31-1120", "31-1122": "31-1120",
    "39-7011": "39-7010", "39-7012": "39-7010",
    "45-3031": None,
    "47-4091": "47-4090", "47-4099": "47-4090",
    "51-2022": "51-2028", "51-2023": "51-2028",
    "51-2092": "51-2090", "51-2099": "51-2090",
    "51-1042": "53-1047", "51-2043": "53-1047", "51-1044": "53-1047", "51-1049": "53-1047",
}
# The last four rows are printed with an O*NET code starting 51- but with the titles of 53-1042, 53-1043, 53-1044 and
# 53-1049. Switch `table_b1_title_fix` (default on) adds the 53- codes, which are the codes those titles carry in O*NET.
TITLE_FIX = {"53-1042": "53-1047", "53-1043": "53-1047", "53-1044": "53-1047", "53-1049": "53-1047"}


def onet_soc_to_soc(onet_codes, oews_socs=None, table_b1_title_fix=True):
    """Map O*NET-SOC codes (like 11-1011.03) to SOC codes (11-1011), following Appendix B.1:
      - an occupation with a non-".00" suffix for which a ".00" exists is dropped (149 of 1,016 in the paper);
      - the others are truncated; where several O*NET-SOC codes share one SOC code they are one occupation;
      - when the truncated code is not in the OEWS table, Table B.1 gives the code (None: not in OEWS, dropped).
    Returns a dict O*NET-SOC code -> SOC code or None."""
    codes = list(dict.fromkeys(onet_codes))
    has00 = {c[:7] for c in codes if c.endswith(".00")}
    table = dict(TABLE_B1)
    if table_b1_title_fix:
        table.update(TITLE_FIX)
    out = {}
    for c in codes:
        base = c[:7]
        if not c.endswith(".00") and base in has00:
            out[c] = None
            continue
        if oews_socs is not None and base not in oews_socs and base in table:
            out[c] = table[base]
        else:
            out[c] = base
    return out


def task_weights(ratings: pd.DataFrame, dwas: pd.DataFrame, soc_map: dict):
    """ratings: columns onet_soc, task_id, importance (O*NET Task Ratings, scale IM).
    dwas: columns task_id, dwa_id (O*NET Tasks to DWAs); a task with no DWA is one task (dwa_id empty).
    Returns a table with soc, task_id, dwa_id, v, one row per task j (O*NET task and DWA)."""
    r = ratings.copy()
    r["soc"] = r["onet_soc"].map(soc_map)
    r = r.dropna(subset=["soc"])
    denom = r.groupby("soc")["importance"].sum().rename("phi_total")
    q = dwas.groupby("task_id")["dwa_id"].nunique().rename("q")
    r = r.merge(q, on="task_id", how="left")
    r["q"] = r["q"].fillna(1).astype(int)
    rows = []
    d_by_task = dwas.groupby("task_id")["dwa_id"].apply(list).to_dict()
    for t in r.itertuples():
        for dwa in (d_by_task.get(t.task_id) or [""]):
            rows.append((t.soc, t.task_id, dwa, t.importance / t.q))
    out = pd.DataFrame(rows, columns=["soc", "task_id", "dwa_id", "phi_share"])
    out = out.merge(denom, left_on="soc", right_index=True)
    out["v"] = out["phi_share"] / out["phi_total"]
    return out[["soc", "task_id", "dwa_id", "v"]]


def vision_share_by_soc(weights: pd.DataFrame, vision_keys: set):
    """Share of each occupation made up of vision tasks (the paper: 2 to 30 percent, check C5)."""
    w = weights.copy()
    w["key"] = list(zip(w["soc"], w["task_id"].astype(str), w["dwa_id"].astype(str)))
    return w[w["key"].isin(vision_keys)].groupby("soc")["v"].sum()

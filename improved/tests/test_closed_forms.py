"""Tests of the code against the arithmetic the paper prints, and structural tests that need no data.
Run:  python3 tests/test_closed_forms.py        (writes tests/RESULT.txt with passed or failed per test)
  or: python3 -m pytest tests -q
The stub inputs are made up; only "passed" or "failed" is recorded, never a number computed from them."""
import math, os, sys, tempfile
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
import machine_cost as mc
import human_cost as hc
import task_weights as tw
import firm_sizes as fs
import decision as dec
import run_chain as rc
from machine_cost import Params

P = Params()


def close(a, b, tol):
    return abs(a - b) <= tol


def test_T1_fixed_costs():
    assert close((240_000 + 53_333 + 833) * 6, 1_765_000, 10)        # Table 6 (A.1): 294,166 a month for 6 months
    assert 240_000 + 2_840 == 242_840                                 # Table 7 (A.2)
    assert close((26_666 + 833) * 6, 165_000, 10)                     # Table 8
    assert 120_000 + 2_840 == 122_840                                 # Table 9
    assert P.eng_imp == 1_765_000 and P.eng_m == 242_840 and P.eng_imp_bb == 165_000 and P.eng_m_bb == 122_840


def test_T2_present_values():
    assert close(mc.pv_sum(0.05, 5), 4.54595, 1e-5)
    assert close(mc.bare_bones_cost(P), 723_424, 2)
    assert close(P.eng_imp + P.eng_m * mc.pv_sum(0.05, 5), 2_868_939, 2)
    # no task can cost less than the base engineering part
    c = mc.machine_cost(0.5, 0.5, 0, 0.0, 0.0, P)
    assert c >= 2_868_939 - 2


def test_T3_inferences_per_gpu_hour():
    assert close(mc.inferences_per_gpu_hour(P), 50_000_000, 1)
    assert 13_800 < mc.inferences_per_gpu_hour(P) / 3600 < 14_000     # "almost 14,000" a second


def test_T4_data_cost_scale():
    got = [mc.survey_data_cost(s) for s in range(6)]
    assert all(close(a, b, 1e-9) for a, b in zip(got, [0, 0.005, 0.16, 1.215, 5.12, 15.625]))
    assert close(2 * mc.survey_data_cost(5), 31.25, 1e-9)


def test_T5_data_need_directions():
    base = mc.data_needed(0.90, 1 / 20, 0, P)
    assert mc.data_needed(0.80, 1 / 20, 0, P) < base                  # lower required accuracy: less data
    assert mc.data_needed(0.90, 1 / 200, 0, P) > base                 # more classes: more data
    seg = mc.data_needed(0.90, 1 / 20, 1, P)
    assert close(seg / base, 10 ** (0.62 / 0.12), 1e-6 * seg)         # segmentation factor implied by the 0.62 term
    comp = mc.data_needed(0.90, 1 / 20, 0, P.with_(constants="companion"))
    assert comp != base and 0.5 < comp / base < 2.0                   # the two sets of constants differ, little
    # the regression is inverted correctly: plug f back into log10(1-a) = -0.81 - 0.12 log10 f + 0.61 rc + 0.62 b
    f = mc.data_needed(0.93, 1 / 30, 1, P)
    rc_ = math.log2(30) / 9.94
    assert close(-0.81 - 0.12 * math.log10(f) + 0.61 * rc_ + 0.62 * 1, math.log10(1 - 0.93), 1e-9)


def test_T5b_class_rules():
    assert close(mc.class_count(4, 100), 20, 1e-9)                    # geometric mean
    assert close(mc.class_count(10, 4000), 100, 1e-9)                 # upper bound capped at 1,000: sqrt(10 * 1000)
    assert mc.class_count(2000, 5000) == 1000
    assert mc.class_count(4, 100, "lower") == 4 and mc.class_count(4, 100, "upper") == 100
    assert close(mc.class_probability(20), 0.05, 1e-12)


def test_T6_running_cost():
    assert close(mc.run_cost_per_worker_year(P), 800.0, 1e-9)


def test_T7_wage_to_compensation():
    assert close(P.wage_to_comp, 1 / 0.69, 1e-3)


def test_T8_bakery():
    one_year = Params(wage_to_comp=1.0, L=1, d=0.0)
    assert close(float(hc.human_cost(48_000, 0.06, 5, one_year)), 14_400, 1e-6)
    assert close(float(hc.human_cost(48_000, 0.06, 5)), 14_400 * 1.449 * 4.54595, 0.5)      # five years of compensation


def test_T9_occupations_per_firm():
    assert 136 <= float(hc.occupations_in_firm(35_000)) < 137
    assert close(float(1.0 / hc.occupation_fraction(1)), 10.0, 1e-12)  # one establishment: 10 occupations
    assert close(float(hc.workers(100, 1) * 10), 100.0, 1e-9)          # one occupation per firm: tenfold task value
    assert close(float(hc.workers(1600, 16)), 1600 / 20, 1e-9)         # 16 establishments: 20 occupations


def test_T10_task_weights():
    ratings = pd.DataFrame({"onet_soc": ["x.00", "x.00"], "task_id": ["knead", "mix"], "importance": [5.0, 3.0]})
    dwas = pd.DataFrame({"task_id": ["mix", "mix"], "dwa_id": ["d1", "d2"]})
    w = tw.task_weights(ratings, dwas, {"x.00": "99-0001"})
    v = {(r.task_id, r.dwa_id): r.v for r in w.itertuples()}
    assert close(v[("knead", "")], 5 / 8, 1e-12)
    assert close(v[("mix", "d1")], 3 / 16, 1e-12) and close(v[("mix", "d2")], 3 / 16, 1e-12)


def test_T10b_soc_rule_and_table_b1():
    m = tw.onet_soc_to_soc(["11-1011.00", "11-1011.03", "13-1021.00", "45-3031.00", "21-1014.00"], {"11-1011"})
    assert m["11-1011.00"] == "11-1011" and m["11-1011.03"] is None     # ".00" exists: the other is dropped
    assert m["13-1021.00"] == "13-1020" and m["45-3031.00"] is None and m["21-1014.00"] == "21-1018"
    assert len(tw.TABLE_B1) == 29 and sum(v is None for v in tw.TABLE_B1.values()) == 1


def test_firm_sizes_finite_bins_add_up():
    for sp in ("log", "linear"):
        size, nf, lam = fs.split_finite(20, 99, 150, 300, 6000, spacing=sp)
        assert len(size) == 10 and close(nf.sum(), 150, 1e-9) and close((size * nf).sum(), 6000, 1e-6)
        assert np.all(lam == 2.0)


def test_firm_sizes_top_bin():
    mids = (np.geomspace(5000, 1.6e6, 31)[:-1] + np.geomspace(5000, 1.6e6, 31)[1:]) / 2
    truth = 10 ** (6.0 - 1.4 * np.log10(mids))
    firms, emp = truth.sum(), (truth * mids).sum()
    size, nf, lam, (c, s) = fs.fit_top(firms, firms * 3, emp)
    assert len(size) == 30 and s < 0 and c >= 0
    assert close((size * nf).sum(), emp, 1e-6 * emp)                    # employment corrected to the class's
    assert close(nf.sum(), firms, 1e-4 * firms)                         # firms equal to the class's
    assert close(c, 6.0, 1e-2) and close(s, -1.4, 1e-2)                 # the planted power law is found again
    # a child code cannot have more firms in any bin than its parent
    _, nfc, _, _ = fs.fit_top(firms / 3, firms, emp / 3, parent=(c, s))
    assert np.all(nfc <= nf * (1 + 1e-9))


def test_firm_sizes_top_bin_loss_weight():
    # a class whose totals no power law can meet: the fit must reach the lowest value of the loss with the printed weight 10000
    e = np.geomspace(5000, 1_600_000, 31)
    mids = (e[:-1] + e[1:]) / 2
    firms, emp = 100.0, 200_000.0
    loss = lambda f: ((f * mids).sum() - emp) ** 2 + 10_000 * (f.sum() - firms) ** 2
    _, nf, _, _ = fs.fit_top(firms, 300, emp)
    grid = min(loss(10 ** (c + s * np.log10(mids))) for s in np.linspace(-12, -0.01, 120) for c in np.linspace(0, 12, 1201))
    assert loss(nf) <= grid * (1 + 1e-6)
    assert loss(nf) <= min(loss(nf * 1.0001), loss(nf * 0.9999))        # with another weight a small step would lower the loss


def test_impute_table_growth_and_parents():
    with tempfile.TemporaryDirectory() as d:
        rc_dir = os.path.join(d, "in")
        os.system(f"{sys.executable} {os.path.join(HERE, 'make_stub.py')} {rc_dir} > /dev/null")
        susb = pd.read_csv(os.path.join(rc_dir, "susb.csv"), comment="#", dtype={"naics": str})
        a = fs.impute_table(susb, growth=1.0)
        b = fs.impute_table(susb)                                       # default growth: 1.07 as printed
        assert len(a) <= 250 * susb["naics"].nunique()
        assert close((b["size"] * b["nfirms"]).sum(), 1.07 * (a["size"] * a["nfirms"]).sum(), 1e-6 * (a["size"] * a["nfirms"]).sum())
        for code in a["naics"].unique():
            g = a[a["naics"] == code]
            assert (g["size"] > 0).all() and (g["nfirms"] >= 0).all()


def test_oews_impute():
    o = pd.DataFrame({"naics": ["31", "3111", "3112"], "soc": ["a", "a", "a"],
                      "employment": [100.0, 40.0, np.nan], "a_mean": [50.0, np.nan, np.nan]})
    f = hc.impute_oews(o, "parent")
    r = f.set_index("naics")
    assert close(r.at["3111", "a_mean"], 50.0, 1e-12) and close(r.at["3112", "employment"], 60.0, 1e-12)
    assert len(hc.impute_oews(o, "none")) == 1
    # two levels down, rows in the wrong order; then a parent that is the sum of its children
    o = pd.DataFrame({"naics": ["31111", "3111", "3112", "311"], "soc": "a",
                      "employment": [np.nan, np.nan, 40.0, 100.0], "a_mean": [np.nan, np.nan, 30.0, 50.0]})
    r = hc.impute_oews(o, "parent").set_index("naics")
    assert r.at["31111", "employment"] == 60.0 and r.at["31111", "a_mean"] == 50.0
    o = pd.DataFrame({"naics": ["311", "3111", "3112"], "soc": "a", "employment": [np.nan, 10.0, 20.0], "a_mean": 50.0})
    assert hc.impute_oews(o, "parent").set_index("naics").at["311", "employment"] == 30.0


def _stub_inputs(tmp):
    d = os.path.join(tmp, "in")
    os.system(f"{sys.executable} {os.path.join(HERE, 'make_stub.py')} {d} > /dev/null")
    return d


def test_whole_machine_cost():
    # every term written out with the printed numbers: 20 classes, segmentation off, accuracy 0.9, 2 dollars a datapoint, v*n = 3
    f = 10 ** ((math.log10(0.1) + 0.81 - 0.61 * math.log2(20) / 9.94) / -0.12)
    train = f * 2 * 144_000_000 * 3 * 50 / (4e12 * 3600) * 0.34 / 0.85
    total = 1_765_000 + 2 * f + train
    for t in range(5):
        total += (242_840 + 2 * f) / 1.05 ** t + (800 * 3 + train) / (1.05 * 1.22) ** t
    assert close(mc.machine_cost(0.9, 1 / 20, 0, 2.0, 3.0, P), total, 1e-6 * total)
    # the training term is small beside the others: look at it and at the running term alone
    free = P.with_(eng_scale=0.0)
    alone = train * (1 + sum((1.05 * 1.22) ** -t for t in range(5)))
    assert close(mc.machine_cost(0.9, 1 / 20, 0, 0.0, 0.0, free), alone, 1e-6 * alone)
    run = 800 * 3 * sum((1.05 * 1.22) ** -t for t in range(5))
    assert close(mc.machine_cost(0.9, 1 / 20, 0, 0.0, 3.0, free) - alone, run, 1e-6 * run)


def test_table2_cases():
    base = mc.machine_cost(0.9, 1 / 20, 0, 2.0, 3.0, P)
    low = [dict(eng_scale=0.2), dict(data_scale=0.5), dict(p_gpu_h=0.1), dict(K=0), dict(accuracy_power=2)]
    high = [dict(eng_scale=2), dict(data_scale=2), dict(p_gpu_h=1.0), dict(K=6), dict(accuracy_power=0.5)]
    assert all(mc.machine_cost(0.9, 1 / 20, 0, 2.0, 3.0, P.with_(**k)) < base for k in low)
    assert all(mc.machine_cost(0.9, 1 / 20, 0, 2.0, 3.0, P.with_(**k)) > base for k in high)


def test_firm_level_by_hand():
    # one industry, two occupations of very different size, two firm-size bins; every number computed here a second way
    A = sum(1.05 ** -t for t in range(5))
    B = sum((1.05 * 1.22) ** -t for t in range(5))
    tasks = pd.DataFrame({"soc": ["a", "a", "b"], "v": [0.2, 0.1, 0.3], "fixed": [3e6, 9e6, 2.9e6]})
    tasks.attrs["run_factor"] = 800 * B
    bins = pd.DataFrame({"naics": ["31", "31"], "size": [400.0, 9000.0], "nfirms": [90.0, 2.0], "lam": [1.0, 81.0]})
    oews = pd.DataFrame({"naics": ["31", "31", "31"], "soc": ["a", "b", "z"], "employment": [5000.0, 50.0, 45_000.0],
                         "a_mean": [60_000.0, 50_000.0, 40_000.0]})
    share = [36_000 / 54_000, 18_000 / 54_000]                          # employment of the two bins
    n = [400 / 10, 9000 / (10 * 3)]                                     # 81 establishments: 30 occupations
    vis = att = cnt = cnt_att = jobs = 0.0
    for soc, emp, wage in (("a", 5000, 60_000), ("b", 50, 50_000)):
        for k in (0, 1):
            wins = []
            for v, fixed in [(r.v, r.fixed) for r in tasks.itertuples() if r.soc == soc]:
                win = fixed + 800 * B * v * n[k] < wage * 1.449 * v * n[k] * A
                pay = emp * share[k] * wage * 1.449 * v
                vis += pay; att += pay * win; cnt += emp * share[k] / n[k]; cnt_att += win * emp * share[k] / n[k]
                wins.append(win)
            jobs += emp * share[k] * any(wins)
    total = 1.449 * (5000 * 60_000 + 50 * 50_000 + 45_000 * 40_000)
    assert 0 < att < vis
    r = dec.firm_level(tasks, bins, oews, P)
    assert close(r["F"], att / vis, 1e-12) and close(r["vision_share_of_compensation"], vis / total, 1e-12)
    assert close(r["attractive_share_of_compensation"], att / total, 1e-12)
    assert close(r["exposed_share_of_jobs"], 5050 / 50_050, 1e-12) and close(r["attractive_share_of_jobs"], jobs / 50_050, 1e-12)
    assert close(dec.firm_level(tasks, bins, oews, P.with_(f_rule="count"))["F"], cnt_att / cnt, 1e-12)


def test_naics_codes_and_coverage():
    assert [hc.clean_naics(c) for c in ("311100", "3111", "31-33", "--", "000000", "622110")] == ["3111", "3111", "31-33", "00", "00", "62211"]
    try:
        hc.clean_naics("3250A1"); assert False
    except ValueError:
        pass
    codes = {"00", "31-33", "311", "3111", "33", "48-49", "484"}
    assert hc.parent_naics("311", codes) == "31-33" and hc.parent_naics("484", codes) == "48-49" and hc.parent_naics("31-33", codes) is None
    assert hc.leaves(codes) == ["3111", "33", "484"]                    # a sector written as a range is not counted a second time
    o = pd.DataFrame({"naics": ["48-49", "482", "484", "722"], "soc": "a", "employment": 1.0, "a_mean": 1.0})
    got = hc.covered_industries(o, {"00", "48-49", "484", "7221", "7225"})
    assert list(got["naics"]) == ["484", "722"]                         # rail (482) is not in SUSB: left out
    assert hc.susb_codes_for("722", {"00", "7221", "7225"}) == ["7221", "7225"]


def test_sector_scope_joins_the_codes_of_a_sector():
    tasks = pd.DataFrame({"soc": ["a"], "v": [0.1], "fixed": [3e6]})
    tasks.attrs["run_factor"] = 0.0
    o = pd.DataFrame({"naics": ["311", "321", "332"], "soc": "a", "employment": 40.0, "a_mean": 60_000.0})
    f = lambda k: dec.scope_level(tasks, o, {"00", "311", "321", "332"}, k, P)["F"]
    assert f(3) == 0.0 and f(2) == 1.0 and f(None) == 1.0               # only the three codes together pay for the system


def test_missing_values():
    vision = pd.DataFrame({"onet_soc": ["a.00", "b.00", "gone.00"], "task_id": ["1", "2", "3"], "dwa_id": [None, None, None]})
    survey = pd.DataFrame({"task_key": ["a.00|1|"], "accuracy": [0.9], "data_cost": [2.0]})
    bounds = pd.DataFrame({"task_key": ["a.00|1|", "b.00|2|"], "lower": [2, 2], "upper": [50, 50]})
    types = pd.DataFrame({"task_key": ["a.00|1|", "b.00|2|"], "type": [0, 0]})
    w = pd.DataFrame({"soc": ["a", "b"], "task_id": ["1", "2"], "dwa_id": ["", ""], "v": [0.1, 0.1]})
    t = dec.build_tasks(vision, survey, bounds, types, w, {"a.00": "a", "b.00": "b", "gone.00": None}, P)
    assert list(t["accuracy"]) == [0.9, 0.9] and list(t["data_cost"]) == [2.0, 2.0]          # mean of the others
    assert t.attrs["dropped"] == ["gone.00|3|"]                         # a task left out is named
    try:
        dec.build_tasks(vision, survey, bounds.head(1), types, w, {"a.00": "a", "b.00": "b", "gone.00": None}, P); assert False
    except ValueError:
        pass


def test_soc_rule_uses_the_full_occupation_list():
    # an "All Other" occupation has a ".00" code and no rated task; its ".01" occupation must still be dropped
    with tempfile.TemporaryDirectory() as tmp:
        d = _stub_inputs(tmp)
        for name, line in (("onet_occupations.csv", "51-0009.00\n51-0009.01\n"), ("onet_task_ratings.csv", "51-0009.01,T9,5\n"),
                           ("vision_tasks.csv", "51-0009.01,T9,\n"), ("class_bounds.csv", "51-0009.01|T9|,2,10\n")):
            with open(os.path.join(d, name), "a") as fh:
                fh.write(line)
        res, tasks = rc.run(d)
    assert res["tasks_left_out"] == ["51-0009.01|T9|"] and "51-0009" not in set(tasks["soc"])


def test_chain_runs_and_shares_in_range():
    with tempfile.TemporaryDirectory() as tmp:
        res, tasks = rc.run(_stub_inputs(tmp))
    for k in ("firm", "industry_group", "subsector", "sector", "nation"):
        assert 0.0 <= res[k]["F"] <= 1.0
    assert 0.0 <= res["firm"]["jobs_ratio"] <= 1.0
    # larger deployment scale cannot lower the share (Figure 6): nation >= firm
    assert res["nation"]["F"] >= res["firm"]["F"] - 1e-12


def test_T11_extremes_and_bare_bones():
    with tempfile.TemporaryDirectory() as tmp:
        d = _stub_inputs(tmp)
        none, _ = rc.run(d, P.with_(value_scale=1e-9))                  # human cost far below every machine cost
        allv, _ = rc.run(d, P.with_(machine_scale=1e-9))                # machine cost far below every human cost
        base, _ = rc.run(d, P)
        bb, _ = rc.run(d, P.with_(bare_bones=True))
    assert none["firm"]["F"] == 0.0 and none["nation"]["F"] == 0.0
    assert close(allv["firm"]["F"], 1.0, 1e-9) and close(allv["nation"]["F"], 1.0, 1e-9)
    assert bb["firm"]["F"] >= base["firm"]["F"] - 1e-12                # the cheaper setup cannot lower the share
    assert bb["nation"]["F"] >= base["nation"]["F"] - 1e-12


def test_T12_value_doubling_does_not_lower_F():
    with tempfile.TemporaryDirectory() as tmp:
        d = _stub_inputs(tmp)
        a, _ = rc.run(d, P)
        b, _ = rc.run(d, P.with_(value_scale=2.0))
    for k in ("firm", "nation"):
        assert b[k]["F"] >= a[k]["F"] - 1e-12


def test_f_rule_switch():
    with tempfile.TemporaryDirectory() as tmp:
        d = _stub_inputs(tmp)
        r, _ = rc.run(d, P.with_(f_rule="count"))
    assert 0.0 <= r["firm"]["F"] <= 1.0


if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    lines, ok = [], True
    for n in names:
        try:
            globals()[n]()
            lines.append(f"passed  {n}")
        except Exception as e:
            ok = False
            lines.append(f"failed  {n}  ({type(e).__name__})")
    lines.append("ALL PASSED" if ok else "SOME FAILED")
    with open(os.path.join(HERE, "RESULT.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

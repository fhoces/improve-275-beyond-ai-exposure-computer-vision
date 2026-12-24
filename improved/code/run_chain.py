"""Run the whole chain on a folder of inputs and write the shares to an output folder.

  python3 code/run_chain.py --inputs <folder> --out <folder> [switches]

The folder holds nine tables (see inputs-schema/README.md). Four are the authors' unpublished files: vision_tasks.csv,
survey_means.csv, class_bounds.csv, task_type.csv. Five are public: onet_occupations.csv,
onet_task_ratings.csv, onet_tasks_to_dwas.csv, oews.csv, susb.csv. Lines that start with # are comments.
Without the authors' four files the output is not a result: run it on the made-up files of tests/make_stub.py only to see the
code execute.
"""
import argparse, os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from machine_cost import Params
from human_cost import impute_oews, clean_naics
from task_weights import onet_soc_to_soc, task_weights
from firm_sizes import impute_table
from decision import build_tasks, firm_level, scope_level


def read(folder, name, **kw):
    return pd.read_csv(os.path.join(folder, name), comment="#", dtype=kw.pop("dtype", None), **kw)


def run(inputs, params: Params = Params(), oews_impute="parent", bin_spacing="log", table_b1_title_fix=True):
    vision = read(inputs, "vision_tasks.csv", dtype=str)
    survey = read(inputs, "survey_means.csv", dtype={"task_key": str})
    bounds = read(inputs, "class_bounds.csv", dtype={"task_key": str})
    types = read(inputs, "task_type.csv", dtype={"task_key": str})
    occupations = read(inputs, "onet_occupations.csv", dtype=str)
    ratings = read(inputs, "onet_task_ratings.csv", dtype={"onet_soc": str, "task_id": str})
    dwas = read(inputs, "onet_tasks_to_dwas.csv", dtype=str)
    oews = read(inputs, "oews.csv", dtype={"naics": str, "soc": str})
    susb = read(inputs, "susb.csv", dtype={"naics": str})
    for t in (oews, susb):
        t["naics"] = t["naics"].map(clean_naics)
    # a 6-digit code that ends in 0 is the same industry as its 5-digit code: keep one of the two
    susb = susb.drop_duplicates(["naics", "lower"])
    oews = oews[(oews["naics"] != "00") & ~oews["soc"].str.endswith("0000")].drop_duplicates(["naics", "soc"])
    n_rows = len(oews)
    oews = impute_oews(oews, oews_impute)
    codes = occupations["onet_soc"].tolist() + ratings["onet_soc"].tolist() + vision["onet_soc"].tolist()
    soc_map = onet_soc_to_soc(codes, set(oews["soc"]), table_b1_title_fix)
    weights = task_weights(ratings, dwas, soc_map)
    tasks = build_tasks(vision, survey, bounds, types, weights, soc_map, params)
    bins = impute_table(susb, spacing=bin_spacing)
    out = {"firm": firm_level(tasks, bins, oews, params)}
    for name, k in (("industry_group", 4), ("subsector", 3), ("sector", 2), ("nation", None)):
        out[name] = scope_level(tasks, oews, set(bins["naics"]), k, params)
    out["n_tasks"] = int(len(tasks))
    out["tasks_left_out"] = tasks.attrs["dropped"]
    out["oews_rows_left_out"] = n_rows - len(oews)          # still without a wage or an employment after the imputation
    return out, tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--constants", default="paper", choices=["paper", "companion"])
    ap.add_argument("--class-rule", default="geometric", choices=["geometric", "lower", "upper", "arithmetic"])
    ap.add_argument("--bare-bones", action="store_true")
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--retrain-scale", type=float, default=1.0)
    ap.add_argument("--machine-scale", type=float, default=1.0)
    ap.add_argument("--value-scale", type=float, default=1.0)
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--gpu-price", type=float, default=0.34)
    ap.add_argument("--eng-scale", type=float, default=1.0)
    ap.add_argument("--data-scale", type=float, default=1.0)
    ap.add_argument("--accuracy-power", type=float, default=1.0)
    ap.add_argument("--f-rule", default="compensation", choices=["compensation", "count"])
    ap.add_argument("--oews-impute", default="parent", choices=["parent", "none"])
    ap.add_argument("--bin-spacing", default="log", choices=["log", "linear"])
    a = ap.parse_args()
    p = Params(constants=a.constants, class_rule=a.class_rule, bare_bones=a.bare_bones, K=a.K,
               retrain_scale=a.retrain_scale, machine_scale=a.machine_scale, value_scale=a.value_scale, f_rule=a.f_rule,
               L=a.L, p_gpu_h=a.gpu_price, eng_scale=a.eng_scale, data_scale=a.data_scale, accuracy_power=a.accuracy_power)
    res, tasks = run(a.inputs, p, a.oews_impute, a.bin_spacing)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.inputs, "vision_tasks.csv")) as fh:
        stub = "MADE UP" in fh.readline()
    name = "STUB-NOT-A-RESULT-" if stub else ""
    res["firm"]["by_industry"].to_csv(os.path.join(a.out, name + "firm_by_industry.csv"), index=False)
    flat = {k: v for k, v in res.items() if k != "firm"}
    flat["firm"] = {k: v for k, v in res["firm"].items() if k != "by_industry"}
    with open(os.path.join(a.out, name + "shares.json"), "w") as fh:
        json.dump(flat, fh, indent=2)
    print("left out: %d vision tasks, %d OEWS rows" % (len(res["tasks_left_out"]), res["oews_rows_left_out"]))
    print("wrote", os.path.join(a.out, name + "shares.json"))


if __name__ == "__main__":
    main()

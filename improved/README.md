# Cost model of computer vision automation, written from the paper

Code for the cost model of Svanberg, Li, Fleming, Goehring and Thompson, "Beyond AI Exposure: Which Tasks are Cost-Effective to
Automate with Computer Vision?" (version of 27 April 2026). **The code cannot produce the paper's 23 percent**: the authors' list of
vision tasks and their survey values are not public. What was done and how it was checked: [IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

## Scripts
- `code/machine_cost.py`: the cost of a computer vision system for one task. Constants are in `Params`.
- `code/human_cost.py`: the labor cost, the occupation share, the wage table and the industry codes.
- `code/task_weights.py`: the weight of each task in its occupation, the rule from O*NET codes to wage-data codes, Table B.1.
- `code/firm_sizes.py`: 10 bins per finite size class, 30 power-law bins above 5,000 employees, growth factor 1.07.
- `code/decision.py`: the comparison for every task and firm size, the shares, and the larger scopes.
- `code/run_chain.py`: reads the nine tables described in `inputs-schema/README.md` and runs everything.

## Running
Python 3 with pandas, numpy and scipy.

    python3 tests/test_closed_forms.py                         # writes tests/RESULT.txt
    python3 tests/make_stub.py stub                            # made-up tables, only to see the code run
    python3 code/run_chain.py --inputs stub --out stub-output  # its output is not a result

## Switches (default in bold; reasons in `out/choices.tsv`)
- `--constants` **paper** | companion; `--class-rule` **geometric** | lower | upper | arithmetic; `--f-rule` **compensation** | count;
  `--oews-impute` **parent** | none; `--bin-spacing` **log** | linear; `--bare-bones`; `--retrain-scale` (**1**).
- Sensitivity cases of Table 2 of the 2024 version (low cost, high cost): `--eng-scale` 0.2, 2; `--data-scale` 0.5, 2; `--gpu-price` 0.1, 1;
  `--L` 10, 2; `--K` 0, 6; `--accuracy-power` 2, 0.5; `--class-rule` lower, upper.
- `--value-scale` multiplies the labor cost, `--machine-scale` the cost of the system.

## For a holder of the four tables
The printed values to compare with: vision tasks 1.6 percent of non-farm compensation, attractive to automate 0.4 percent, ratio 23 percent;
36 and 8 percent of jobs; 88 percent at the national level. Only in the 2024 version: 49 percent (0.79 percent of compensation) in the bare-bones
case, and 33 percent at most in the cost sensitivity.

# Improvement report: Beyond AI Exposure: Which Tasks are Cost-Effective to Automate with Computer Vision?

| | |
|---|---|
| Study | Beyond AI Exposure: Which Tasks are Cost-Effective to Automate with Computer Vision? (the 2026 version drops "with Computer Vision") |
| Authors | Maja S. Svanberg, Wensu Li, Martin Fleming, Brian C. Goehring and Neil C. Thompson, 2024 |
| Version used | The version of 27 April 2026 (44 pages). The equations were read on the pages of the 2024 working paper (45 pages), https://futuretech.mit.edu/publication/beyond-ai-exposure-which-tasks-are-cost-effective-to-automate-with-computer-vision, and compared with the text of the 2026 version: same equations and constants for the main result. Page numbers are the printed ones; in the 2026 file the PDF page is one higher |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written by the census project; the chain does not run to the main result; mark "our code; the authors' task list and survey values not published" |
| Date | 23 December 2026 |
| Done by | Sonnet 5.5 (claude-sonnet-5-5: searches, code and its tests); second check by Opus 5.6 (claude-opus-5-6), under the census project's improvement protocol |
| Cost | 5.33 dollars at API list prices: 2.14 for the searches, the code and its checks and 3.19 for the second check and this repository |

## 1. Summary
The paper prints the equations and constants of its cost model, and the authors published no code and no data. This repository adds
the whole chain as Python code written from the paper: the cost of a computer vision system, the cost of the labor it replaces, the
sizes of firms, the comparison of the two costs in each firm, and the share of compensation attractive to automate. The authors' list
of vision tasks and their survey values are not public, so the code cannot give the paper's 23 percent. The score moves from 3 to 4.

## 2. What the authors published
Nothing but the paper. Places searched on 23 December 2026: DataCite (it covers Harvard Dataverse, openICPSR, Zenodo, Dryad and
figshare), GitHub (accounts of the authors and of their research group, and two searches), Zenodo, Hugging Face and the first author's
personal page. None has code or data of this paper. The search page of Harvard Dataverse refused the script. OSF and ICPSR were not
searched on their own sites. The versions of 3 April 2025 and 27 April 2026 and the first author's 2023 thesis
(https://dspace.mit.edu/handle/1721.1/151816) hold no code, no task list and no survey values.

## 3. What was improved
`improved/code/` holds six scripts.
- `machine_cost.py`: the number of datapoints a task needs, the data, training, running and engineering costs, their present value,
  the bare-bones variant and the sensitivity cases of Table 2 of the 2024 version.
- `human_cost.py`: the labor cost, the share of a firm's workers in one occupation, the filling of missing wage cells, and the match of
  industry codes between the two public sources.
- `task_weights.py`: the weight of a task in its occupation, the rule from O*NET codes to wage-data codes, and Table B.1.
- `firm_sizes.py`: the finer firm-size classes, with the power law above 5,000 employees.
- `decision.py`: the comparison in each firm, the shares of compensation and of jobs, and the larger scopes (industry group to nation).
- `run_chain.py`: reads nine input tables and runs everything.

`improved/inputs-schema/` says what each table must hold: four that only the authors have and five built from public files.

## 4. How it was checked
- 28 tests pass. They compare the code with the arithmetic the paper prints: engineering costs of 1,765,000 and 242,840 dollars, 165,000
  and 122,840 in the bare-bones case; 50,000,000 inferences per GPU hour; the cost scale of a datapoint, up to 31.25 dollars;
  the ratio of compensation to wages, 1.449; the task weights 5/8, 3/8 and 3/16; the 29 rows of Table B.1. The other tests check structure
  on made-up numbers: the full cost of a system written out a second way, a two-occupation industry computed by hand, the power-law
  fit, the industry codes and the missing values.
- Two printed roundings: the code gives 136.8 occupations for 35,000 establishments (printed 136) and 14,400 dollars for the bakery
  example (printed 14,000).
- The second check wrote the main steps again from the paper before it opened the code, and compared the two on made-up files. The machine
  cost and the comparison agreed. The step from firms to the economy did not, and was corrected (next point). After the correction the two
  agree to 1 part in 100,000 when the limits on the power law of detailed industries are switched off; the second version does not have them.
- Corrected in the second check: every firm was given every occupation, and the employment of the wage data was not used, so small
  occupations weighed as much as large ones; sectors written as a range (31-33) would have been counted twice; industries outside the
  firm-size data were not left out; occupations without a rated ".00" code were kept; the filling of missing cells depended on the order of the
  rows. Each has a test.
- 23 errors were planted in the code one at a time. The first set of tests missed 13 of 21. The present tests catch all 23.
- No comparison with the 23 percent was possible.

## 5. What it does not do
- It gives no value of the paper's result. The 414 vision tasks, the survey means, the bounds on the number of classes and the type of each
  task exist only with the authors.
- The code has not been run on the real O*NET, wage and firm-size tables. Reading them may need changes.
- The tests show that the code follows the printed equations. They do not show that the authors' own code does the same.
- Not coded: the rule that moves the value of some tasks from a detailed industry to its parent (page 36 of the 2026 version), because the
  text does not say how the comparison is made.

## 6. Choices the paper does not state
All 24 are in `improved/out/choices.tsv`. The ones that can move the main result most:
- **Workers across firms.** The paper gives the share of an occupation in a firm that has it, and not which firms have it. The code spreads the
  employment of the wage data over firm sizes in proportion to their employment.
- **Entropy of a task.** Read as the base-2 logarithm of the number of classes, with classes of equal size, divided by the printed 9.94. The
  companion paper (https://ojs.aaai.org/index.php/AAAI/article/view/30343) defines relative complexity in this way.
- **Denominator of the share.** The compensation of all vision tasks. This is the reading under which 0.4 of 1.6 percent of compensation is the main result.
  The formula as printed (page 6) cancels to a count; a switch gives that version.
- **Retraining.** Once a year, as in Table 2 of the 2024 version, with the data and computing of the first training (the paper says "comparable").
- **Missing wage cells** and the **power law** for firms above 5,000 employees: the paper describes both in words only.

## 7. How to get the data
The four tables of the authors are not public; only the authors hold them. The public sources are O*NET 27.1, the Occupational Employment and Wage
Statistics of May 2022 (Bureau of Labor Statistics) and the Statistics of U.S. Businesses 2020 (Census Bureau). None was downloaded. The
repository holds no data.

## 8. How to run it
Python 3 with pandas, numpy and scipy. From the folder `improved/`:

    python3 tests/test_closed_forms.py                         # the 28 tests, a few seconds
    python3 tests/make_stub.py stub                            # made-up tables, only to see the code run
    python3 code/run_chain.py --inputs stub --out stub-output  # its output is not a result

With the nine real tables in a folder, the last command with that folder gives the shares.

## 9. Files
- `improved/code/`: the six scripts.
- `improved/tests/`: the tests, their last result and the script that writes the made-up tables.
- `improved/inputs-schema/`: the description of the nine tables and empty templates.
- `improved/out/choices.tsv`: the choices. `improved/equations.md`: where each equation is printed.
- `improved/README.md`: scripts and switches.

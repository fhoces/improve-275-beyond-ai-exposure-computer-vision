# Improvement of "Beyond AI Exposure: Which Tasks are Cost-Effective to Automate with Computer Vision?" (Svanberg, Li, Fleming, Goehring and Thompson)

Working paper, 2024; the version used is that of 27 April 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the cost model behind the paper's main result, with tests on the paper's printed arithmetic and on made-up numbers.
Everything is in `improved/`. It holds none of the authors' materials and no input data. The code cannot give the paper's 23 percent, because
the authors' list of vision tasks and their survey values are not public.

## Where to get the original materials

- **The paper**: https://futuretech.mit.edu/publication/beyond-ai-exposure-which-tasks-are-cost-effective-to-automate-with-computer-vision.
  The authors published no code and no data for it. Section 2 of the report lists the places searched.
- **Task list, survey means, class bounds and task types**: not public; only the authors have them.
- **O*NET 27.1** (public): https://www.onetcenter.org/db_releases.html.
- **Occupational Employment and Wage Statistics, May 2022** (public): https://www.bls.gov/oes/tables.htm.
- **Statistics of U.S. Businesses 2020** (public): https://www.census.gov/programs-surveys/susb.html.

## Running

Python 3 with pandas, numpy and scipy. From `improved/`:

    python3 tests/test_closed_forms.py                         # the 28 tests, a few seconds
    python3 tests/make_stub.py stub                            # made-up tables, only to see the code run
    python3 code/run_chain.py --inputs stub --out stub-output  # its output is not a result

The nine tables a full run needs are described in `improved/inputs-schema/README.md`.

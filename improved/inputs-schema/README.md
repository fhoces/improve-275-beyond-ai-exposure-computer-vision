# Inputs of the chain

The chain needs nine tables in one folder (CSV, comma separated, header line first). A line that starts with `#` is a comment
and is skipped. The four tables of the authors were never published. The five public tables can be built from public files.

## The authors' four files (never published)

| File | Columns | What it holds |
|---|---|---|
| `vision_tasks.csv` | `onet_soc, task_id, dwa_id` | The 414 vision tasks: an O*NET task (`task_id`) of an O*NET-SOC occupation, paired with one direct work activity (`dwa_id`, empty when the O*NET task has none). The authors reviewed 1,922 candidate pairs and kept 420 (414 in non-farm businesses). |
| `survey_means.csv` | `task_key, accuracy, data_cost` | Per task: mean required accuracy (a number from 0 to below 1: one minus the worst error rate a qualified worker may have, from the Prolific survey) and mean cost in dollars of one datapoint (input plus outcome, 0 to 31.25). A task without answers may be left out: the code fills it with the mean of the others. |
| `class_bounds.csv` | `task_key, lower, upper` | Per task: the lower and upper bound of the number of classes a vision system must recognise. |
| `task_type.csv` | `task_key, type` | Per task: 0 for classification, 1 for semantic segmentation. |

`task_key` is `onet_soc|task_id|dwa_id` (for example `29-0001.00|T1|D1`; the last part is empty when there is no DWA).

Who holds them: the authors (FutureTech project, MIT). The paper draws these values in figures (accuracy, class bounds and
cost per datapoint), with no task identity, and prints three example pairs in its Table 1. A list labelled by anyone else
is not the authors' and does not reproduce the paper.

## The five public files

| File | Columns | Source |
|---|---|---|
| `onet_occupations.csv` | `onet_soc` | O*NET 27.1, file Occupation Data: all 1,016 codes, also those without tasks (they decide which codes are dropped). |
| `onet_task_ratings.csv` | `onet_soc, task_id, importance` | O*NET 27.1, file Task Ratings, rows with scale IM (Importance). |
| `onet_tasks_to_dwas.csv` | `task_id, dwa_id` | O*NET 27.1, file Tasks to DWAs. |
| `oews.csv` | `naics, soc, employment, a_mean` | BLS Occupational Employment and Wage Statistics, May 2022, national industry-specific table. Detailed occupations only (`O_GROUP` = detailed): major and broad groups would be counted twice. Industries at one level without gaps, for example 4-digit, and their parents. Suppressed cells (`*`, `**`) stay in the table with an empty value; a wage printed as `#` (above the top of the scale) needs a number. Leave out public schools (the paper does). |
| `susb.csv` | `naics, lower, upper, firms, establishments, employment` | Census Bureau, Statistics of U.S. Businesses 2020, annual data tables by establishment industry, enterprise employment size. One row per industry and size class. No subtotal classes and no total row. Leave `upper` empty for the class of more than 5,000 employees. Add one row set with code `00` for the whole non-farm economy (it bounds the power-law fit of the children). |

The paper used these releases: O*NET 27.1, OEWS 2022, SUSB 2020. Newer releases may differ.

NAICS codes may be written as in either source (`3111` or `311100`, `31-33`, `--` for the whole economy): the code brings them to one
form. A grouped OEWS code with a letter (such as `3250A1`) is refused: replace it by the codes it holds. An OEWS industry that SUSB
does not cover is left out of the shares, as in the paper.

## Empty templates

`templates/` holds the nine files with the header line and no data. `python3 tests/make_stub.py <folder>` writes made-up values that
only make the code run (every file starts with the line `# MADE UP, FOR EXECUTION ONLY`). Output on them is written with
`STUB-NOT-A-RESULT` in the file name. It is not a result.

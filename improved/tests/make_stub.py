"""Writes the made-up stub inputs used only to make the code execute. Every file starts with a comment line."""
import os, sys
HEAD = "# MADE UP, FOR EXECUTION ONLY (STUB, not data, exercises the code only)\n"
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def w(name, text):
    with open(os.path.join(out, name), "w") as f:
        f.write(HEAD + text)

w("vision_tasks.csv", "onet_soc,task_id,dwa_id\n29-0001.00,T1,D1\n29-0001.00,T3,\n51-0001.00,T4,D4\n")
w("survey_means.csv", "task_key,accuracy,data_cost\n29-0001.00|T1|D1,0.95,1.5\n29-0001.00|T3|,0.90,0.2\n")
w("class_bounds.csv", "task_key,lower,upper\n29-0001.00|T1|D1,5,50\n29-0001.00|T3|,2,10\n51-0001.00|T4|D4,10,400\n")
w("task_type.csv", "task_key,type\n29-0001.00|T1|D1,1\n29-0001.00|T3|,0\n51-0001.00|T4|D4,0\n")
w("onet_task_ratings.csv", "onet_soc,task_id,importance\n29-0001.00,T1,5\n29-0001.00,T2,3\n29-0001.00,T3,4\n29-0001.01,T1,5\n51-0001.00,T4,4\n51-0001.00,T5,2\n")
w("onet_occupations.csv", "onet_soc\n29-0001.00\n29-0001.01\n51-0001.00\n")
w("onet_tasks_to_dwas.csv", "task_id,dwa_id\nT1,D1\nT1,D2\nT2,D3\nT4,D4\nT5,D5\n")
w("oews.csv", "naics,soc,employment,a_mean\n622110,29-0001,5000,90000\n622110,51-0001,300,\n311111,51-0001,8000,45000\n311111,29-0001,200,70000\n3111,51-0001,9000,46000\n")
rows = ["naics,lower,upper,firms,establishments,employment"]
for code, scale in (("00", 100), ("622110", 10), ("311111", 8)):
    for lo, hi, f, e, emp in ((0, 4, 50, 50, 100), (5, 9, 30, 32, 200), (10, 19, 20, 25, 300), (20, 99, 15, 30, 600),
                              (100, 499, 8, 20, 1800), (500, 749, 3, 12, 1900), (5000, "", 2, 400, 30000)):
        firms = f * scale // 10 if code != "00" else f * scale
        if hi == "":
            emp = firms * 30000
        rows.append(f"{code},{lo},{hi},{firms},{e},{emp}")
w("susb.csv", "\n".join(rows) + "\n")
print("wrote", out)

"""Cost of a computer vision system for one task (equation 3 of the paper, and the bare-bones variant).

Everything here is the arithmetic printed in the paper (version of 27 April 2026, Appendix A; the equations
were read from the page images of the scored working paper). No data file is read.

Terms, with the paper's symbols:
  f(a, e, b)  datapoints needed to reach accuracy a, with e the probability of one class (1/classes, equal-size
              classes), b = 0 for classification and 1 for segmentation.
  C_data      f * p_data             (p_data = survey cost per datapoint)
  C_train     f * 2 * connections * 3 * epochs / (GPU FLOPs per hour) * (p_GPUh / U)
  C_run       (p_GPUh / U) * 40 * 50 * v * n          (v task weight, n workers, per year)
  C_M         C_eng_imp + C_data + C_train
              + sum_{t=0}^{L-1} [ (C_eng_m + C_data_retrain * K) / (1+d)^t
                                  + (C_run + C_train_retrain * K) / ((1+d)(1+m))^t ]
"""
from dataclasses import dataclass, replace
import math

# Regression constants. "paper": working paper, 2026 version footnote 20 and the scored 2024 version p. 8.
# "companion": Thompson et al. (2024, AAAI), equations 1 and 2 (0.070 + 0.053 = 0.123, baseline log2(1000)).
REGRESSION = {
    "paper": dict(c0=0.81, c_rc=0.61, c_type=0.62, c_n=0.12, base=9.94),
    "companion": dict(c0=0.813, c_rc=0.609, c_type=0.622, c_n=0.123, base=math.log2(1000)),
}


@dataclass(frozen=True)
class Params:
    d: float = 0.05            # discount rate
    m: float = 0.22            # yearly fall of computing cost
    L: int = 5                 # lifespan in years
    K: float = 1.0             # retrainings per year (Table 2 of the 2024 version, p. 14: base "1 year"; not printed in 2026)
    retrain_scale: float = 1.0  # retraining data and compute relative to training ("comparable": 1)
    p_gpu_h: float = 0.34      # dollars per GPU hour
    util: float = 0.85         # GPU utilization
    gpu_flops_per_s: float = 4e12
    connections: float = 1.44e8  # VGG-19 parameters
    epochs: float = 50
    hours_per_week: float = 40
    weeks_per_year: float = 50
    eng_imp: float = 1_765_000.0
    eng_m: float = 242_840.0
    eng_imp_bb: float = 165_000.0
    eng_m_bb: float = 122_840.0
    wage_to_comp: float = 1.449  # r = 1 / 0.69
    constants: str = "paper"     # switch: "paper" or "companion"
    class_rule: str = "geometric"  # switch, see class_count
    max_classes: int = 1000
    bare_bones: bool = False
    f_rule: str = "compensation"   # switch for the share F: "compensation" (default) or "count" (the formula as printed cancels to a count)
    machine_scale: float = 1.0   # multiplies every machine cost (sensitivity: yearly cost decline, Figure 7)
    value_scale: float = 1.0     # multiplies the human cost (sensitivity: task value x2, Figure 6b)
    # the other sensitivity cases of Table 2 (2024 version, p. 14); L, K, p_gpu_h and class_rule serve the rest of the table
    eng_scale: float = 1.0       # engineering costs: 0.2 (low), 2 (high)
    data_scale: float = 1.0      # cost per datapoint: 0.5 (low), 2 (high)
    accuracy_power: float = 1.0  # required accuracy a ** power: 2 (low cost), 0.5 (high cost)

    def with_(self, **kw):
        return replace(self, **kw)


def pv_sum(rate, L):
    """sum_{t=0}^{L-1} (1+rate)^-t  (the paper starts the sum at t = 0)."""
    return sum((1.0 + rate) ** -t for t in range(L))


def pv_sum_run(p: Params):
    return sum(((1.0 + p.d) * (1.0 + p.m)) ** -t for t in range(p.L))


def class_count(lower, upper, rule="geometric", max_classes=1000):
    """Number of classes a vision system must recognise, from the lower and upper bound the authors labelled by hand.
    Default (version of 2026, Appendix B.2): geometric mean of the two bounds, each at most 1,000."""
    if not (lower > 0 and upper > 0):          # also refuses a missing value
        raise ValueError("class bounds must be positive")
    lower, upper = min(lower, max_classes), min(upper, max_classes)   # "the highest possible number of classes is 1000"
    if rule == "geometric":
        k = math.sqrt(lower * upper)
    elif rule == "lower":
        k = lower
    elif rule == "upper":
        k = upper
    elif rule == "arithmetic":
        k = (lower + upper) / 2.0
    else:
        raise ValueError(f"class_rule {rule!r} unknown")
    return min(k, max_classes)


def class_probability(classes):
    """e_j of the paper: with classes of equal size, one class has probability 1/classes, so that the entropy of the
    task is log2(1/e_j) = log2(classes) (our reading, see choices.tsv)."""
    return 1.0 / classes


def relative_complexity(e, p: Params):
    c = REGRESSION[p.constants]
    return math.log2(1.0 / e) / c["base"]


def data_needed(accuracy, e, b, p: Params = Params()):
    """f(a, e, b) of the paper: 10 ** ((log10(1-a) + c0 - c_rc * log2(1/e)/base - c_type * b) / (-c_n))."""
    if not 0.0 <= accuracy < 1.0:
        raise ValueError("accuracy must be in [0, 1)")
    c = REGRESSION[p.constants]
    rc = relative_complexity(e, p)
    expo = (math.log10(1.0 - accuracy) + c["c0"] - c["c_rc"] * rc - c["c_type"] * b) / (-c["c_n"])
    return 10.0 ** expo


def gpu_flops_per_hour(p: Params):
    return p.gpu_flops_per_s * 3600.0


def inferences_per_gpu_hour(p: Params):
    """Footnote 6: (4e12 * 3600) / (2 * 1.44e8) = 50,000,000."""
    return gpu_flops_per_hour(p) / (2.0 * p.connections)


def run_cost_per_worker_year(p: Params):
    """C_run = (p_GPUh / U) * 40 * 50 * v * n: this is the factor in front of v * n (800 dollars)."""
    return p.p_gpu_h / p.util * p.hours_per_week * p.weeks_per_year


def data_cost(f, p_data):
    return f * p_data


def train_cost(f, p: Params):
    return f * 2.0 * p.connections * 3.0 * p.epochs / gpu_flops_per_hour(p) * (p.p_gpu_h / p.util)


def task_fixed_cost(accuracy, e, b, p_data, p: Params = Params()):
    """The part of C_M that does not depend on the firm: everything except the running cost.
    Returns (fixed, run_factor): C_M = fixed + run_factor * v * n, with n the workers who do the task."""
    A = pv_sum(p.d, p.L)
    B = pv_sum_run(p)
    if p.bare_bones:
        return p.machine_scale * p.eng_scale * (p.eng_imp_bb + p.eng_m_bb * A), 0.0
    f = data_needed(accuracy ** p.accuracy_power, e, b, p)
    c_data = data_cost(f, p_data * p.data_scale)
    c_train = train_cost(f, p)
    k = p.K * p.retrain_scale
    fixed = (p.eng_scale * p.eng_imp + c_data + c_train
             + (p.eng_scale * p.eng_m + c_data * k) * A
             + c_train * k * B)
    return p.machine_scale * fixed, p.machine_scale * run_cost_per_worker_year(p) * B


def machine_cost(accuracy, e, b, p_data, v_times_n, p: Params = Params()):
    """Total present cost C_M of the system for one task, firm and scale (v_times_n = v_j * n_ij)."""
    fixed, run_factor = task_fixed_cost(accuracy, e, b, p_data, p)
    return fixed + run_factor * v_times_n


def bare_bones_cost(p: Params = Params()):
    """C_eng_imp_bb + sum_{t=0}^{L-1} C_eng_m_bb / (1+d)^t."""
    return p.eng_imp_bb + p.eng_m_bb * pv_sum(p.d, p.L)


def survey_data_cost(score):
    """Cost in dollars of one input or one outcome from its survey score 0 to 5: half of the fifth power of the score, in
    cents (0, 0.005, 0.16, 1.215, 5.12, 15.625). The cost of a datapoint is the sum of the cost of its input and of its
    outcome; the maximum is 2 * 15.625 = 31.25 (Appendix B.2)."""
    return 0.5 * float(score) ** 5 / 100.0

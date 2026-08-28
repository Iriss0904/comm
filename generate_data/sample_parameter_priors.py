#!/usr/bin/env python3
"""Sample a prior-aware virtual-patient parameter table for the V4 simulator.

Replaces the old uniform LHS-to-range mapping (x = min + u*(max-min)) with
prior-aware inverse-CDF sampling (x = F_prior^{-1}(u)) defined in
``parameter_priors.yaml``. Each parameter consumes exactly one Latin-Hypercube
coordinate, so the LHS stratification (and therefore the rare-disease tail
proportions) is preserved on every dimension -- including the zero-inflated
mixture parameters.

Outputs (under prior_outputs/):
  parameter_table_prior_<N>_seed<S>.csv  -- columns match MATLAB param names
  parameter_prior_audit_<N>_seed<S>.md   -- marginal + combination audit

The CSV is consumed by batch_run_clinical_v4.m in sampling_mode='from_table'.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import beta as beta_dist
from scipy.stats import norm

# Column order matches param_defs in batch_run_clinical_v4.m.
PARAM_ORDER = (
    "Elv_max", "Erv_max", "scale_factor", "Rpulm_scale", "HR",
    "leak_mi", "leak_ao", "leak_ti", "leak_po",
    "CQmi", "CQao", "CQtri", "CQpo",
)
LEAK_PARAMS = ("leak_mi", "leak_ao", "leak_ti", "leak_po")
CQ_PARAMS = ("CQmi", "CQao", "CQtri", "CQpo")
LEAK_SEVERE = 0.07  # matches the simulator pre-filter definition
WEIGHT_TOL = 1e-9


def trunc_normal_ppf(u: np.ndarray, mean: float, sd: float,
                     lower: float, upper: float) -> np.ndarray:
    """Inverse CDF of a normal truncated to [lower, upper]."""
    a = norm.cdf((lower - mean) / sd)
    b = norm.cdf((upper - mean) / sd)
    return mean + sd * norm.ppf(a + u * (b - a))


def trunc_lognormal_ppf(u: np.ndarray, median: float, log_sd: float,
                        lower: float, upper: float) -> np.ndarray:
    """Inverse CDF of a lognormal truncated to [lower, upper]."""
    log_x = trunc_normal_ppf(u, np.log(median), log_sd,
                             np.log(lower), np.log(upper))
    return np.exp(log_x)


def _component_value(comp: dict, local: np.ndarray) -> np.ndarray:
    """Map a within-component fraction in [0, 1] to a parameter value."""
    kind = comp["kind"]
    if kind == "point":
        return np.full_like(local, float(comp["value"]))
    lower, upper = float(comp["lower"]), float(comp["upper"])
    if kind == "beta_band":
        frac = beta_dist.ppf(local, comp["a"], comp["b"])
        return lower + (upper - lower) * frac
    if kind == "normal_band":
        return trunc_normal_ppf(local, comp["mean"], comp["sd"], lower, upper)
    raise ValueError(f"Unknown mixture component kind: {kind}")


def mixture_ppf(u: np.ndarray, components: list[dict]) -> np.ndarray:
    """Inverse CDF of a mixture, using a single coordinate u per sample.

    [0, 1] is partitioned into one sub-interval per component, sized by weight.
    A sample's interval selects the component; its position within the interval
    is mapped through that component's own inverse CDF.
    """
    weights = np.array([c["weight"] for c in components], dtype=float)
    if abs(weights.sum() - 1.0) > WEIGHT_TOL:
        raise ValueError(f"mixture weights sum to {weights.sum()}, expected 1.0")
    edges = np.concatenate([[0.0], np.cumsum(weights)])
    edges[-1] = 1.0
    out = np.empty_like(u)
    for k, comp in enumerate(components):
        lo, hi = edges[k], edges[k + 1]
        last = k == len(components) - 1
        mask = (u >= lo) & (u <= hi) if last else (u >= lo) & (u < hi)
        if not mask.any():
            continue
        out[mask] = _component_value(comp, (u[mask] - lo) / (hi - lo))
    return out


def transform(spec: dict, u: np.ndarray) -> np.ndarray:
    """Apply a parameter's prior inverse CDF to its LHS coordinate."""
    family = spec["family"]
    if family == "truncated_normal":
        x = trunc_normal_ppf(u, spec["mean"], spec["sd"], spec["lower"], spec["upper"])
    elif family == "truncated_lognormal":
        x = trunc_lognormal_ppf(u, spec["median"], spec["log_sd"],
                                spec["lower"], spec["upper"])
    elif family == "mixture":
        x = mixture_ppf(u, spec["components"])
    else:
        raise ValueError(f"Unknown family: {family}")
    if spec.get("integer"):
        x = np.round(x)
    return x


def simple_lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Latin Hypercube design in [0, 1]^d (same scheme as the MATLAB helper)."""
    out = np.empty((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + 1 - rng.random(n)) / n
    return out


def sample_table(priors: dict, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = simple_lhs(n, len(PARAM_ORDER), rng)
    return {name: transform(priors[name], u[:, j])
            for j, name in enumerate(PARAM_ORDER)}


def write_csv(table: dict[str, np.ndarray], path: Path) -> None:
    cols = [table[name] for name in PARAM_ORDER]
    matrix = np.column_stack(cols)
    header = ",".join(PARAM_ORDER)
    fmt = ["%d" if name == "HR" else "%.6g" for name in PARAM_ORDER]
    np.savetxt(path, matrix, delimiter=",", header=header, comments="", fmt=fmt)


def _quantile_row(name: str, x: np.ndarray) -> str:
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return (f"| `{name}` | {x.min():.4g} | {p5:.4g} | {p50:.4g} | "
            f"{p95:.4g} | {x.max():.4g} |")


def audit_markdown(table: dict[str, np.ndarray], n: int, seed: int) -> str:
    lines = [f"# Prior-aware parameter audit (N={n}, seed={seed})", "",
             "## Marginal quantiles (empirical, after inverse-CDF LHS)", "",
             "| param | min | P5 | P50 | P95 | max |",
             "|---|---|---|---|---|---|"]
    lines += [_quantile_row(name, table[name]) for name in PARAM_ORDER]

    lines += ["", "## Valve leak severity shares", "",
              "| valve | none (=0) | any leak | severe (>0.07) |",
              "|---|---|---|---|"]
    for name in LEAK_PARAMS:
        x = table[name]
        lines.append(f"| `{name}` | {np.mean(x == 0):.4f} | "
                     f"{np.mean(x > 0):.4f} | {np.mean(x > LEAK_SEVERE):.4f} |")

    lines += ["", "## Combination audit (realism of joint draws)", ""]
    severe_leak = np.sum([table[p] > LEAK_SEVERE for p in LEAK_PARAMS], axis=0)
    cq_thresh = {"CQmi": 120, "CQao": 110, "CQtri": 160, "CQpo": 140}
    severe_sten = np.sum([table[p] < cq_thresh[p] for p in CQ_PARAMS], axis=0)
    for k in (1, 2, 3):
        lines.append(f"- cases with >= {k} severe regurgitant valve(s): "
                     f"{int(np.sum(severe_leak >= k))}")
    for k in (1, 2, 3):
        lines.append(f"- cases with >= {k} severe stenotic valve(s): "
                     f"{int(np.sum(severe_sten >= k))}")
    lines.append(f"- cases with severe regurg AND severe stenosis on same valve: "
                 f"{_same_valve_conflict(table, cq_thresh)}")
    return "\n".join(lines) + "\n"


def _same_valve_conflict(table: dict[str, np.ndarray], cq_thresh: dict) -> int:
    pairs = (("leak_mi", "CQmi"), ("leak_ao", "CQao"),
             ("leak_ti", "CQtri"), ("leak_po", "CQpo"))
    conflict = np.zeros(len(table["HR"]), dtype=bool)
    for leak, cq in pairs:
        conflict |= (table[leak] > LEAK_SEVERE) & (table[cq] < cq_thresh[cq])
    return int(np.sum(conflict))


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priors", type=Path,
                        default=here / "parameter_priors.yaml")
    parser.add_argument("--out-dir", type=Path, default=here / "prior_outputs")
    parser.add_argument("--n", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    priors = yaml.safe_load(args.priors.read_text())
    missing = [p for p in PARAM_ORDER if p not in priors]
    if missing:
        raise ValueError(f"priors file missing parameters: {missing}")

    table = sample_table(priors, args.n, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"prior_{args.n}_seed{args.seed}"
    csv_path = args.out_dir / f"parameter_table_{stem}.csv"
    audit_path = args.out_dir / f"parameter_prior_audit_{stem}.md"
    write_csv(table, csv_path)
    audit_path.write_text(audit_markdown(table, args.n, args.seed))

    print(f"Wrote {args.n} parameter rows -> {csv_path}")
    print(f"Wrote audit -> {audit_path}")


if __name__ == "__main__":
    main()

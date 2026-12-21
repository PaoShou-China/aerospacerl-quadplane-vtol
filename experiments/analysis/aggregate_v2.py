"""Aggregate v2 multi-seed evaluation JSONs into LaTeX metric macros & tables.

Features:
  - Strict sample standard deviation (``ddof=1``) everywhere.
  - Two-sided Welch's t-tests (and 1-sample t-tests against deterministic/seed-
    averaged classical baselines) with Holm-Bonferroni family-wise error-rate
    correction across all compared baselines per metric.
  - Emits ``manuscript/tables/metrics_macros.tex`` with ``\\pending{TBD}``
    defaults whenever ``--pending`` is passed or ``results_v2`` is absent
    (ZERO fabricated numbers).
  - Emits ``table1_main_comparison.tex``, ``table2_ablation_efficiency.tex``,
    and ``table3_ood_summary.tex`` (all referencing macros from
    ``metrics_macros.tex``) with full SDs, flight time, proxy energy, real
    battery energy (J and Wh), split Crash / OOB / TO rates, ``||du||_2``,
    peak roll & pitch, inverted-flight fraction ``|phi| > 90 deg``, full
    ``pm_cg_1.20``, ``ood_degraded``, ``ood_storm_dr``, and ``hover_transition``
    rows, bolding ONLY the true global best in each column.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

EXP_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = EXP_DIR.parent
DEFAULT_RESULTS_DIR = EXP_DIR / "results_v2"
DEFAULT_TAB_DIR = PAPER_DIR / "manuscript" / "tables"

# Safe ASCII-only suffixes for LaTeX macro names (no digits or underscores!)
METHOD_TAG = {
    "se3_pusher": "SePusher",
    "active_set_wls": "ActWls",
    "dp_alloc": "DpAlloc",
    "ppo_scratch": "PpoScratch",
    "bc_ppo": "BcPpo",
    "residual_ppo": "ResPpo",
    "energy_ppo": "EnergyPpo",
    "matched_residual_ppo": "MatchResPpo",
    "hist_residual_ppo": "HistResPpo",
    "aeroalloc_rl": "AeroAlloc",
    "ablation_no_gate": "AblNoGate",
    "ablation_no_hist": "AblNoHist",
    "ablation_se3_base": "AblSeBase",
    "ablation_no_ocp_rew": "AblNoOcpRew",
}

METHOD_LABEL = {
    "se3_pusher": r"SE(3)+Pusher~\cite{lee2010geometric}",
    "active_set_wls": r"Active-Set WLS~\cite{harkegard2002efficient}",
    "dp_alloc": r"DP-Alloc (M1, Ours)",
    "ppo_scratch": r"PPO-Scratch~\cite{schulman2017proximal}",
    "bc_ppo": r"BC-Stable+PPO",
    "residual_ppo": r"Residual-PPO~\cite{johannink2019residual}",
    "energy_ppo": r"Energy-Aware PPO",
    "matched_residual_ppo": r"Matched-$\alpha$ Res.-PPO",
    "hist_residual_ppo": r"History Res.-PPO",
    "aeroalloc_rl": r"\textbf{AeroAlloc-RL (Ours)}",
    "ablation_no_gate": r"w/o $\sigma$-Gate (const.\ $\alpha$)",
    "ablation_no_hist": r"w/o History (47-D obs.)",
    "ablation_se3_base": r"w/o M1 (SE(3) base)",
    "ablation_no_ocp_rew": r"w/o OCP Reward (bench.)",
}

MAIN_ORDER = [
    "se3_pusher",
    "active_set_wls",
    "dp_alloc",
    "ppo_scratch",
    "bc_ppo",
    "residual_ppo",
    "energy_ppo",
    "matched_residual_ppo",
    "hist_residual_ppo",
    "aeroalloc_rl",
]

ABL_ORDER = [
    "aeroalloc_rl",
    "ablation_no_gate",
    "ablation_no_hist",
    "ablation_se3_base",
    "ablation_no_ocp_rew",
    "dp_alloc",
]

REW_TAG = {
    "se3_pusher": "---",
    "active_set_wls": "---",
    "dp_alloc": "---",
    "ppo_scratch": "B",
    "bc_ppo": "B",
    "residual_ppo": "B",
    "energy_ppo": "O",
    "matched_residual_ppo": "O",
    "hist_residual_ppo": "O",
    "aeroalloc_rl": "O",
    "ablation_no_gate": "O",
    "ablation_no_hist": "O",
    "ablation_se3_base": "O",
    "ablation_no_ocp_rew": "B",
}

STRESS_E4 = [
    ("dryden_1.0", "DryOne", r"Dry.\ $1.0$"),
    ("wind_5mps", "WindFive", r"Wind $5$\,m/s"),
    ("wind_8mps", "WindEight", r"Wind $8$\,m/s"),
    ("pm_mass_1.20", "MassHi", r"Mass $1.2\times$"),
    ("pm_thrust_0.80", "ThrLo", r"Thr.\ $0.8\times$"),
    ("pm_cg_1.20", "CgHi", r"CG $+32$\,mm"),
    ("pm_delay_2", "LagTwo", r"Lag $2$-st."),
]

STRESS_E5 = [
    ("ood_storm", "OodStorm", r"OOD Storm"),
    ("ood_storm_dr", "OodStormDr", r"Storm+DR"),
    ("ood_fault", "OodFault", r"OOD Fault"),
    ("ood_degraded", "OodDeg", r"OOD Deg."),
    ("hover_transition", "HoverTr", r"Hover ($v_x\!=\!0$)"),
]


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _extract_samples(entry: dict, metric: str):
    """Return 1-D numpy float64 array of finite samples across seeds/eval seeds."""
    if not entry:
        return np.array([], dtype=np.float64)
    src = entry.get("per_eval_seed") if entry.get("kind") == "classical" else entry.get("per_seed")
    if not src:
        val = entry.get("mean", {}).get(metric)
        return np.array([float(val)], dtype=np.float64) if (val is not None and math.isfinite(val)) else np.array([], dtype=np.float64)
    vals = [float(r[metric]) for r in src if r.get(metric) is not None and math.isfinite(r[metric])]
    return np.asarray(vals, dtype=np.float64)


def _mean_sd(entry: dict, metric: str, scale: float = 1.0):
    arr = _extract_samples(entry, metric) * scale
    if arr.size == 0:
        return None, None
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mu, sd


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down FWER correction to ``{key: raw_p}``."""
    valid = [(k, p) for k, p in p_map.items() if p is not None and math.isfinite(p)]
    m = len(valid)
    adj = {k: float("nan") for k in p_map}
    if m == 0:
        return adj
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (k, p) in enumerate(valid):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size == 0:
        return float("nan")
    if b.size == 1:
        if np.std(a, ddof=1) == 0.0:
            return 0.0 if abs(float(a.mean()) - float(b[0])) > 1e-12 else 1.0
        _, p = stats.ttest_1samp(a, float(b[0]))
        return float(p)
    if np.std(a, ddof=1) == 0.0 and np.std(b, ddof=1) == 0.0:
        return 0.0 if abs(float(a.mean()) - float(b.mean())) > 1e-12 else 1.0
    _, p = stats.ttest_ind(a, b, equal_var=False)
    return float(p)


def _sig_mark(p_adj: float) -> str:
    if p_adj is None or not math.isfinite(p_adj):
        return ""
    if p_adj < 1e-3:
        return r"$^\ddagger$"
    if p_adj < 0.01:
        return r"$^\dagger$"
    if p_adj < 0.05:
        return r"$^\ast$"
    return ""


def _fmt_pm(mu, sd, dec=1, bold=False, mark="", compact=False) -> str:
    if mu is None:
        return r"---"
    s = f"{mu:.{dec}f}"
    if sd is not None:
        if compact:
            s = f"{mu:.{dec}f}{{\\tiny$\\pm${sd:.{dec}f}}}"
        else:
            s = f"{mu:.{dec}f}$\\pm${sd:.{dec}f}"
    if bold:
        if compact and sd is not None:
            s = f"\\textbf{{{mu:.{dec}f}}}{{\\tiny$\\pm${sd:.{dec}f}}}"
        else:
            s = f"\\textbf{{{s}}}"
    return s + mark


def _fmt_scalar(val, dec=1) -> str:
    if val is None or not math.isfinite(val):
        return r"\pending{TBD}"
    return f"{val:.{dec}f}"


def _best_methods(regime: dict, methods: list[str], metric: str, direction: str, tol: float = 1e-9) -> set[str]:
    """Return set of methods achieving the true global best mean in ``methods``."""
    vals = {}
    for m in methods:
        if m not in regime:
            continue
        mu, _ = _mean_sd(regime[m], metric)
        if mu is not None:
            vals[m] = mu
    if not vals:
        return set()
    best_val = max(vals.values()) if direction == "max" else min(vals.values())
    return {m for m, v in vals.items() if abs(v - best_val) <= tol + 1e-6 * max(abs(best_val), 1.0)}


def _compute_holm_table(regime: dict, methods: list[str], ref: str, metric: str) -> dict[str, float]:
    if ref not in regime:
        return {}
    ref_arr = _extract_samples(regime[ref], metric)
    raw = {}
    for m in methods:
        if m == ref or m not in regime:
            continue
        raw[m] = welch_p(ref_arr, _extract_samples(regime[m], metric))
    return holm_bonferroni(raw)


def _fmt_pval_tex(p: float) -> str:
    """Format p-value for inline math mode (e.g. ``$p=\\AAPval...$``)."""
    if p is None or not math.isfinite(p):
        return r"\pending{TBD}"
    if p < 1e-4:
        exp = int(math.floor(math.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"{mant:.1f}\\times 10^{{{exp}}}"
    return f"{p:.4f}"


def _all_macro_keys():
    """Return complete ordered list of macro names referenced by tables and prose."""
    keys = []

    # Table II (Main comparison: E1 calm SR + E2 realistic+DR full metrics)
    e2_cols = [
        "CalmSr", "Sr", "Wp", "Cr", "Oob", "To", "Tsuc", "Roll", "Pitch", "Inv",
        "QuTwo", "Pidx", "Eidx", "Ebat", "Du", "Surf", "Ret",
    ]
    for m in MAIN_ORDER:
        mt = METHOD_TAG[m]
        for c in e2_cols:
            keys.append(f"AAMain{mt}{c}")

    # Table III (Ablation E3 + E6 latency)
    abl_metric_cols = ["Sr", "Cr", "Oob", "To", "Tsuc", "QuTwo", "Pidx", "Eidx", "Ebat", "Du", "Roll", "Inv"]
    abl_lat_cols = ["LatCpuMean", "LatCpuPfifty", "LatCpuPnf", "LatCpuPnn", "LatGpuPnn"]
    for m in ABL_ORDER:
        mt = METHOD_TAG[m]
        for c in abl_metric_cols:
            keys.append(f"AAAbl{mt}{c}")
    for m in ABL_ORDER + ["se3_pusher", "active_set_wls", "ppo_scratch", "residual_ppo", "matched_residual_ppo"]:
        mt = METHOD_TAG[m]
        for c in abl_lat_cols:
            k = f"AAAbl{mt}{c}"
            if k not in keys:
                keys.append(k)

    # Table IV (E4 & E5 stress)
    for _, stag, _ in STRESS_E4 + STRESS_E5:
        for m in MAIN_ORDER:
            mt = METHOD_TAG[m]
            keys.append(f"AAStress{stag}{mt}Sr")
            keys.append(f"AAStress{stag}{mt}Eb")
            keys.append(f"AAStress{stag}{mt}Pi")

    # Inline prose macros (Abstract, Section IV, Conclusion)
    prose = [
        "AAProtoEpsPerSeed", "AAProtoTotalEps",
        "AACpuModel", "AACpuThreads", "AAGpuModel",
        # E1 calm highlights
        "AACalmSrSe", "AACalmSrWls", "AACalmSrDp", "AACalmSrAero",
        "AACalmQuSe", "AACalmQuDp", "AACalmQuRedDpSe",
        "AACalmPiSe", "AACalmPiDp", "AACalmPiAero", "AACalmPiRes", "AACalmPiPpo", "AACalmPiBc",
        "AACalmPiRedAeroRes", "AACalmPiRedAeroPpo",
        # E2 realistic+DR highlights
        "AARealSrSe", "AARealSrWls", "AARealSrDp", "AARealSrAero", "AARealSrPpo", "AARealSrBc",
        "AARealSrRes", "AARealSrEnergy", "AARealSrMatch", "AARealSrHist",
        "AARealToSe", "AARealToDp", "AARealToAero", "AARealCrDp", "AARealCrAero", "AARealOobAero",
        "AARealTsucAero", "AARealTsucRes", "AARealTsucEnergy",
        "AARealQuSe", "AARealQuDp", "AARealQuAero", "AARealQuRedDpSe",
        "AARealPiAero", "AARealPiRes", "AARealPiEnergy", "AARealPiMatch",
        "AARealPiRedAeroRes", "AARealPiRedAeroPpo", "AARealPiRedAeroBc", "AARealPiRedAeroEnergy",
        "AARealEidxAero", "AARealEidxRes", "AARealEidxEnergy",
        "AARealEbatAero", "AARealEbatRes", "AARealEbatEnergy", "AARealEbatMatch",
        "AARealEbatRedAeroRes", "AARealEbatRedAeroEnergy",
        "AARealRollAero", "AARealRollRes", "AARealRollEnergy", "AARealRollDropRes",
        "AARealInvAero", "AARealInvRes", "AARealInvNoOcp",
        "AARealDuAero", "AARealDuNoGate",
        # Holm-corrected p-values
        "AAPvalPiRes", "AAPvalPiEnergy", "AAPvalEbatRes", "AAPvalEbatEnergy", "AAPvalRollRes", "AAPvalQuAblSe",
        # E3 ablation highlights
        "AAAblSrAero", "AAAblSrNoGate", "AAAblSrNoHist", "AAAblSrSeBase", "AAAblSrNoOcp",
        "AAAblQuAero", "AAAblQuSeBase", "AAAblSurfAero", "AAAblSurfSeBase",
        "AAAblRollAero", "AAAblRollNoOcp", "AAAblEbatAero", "AAAblEbatNoOcp",
        # E4/E5 highlights
        "AAWindEightSrSe", "AAWindEightSrDp", "AAWindEightSrAero",
        "AADryOneSrSe", "AADryOneSrDp", "AADryOneSrAero",
        "AAMassHiSrSe", "AAMassHiSrDp", "AAMassHiSrAero",
        "AAThrLoSrAero", "AAThrLoEbatAero",
        "AACgHiSrAero", "AALagTwoSrAero",
        "AAStormSrSe", "AAStormSrDp", "AAStormSrAero", "AAStormEbatAero", "AAStormEbatRes", "AAStormPiAero",
        "AAStormDrSrAero", "AAFaultSrAero", "AADegSrSe", "AADegSrDp", "AADegSrAero",
        "AAHoverSrSe", "AAHoverSrDp", "AAHoverSrAero", "AAHoverSrEnergy",
        # Range summaries for Abstract/Conclusion
        "AASrRangeAero", "AAPiRedRangeAero", "AAEbatRedRangeAero",
        # E6 latency highlights
        "AALatDpCpuMean", "AALatDpCpuPnn", "AALatWlsCpuMean", "AALatWlsCpuPnn",
        "AALatAeroCpuMean", "AALatAeroCpuPnf", "AALatAeroCpuPnn", "AALatAeroCpuPct",
        "AALatAeroGpuPnn", "AALatResGpuPnn",
    ]
    keys.extend(prose)
    return keys


def _load_opt(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _pct_red(a, b, dec=1):
    if a is None or b is None or abs(b) < 1e-12:
        return r"\pending{TBD}"
    return f"{(b - a) / b * 100.0:.{dec}f}"


def compute_macros(results_dir: Path, pending_only: bool = False):
    macros = {k: r"\pending{TBD}" for k in _all_macro_keys()}
    stats_report = {}

    if pending_only:
        return macros, stats_report

    ev = results_dir / "eval_summary"
    if not ev.exists():
        print(f"[WARN] {ev} does not exist; emitting all macros as \\pending{{TBD}}.", flush=True)
        return macros, stats_report

    e1 = _load_opt(ev / "e1_results.json")
    e2 = _load_opt(ev / "e2_e3_results.json")
    e4 = _load_opt(ev / "e4_results.json")
    e5 = _load_opt(ev / "e5_results.json")
    e6 = _load_opt(ev / "e6_latency.json")
    full = _load_opt(ev / "full_eval_report.json")

    meta = full.get("metadata", {})
    if meta:
        eps_s = meta.get("episodes_per_train_seed")
        n_tr = len(meta.get("train_seeds", []))
        if eps_s:
            macros["AAProtoEpsPerSeed"] = str(int(eps_s))
            if n_tr:
                macros["AAProtoTotalEps"] = f"{int(eps_s * n_tr):,}"

    # --- Table II: Main Comparison (E1 calm + E2 realistic+DR) ---
    col_specs_e2 = [
        ("Sr", "success_rate", 100.0, 1, "max", True),
        ("Wp", "mean_wp", 1.0, 2, "max", True),
        ("Cr", "crash_rate", 100.0, 1, "min", True),
        ("Oob", "oob_rate", 100.0, 1, "min", True),
        ("To", "timeout_rate", 100.0, 1, "min", True),
        ("Tsuc", "time_s_suc", 1.0, 1, "min", True),
        ("Roll", "peak_roll_deg", 1.0, 1, "min", True),
        ("Pitch", "peak_pitch_deg", 1.0, 1, "min", True),
        ("Inv", "inv_roll_frac", 100.0, 1, "min", True),
        ("QuTwo", "quad_u2", 1.0, 3, "min", True),
        ("Pidx", "power_idx", 1.0, 3, "min", True),
        ("Eidx", "energy_idx", 1.0, 1, "min", True),
        ("Ebat", "battery_energy_j", 1.0, 0, "min", True),
        ("Du", "du_norm", 1.0, 3, "min", True),
        ("Surf", "surf_abs", 1.0, 3, "none", True),
        ("Ret", "mean_return", 1.0, 1, "max", True),
    ]
    if e1:
        best_calm = _best_methods(e1, MAIN_ORDER, "success_rate", "max")
        for m in MAIN_ORDER:
            if m in e1:
                mu, sd = _mean_sd(e1[m], "success_rate", 100.0)
                macros[f"AAMain{METHOD_TAG[m]}CalmSr"] = _fmt_pm(mu, sd, dec=1, bold=(m in best_calm), compact=True)

    holm_e2 = {}
    if e2:
        for cname, mkey, scale, dec, direction, compact in col_specs_e2:
            best = _best_methods(e2, MAIN_ORDER, mkey, direction) if direction != "none" else set()
            padj = _compute_holm_table(e2, MAIN_ORDER, "aeroalloc_rl", mkey) if direction != "none" else {}
            if mkey in ("success_rate", "power_idx", "energy_idx", "battery_energy_j", "quad_u2", "peak_roll_deg", "du_norm", "time_s_suc"):
                holm_e2[mkey] = padj
            for m in MAIN_ORDER:
                if m in e2:
                    mu, sd = _mean_sd(e2[m], mkey, scale)
                    mark = _sig_mark(padj.get(m)) if mkey in ("success_rate", "power_idx", "battery_energy_j", "quad_u2", "peak_roll_deg") else ""
                    macros[f"AAMain{METHOD_TAG[m]}{cname}"] = _fmt_pm(mu, sd, dec=dec, bold=(m in best), mark=mark, compact=compact)
    stats_report["e2_holm_bonferroni_vs_aeroalloc"] = holm_e2

    # --- Table III: Ablation (E3) + Latency (E6) ---
    abl_specs = [
        ("Sr", "success_rate", 100.0, 1, "max"),
        ("Cr", "crash_rate", 100.0, 1, "min"),
        ("Oob", "oob_rate", 100.0, 1, "min"),
        ("To", "timeout_rate", 100.0, 1, "min"),
        ("Tsuc", "time_s_suc", 1.0, 1, "min"),
        ("QuTwo", "quad_u2", 1.0, 3, "min"),
        ("Pidx", "power_idx", 1.0, 3, "min"),
        ("Eidx", "energy_idx", 1.0, 1, "min"),
        ("Ebat", "battery_energy_j", 1.0, 0, "min"),
        ("Du", "du_norm", 1.0, 3, "min"),
        ("Roll", "peak_roll_deg", 1.0, 1, "min"),
        ("Inv", "inv_roll_frac", 100.0, 1, "min"),
    ]
    holm_e3 = {}
    if e2:
        for cname, mkey, scale, dec, direction in abl_specs:
            best = _best_methods(e2, ABL_ORDER, mkey, direction)
            padj = _compute_holm_table(e2, ABL_ORDER, "aeroalloc_rl", mkey)
            if mkey in ("success_rate", "power_idx", "battery_energy_j", "quad_u2", "du_norm", "peak_roll_deg"):
                holm_e3[mkey] = padj
            for m in ABL_ORDER:
                if m in e2:
                    mu, sd = _mean_sd(e2[m], mkey, scale)
                    mark = _sig_mark(padj.get(m)) if mkey in ("quad_u2", "battery_energy_j", "du_norm", "peak_roll_deg") else ""
                    macros[f"AAAbl{METHOD_TAG[m]}{cname}"] = _fmt_pm(mu, sd, dec=dec, bold=(m in best), mark=mark, compact=True)
    stats_report["e3_holm_bonferroni_vs_aeroalloc"] = holm_e3

    # Latency
    if e6:
        lmeta = e6.get("metadata", {})
        if lmeta.get("cpu"):
            macros["AACpuModel"] = _tex_escape(lmeta["cpu"])
        if lmeta.get("torch_num_threads") is not None:
            macros["AACpuThreads"] = str(int(lmeta["torch_num_threads"]))
        macros["AAGpuModel"] = _tex_escape(lmeta["gpu"]) if lmeta.get("gpu") else "CPU-only"
        bmarks = e6.get("benchmarks", {})
        for m, mt in METHOD_TAG.items():
            if m not in bmarks:
                continue
            cpu_d = bmarks[m].get("cpu")
            gpu_d = bmarks[m].get("cuda")
            if cpu_d:
                macros[f"AAAbl{mt}LatCpuMean"] = f"{cpu_d['mean_ms']:.3f}"
                macros[f"AAAbl{mt}LatCpuPfifty"] = f"{cpu_d['p50_ms']:.3f}"
                macros[f"AAAbl{mt}LatCpuPnf"] = f"{cpu_d['p95_ms']:.3f}"
                macros[f"AAAbl{mt}LatCpuPnn"] = f"{cpu_d['p99_ms']:.3f}"
            if gpu_d:
                macros[f"AAAbl{mt}LatGpuPnn"] = f"{gpu_d['p99_ms']:.3f}"
            else:
                macros[f"AAAbl{mt}LatGpuPnn"] = r"---"

        def _set_lat(macro_name, method, dev, field, dec=3):
            v = bmarks.get(method, {}).get(dev, {}).get(field)
            if v is not None:
                macros[macro_name] = f"{v:.{dec}f}"

        _set_lat("AALatDpCpuMean", "dp_alloc", "cpu", "mean_ms")
        _set_lat("AALatDpCpuPnn", "dp_alloc", "cpu", "p99_ms")
        _set_lat("AALatWlsCpuMean", "active_set_wls", "cpu", "mean_ms")
        _set_lat("AALatWlsCpuPnn", "active_set_wls", "cpu", "p99_ms")
        _set_lat("AALatAeroCpuMean", "aeroalloc_rl", "cpu", "mean_ms")
        _set_lat("AALatAeroCpuPnf", "aeroalloc_rl", "cpu", "p95_ms")
        _set_lat("AALatAeroCpuPnn", "aeroalloc_rl", "cpu", "p99_ms")
        _set_lat("AALatAeroGpuPnn", "aeroalloc_rl", "cuda", "p99_ms", dec=2)
        _set_lat("AALatResGpuPnn", "residual_ppo", "cuda", "p99_ms", dec=2)
        aero_p99 = bmarks.get("aeroalloc_rl", {}).get("cpu", {}).get("p99_ms")
        if aero_p99 is not None:
            macros["AALatAeroCpuPct"] = f"{aero_p99 / 25.0 * 100.0:.1f}"

    # --- Table IV: E4 & E5 stress ---
    for src_dict, cases in ((e4, STRESS_E4), (e5, STRESS_E5)):
        for ckey, stag, _ in cases:
            reg = src_dict.get(ckey, {})
            if not reg:
                continue
            best_sr = _best_methods(reg, MAIN_ORDER, "success_rate", "max")
            best_eb = _best_methods(reg, MAIN_ORDER, "battery_energy_j", "min")
            best_pi = _best_methods(reg, MAIN_ORDER, "power_idx", "min")
            for m in MAIN_ORDER:
                if m not in reg:
                    continue
                mt = METHOD_TAG[m]
                sr_m, sr_s = _mean_sd(reg[m], "success_rate", 100.0)
                eb_m, eb_s = _mean_sd(reg[m], "battery_energy_j", 1.0)
                pi_m, pi_s = _mean_sd(reg[m], "power_idx", 1.0)
                macros[f"AAStress{stag}{mt}Sr"] = _fmt_pm(sr_m, sr_s, dec=1, bold=(m in best_sr), compact=True)
                macros[f"AAStress{stag}{mt}Eb"] = _fmt_pm(eb_m, eb_s, dec=0, bold=(m in best_eb), compact=True)
                macros[f"AAStress{stag}{mt}Pi"] = _fmt_pm(pi_m, pi_s, dec=2, bold=(m in best_pi), compact=True)

    # --- Inline prose macros ---
    def _gm(reg, m, k, scale=1.0):
        if m not in reg:
            return None
        mu, _ = _mean_sd(reg[m], k, scale)
        return mu

    if e1:
        for mn, m in (("AACalmSrSe", "se3_pusher"), ("AACalmSrWls", "active_set_wls"), ("AACalmSrDp", "dp_alloc"), ("AACalmSrAero", "aeroalloc_rl")):
            macros[mn] = _fmt_scalar(_gm(e1, m, "success_rate", 100.0), 1)
        macros["AACalmQuSe"] = _fmt_scalar(_gm(e1, "se3_pusher", "quad_u2"), 3)
        macros["AACalmQuDp"] = _fmt_scalar(_gm(e1, "dp_alloc", "quad_u2"), 3)
        macros["AACalmQuRedDpSe"] = _pct_red(_gm(e1, "dp_alloc", "quad_u2"), _gm(e1, "se3_pusher", "quad_u2"))
        for mn, m in (("AACalmPiSe", "se3_pusher"), ("AACalmPiDp", "dp_alloc"), ("AACalmPiAero", "aeroalloc_rl"), ("AACalmPiRes", "residual_ppo"), ("AACalmPiPpo", "ppo_scratch"), ("AACalmPiBc", "bc_ppo")):
            macros[mn] = _fmt_scalar(_gm(e1, m, "power_idx"), 3)
        macros["AACalmPiRedAeroRes"] = _pct_red(_gm(e1, "aeroalloc_rl", "power_idx"), _gm(e1, "residual_ppo", "power_idx"))
        macros["AACalmPiRedAeroPpo"] = _pct_red(_gm(e1, "aeroalloc_rl", "power_idx"), _gm(e1, "ppo_scratch", "power_idx"))

    if e2:
        for mn, m in (
            ("AARealSrSe", "se3_pusher"), ("AARealSrWls", "active_set_wls"), ("AARealSrDp", "dp_alloc"),
            ("AARealSrAero", "aeroalloc_rl"), ("AARealSrPpo", "ppo_scratch"), ("AARealSrBc", "bc_ppo"),
            ("AARealSrRes", "residual_ppo"), ("AARealSrEnergy", "energy_ppo"),
            ("AARealSrMatch", "matched_residual_ppo"), ("AARealSrHist", "hist_residual_ppo"),
        ):
            macros[mn] = _fmt_scalar(_gm(e2, m, "success_rate", 100.0), 1)
        macros["AARealToSe"] = _fmt_scalar(_gm(e2, "se3_pusher", "timeout_rate", 100.0), 1)
        macros["AARealToDp"] = _fmt_scalar(_gm(e2, "dp_alloc", "timeout_rate", 100.0), 1)
        macros["AARealToAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "timeout_rate", 100.0), 1)
        macros["AARealCrDp"] = _fmt_scalar(_gm(e2, "dp_alloc", "crash_rate", 100.0), 1)
        macros["AARealCrAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "crash_rate", 100.0), 1)
        macros["AARealOobAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "oob_rate", 100.0), 1)
        macros["AARealTsucAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "time_s_suc"), 1)
        macros["AARealTsucRes"] = _fmt_scalar(_gm(e2, "residual_ppo", "time_s_suc"), 1)
        macros["AARealTsucEnergy"] = _fmt_scalar(_gm(e2, "energy_ppo", "time_s_suc"), 1)
        macros["AARealQuSe"] = _fmt_scalar(_gm(e2, "se3_pusher", "quad_u2"), 3)
        macros["AARealQuDp"] = _fmt_scalar(_gm(e2, "dp_alloc", "quad_u2"), 3)
        macros["AARealQuAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "quad_u2"), 3)
        macros["AARealQuRedDpSe"] = _pct_red(_gm(e2, "dp_alloc", "quad_u2"), _gm(e2, "se3_pusher", "quad_u2"))
        for mn, m in (("AARealPiAero", "aeroalloc_rl"), ("AARealPiRes", "residual_ppo"), ("AARealPiEnergy", "energy_ppo"), ("AARealPiMatch", "matched_residual_ppo")):
            macros[mn] = _fmt_scalar(_gm(e2, m, "power_idx"), 3)
        pa = _gm(e2, "aeroalloc_rl", "power_idx")
        macros["AARealPiRedAeroRes"] = _pct_red(pa, _gm(e2, "residual_ppo", "power_idx"))
        macros["AARealPiRedAeroPpo"] = _pct_red(pa, _gm(e2, "ppo_scratch", "power_idx"))
        macros["AARealPiRedAeroBc"] = _pct_red(pa, _gm(e2, "bc_ppo", "power_idx"))
        macros["AARealPiRedAeroEnergy"] = _pct_red(pa, _gm(e2, "energy_ppo", "power_idx"))
        macros["AARealEidxAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "energy_idx"), 1)
        macros["AARealEidxRes"] = _fmt_scalar(_gm(e2, "residual_ppo", "energy_idx"), 1)
        macros["AARealEidxEnergy"] = _fmt_scalar(_gm(e2, "energy_ppo", "energy_idx"), 1)
        ea = _gm(e2, "aeroalloc_rl", "battery_energy_j")
        er = _gm(e2, "residual_ppo", "battery_energy_j")
        ee = _gm(e2, "energy_ppo", "battery_energy_j")
        macros["AARealEbatAero"] = _fmt_scalar(ea, 0)
        macros["AARealEbatRes"] = _fmt_scalar(er, 0)
        macros["AARealEbatEnergy"] = _fmt_scalar(ee, 0)
        macros["AARealEbatMatch"] = _fmt_scalar(_gm(e2, "matched_residual_ppo", "battery_energy_j"), 0)
        macros["AARealEbatRedAeroRes"] = _pct_red(ea, er)
        macros["AARealEbatRedAeroEnergy"] = _pct_red(ea, ee)
        ra = _gm(e2, "aeroalloc_rl", "peak_roll_deg")
        rr = _gm(e2, "residual_ppo", "peak_roll_deg")
        macros["AARealRollAero"] = _fmt_scalar(ra, 1)
        macros["AARealRollRes"] = _fmt_scalar(rr, 1)
        macros["AARealRollEnergy"] = _fmt_scalar(_gm(e2, "energy_ppo", "peak_roll_deg"), 1)
        if ra is not None and rr is not None:
            macros["AARealRollDropRes"] = f"{rr - ra:.1f}"
        macros["AARealInvAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "inv_roll_frac", 100.0), 1)
        macros["AARealInvRes"] = _fmt_scalar(_gm(e2, "residual_ppo", "inv_roll_frac", 100.0), 1)
        macros["AARealInvNoOcp"] = _fmt_scalar(_gm(e2, "ablation_no_ocp_rew", "inv_roll_frac", 100.0), 1)
        macros["AARealDuAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "du_norm"), 3)
        macros["AARealDuNoGate"] = _fmt_scalar(_gm(e2, "ablation_no_gate", "du_norm"), 3)

        macros["AAPvalPiRes"] = _fmt_pval_tex(holm_e2.get("power_idx", {}).get("residual_ppo"))
        macros["AAPvalPiEnergy"] = _fmt_pval_tex(holm_e2.get("power_idx", {}).get("energy_ppo"))
        macros["AAPvalEbatRes"] = _fmt_pval_tex(holm_e2.get("battery_energy_j", {}).get("residual_ppo"))
        macros["AAPvalEbatEnergy"] = _fmt_pval_tex(holm_e2.get("battery_energy_j", {}).get("energy_ppo"))
        macros["AAPvalRollRes"] = _fmt_pval_tex(holm_e2.get("peak_roll_deg", {}).get("residual_ppo"))
        macros["AAPvalQuAblSe"] = _fmt_pval_tex(holm_e3.get("quad_u2", {}).get("ablation_se3_base"))

        for mn, m in (
            ("AAAblSrAero", "aeroalloc_rl"), ("AAAblSrNoGate", "ablation_no_gate"),
            ("AAAblSrNoHist", "ablation_no_hist"), ("AAAblSrSeBase", "ablation_se3_base"),
            ("AAAblSrNoOcp", "ablation_no_ocp_rew"),
        ):
            macros[mn] = _fmt_scalar(_gm(e2, m, "success_rate", 100.0), 1)
        macros["AAAblQuAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "quad_u2"), 3)
        macros["AAAblQuSeBase"] = _fmt_scalar(_gm(e2, "ablation_se3_base", "quad_u2"), 3)
        macros["AAAblSurfAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "surf_abs"), 3)
        macros["AAAblSurfSeBase"] = _fmt_scalar(_gm(e2, "ablation_se3_base", "surf_abs"), 3)
        macros["AAAblRollAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "peak_roll_deg"), 1)
        macros["AAAblRollNoOcp"] = _fmt_scalar(_gm(e2, "ablation_no_ocp_rew", "peak_roll_deg"), 1)
        macros["AAAblEbatAero"] = _fmt_scalar(_gm(e2, "aeroalloc_rl", "battery_energy_j"), 0)
        macros["AAAblEbatNoOcp"] = _fmt_scalar(_gm(e2, "ablation_no_ocp_rew", "battery_energy_j"), 0)

        # Summary ranges
        reds_p = []
        reds_e = []
        for b in ("ppo_scratch", "bc_ppo", "residual_ppo", "energy_ppo", "matched_residual_ppo", "hist_residual_ppo"):
            pb = _gm(e2, b, "power_idx")
            eb = _gm(e2, b, "battery_energy_j")
            if pa is not None and pb is not None and pb > 0:
                reds_p.append((pb - pa) / pb * 100.0)
            if ea is not None and eb is not None and eb > 0:
                reds_e.append((eb - ea) / eb * 100.0)
        if reds_p:
            macros["AAPiRedRangeAero"] = f"{min(reds_p):.1f}--{max(reds_p):.1f}\\%"
        if reds_e:
            macros["AAEbatRedRangeAero"] = f"{min(reds_e):.1f}--{max(reds_e):.1f}\\%"

    srs_aero = []
    for reg in (e1, e2):
        v = _gm(reg, "aeroalloc_rl", "success_rate", 100.0)
        if v is not None:
            srs_aero.append(v)

    if e4:
        for mn, ck, m in (
            ("AAWindEightSrSe", "wind_8mps", "se3_pusher"),
            ("AAWindEightSrDp", "wind_8mps", "dp_alloc"),
            ("AAWindEightSrAero", "wind_8mps", "aeroalloc_rl"),
            ("AADryOneSrSe", "dryden_1.0", "se3_pusher"),
            ("AADryOneSrDp", "dryden_1.0", "dp_alloc"),
            ("AADryOneSrAero", "dryden_1.0", "aeroalloc_rl"),
            ("AAMassHiSrSe", "pm_mass_1.20", "se3_pusher"),
            ("AAMassHiSrDp", "pm_mass_1.20", "dp_alloc"),
            ("AAMassHiSrAero", "pm_mass_1.20", "aeroalloc_rl"),
            ("AAThrLoSrAero", "pm_thrust_0.80", "aeroalloc_rl"),
            ("AACgHiSrAero", "pm_cg_1.20", "aeroalloc_rl"),
            ("AALagTwoSrAero", "pm_delay_2", "aeroalloc_rl"),
        ):
            macros[mn] = _fmt_scalar(_gm(e4.get(ck, {}), m, "success_rate", 100.0), 1)
        macros["AAThrLoEbatAero"] = _fmt_scalar(_gm(e4.get("pm_thrust_0.80", {}), "aeroalloc_rl", "battery_energy_j"), 0)
        for ck in ("dryden_1.0", "wind_8mps"):
            v = _gm(e4.get(ck, {}), "aeroalloc_rl", "success_rate", 100.0)
            if v is not None:
                srs_aero.append(v)

    if e5:
        for mn, ck, m in (
            ("AAStormSrSe", "ood_storm", "se3_pusher"),
            ("AAStormSrDp", "ood_storm", "dp_alloc"),
            ("AAStormSrAero", "ood_storm", "aeroalloc_rl"),
            ("AAStormDrSrAero", "ood_storm_dr", "aeroalloc_rl"),
            ("AAFaultSrAero", "ood_fault", "aeroalloc_rl"),
            ("AADegSrSe", "ood_degraded", "se3_pusher"),
            ("AADegSrDp", "ood_degraded", "dp_alloc"),
            ("AADegSrAero", "ood_degraded", "aeroalloc_rl"),
            ("AAHoverSrSe", "hover_transition", "se3_pusher"),
            ("AAHoverSrDp", "hover_transition", "dp_alloc"),
            ("AAHoverSrAero", "hover_transition", "aeroalloc_rl"),
            ("AAHoverSrEnergy", "hover_transition", "energy_ppo"),
        ):
            macros[mn] = _fmt_scalar(_gm(e5.get(ck, {}), m, "success_rate", 100.0), 1)
        macros["AAStormEbatAero"] = _fmt_scalar(_gm(e5.get("ood_storm", {}), "aeroalloc_rl", "battery_energy_j"), 0)
        macros["AAStormEbatRes"] = _fmt_scalar(_gm(e5.get("ood_storm", {}), "residual_ppo", "battery_energy_j"), 0)
        macros["AAStormPiAero"] = _fmt_scalar(_gm(e5.get("ood_storm", {}), "aeroalloc_rl", "power_idx"), 2)
        for ck in ("ood_storm", "ood_fault"):
            v = _gm(e5.get(ck, {}), "aeroalloc_rl", "success_rate", 100.0)
            if v is not None:
                srs_aero.append(v)

    if srs_aero:
        macros["AASrRangeAero"] = f"{min(srs_aero):.1f}--{max(srs_aero):.1f}\\%"

    return macros, stats_report


def write_metrics_macros(tab_dir: Path, macros: dict[str, str], source_note: str):
    lines = [
        "% =====================================================================",
        "% AUTO-GENERATED by experiments/analysis/aggregate_v2.py — DO NOT EDIT.",
        f"% Source: {source_note}",
        "% =====================================================================",
        r"\providecommand{\pending}[1]{\textsf{\textcolor{gray}{[#1]}}}",
        r"\providecommand{\AApp}[2]{\begin{tabular}{@{}c@{}}#1\\[-1.2pt]#2\end{tabular}}",
        "",
    ]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    lines.append("")
    (tab_dir / "metrics_macros.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table1(tab_dir: Path):
    """Table II: Main comparison (two stacked sub-panels for crisp full-SD readability)."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main Quantitative Comparison Across Classical and Learning Baselines (v2 Paired Protocol: Disjoint Held-Out Seeds $\{2000\text{--}2003\}$, \AAProtoEpsPerSeed{} Episodes/Seed; 5 Training Seeds $\{7,13,21,42,77\}$ for Learned Policies, Sample Mean $\pm$ SD with $\mathrm{ddof}=1$; Rew.: B = Benchmark, O = OCP-Aligned. Global Best per Column in \textbf{Bold}; $^\ast p<0.05$, $^\dagger p<0.01$, $^\ddagger p<10^{-3}$ vs.\ AeroAlloc-RL After Holm--Bonferroni Correction).}",
        r"\label{tab:main_comparison}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l c c c c c c c c c @{}}",
        r"\toprule",
        r"\multicolumn{10}{@{}l}{\textbf{Part A: Mission Completion, Failure-Mode Breakdown, and Peak Attitude} (Columns 4--10: Realistic+DR)} \\",
        r"\midrule",
        r"Method & Rew. & Calm SR (\%) $\uparrow$ & Real.\ SR (\%) $\uparrow$ & CR (\%) $\downarrow$ & OOB (\%) $\downarrow$ & TO (\%) $\downarrow$ & $T_{\mathrm{suc}}$ (s) $\downarrow$ & $|\phi|_{\max}$ ($^\circ$) $\downarrow$ & $|\phi|\!>\!90^\circ$ (\%) $\downarrow$ \\",
        r"\midrule",
    ]
    for m in MAIN_ORDER:
        mt = METHOD_TAG[m]
        if m in ("ppo_scratch", "energy_ppo", "aeroalloc_rl"):
            lines.append(r"\midrule")
        lines.append(
            f"{METHOD_LABEL[m]} & {REW_TAG[m]} & \\AAMain{mt}CalmSr & \\AAMain{mt}Sr & "
            f"\\AAMain{mt}Cr & \\AAMain{mt}Oob & \\AAMain{mt}To & \\AAMain{mt}Tsuc & "
            f"\\AAMain{mt}Roll & \\AAMain{mt}Inv \\\\"
        )
    lines += [
        r"\midrule\midrule",
        r"\multicolumn{10}{@{}l}{\textbf{Part B: Propulsion Effort, Integrated \& Real Battery Energy, and Control Smoothness} (Realistic+DR)} \\",
        r"\midrule",
        r"Method & Rew. & WP (/4) $\uparrow$ & $\overline{\tilde{u}_3^2}$ $\downarrow$ & $P_{\mathrm{idx}}$ $\downarrow$ & $E_{\mathrm{idx}}$ (s-eq.) $\downarrow$ & $E_{\mathrm{bat}}$ (J) $\downarrow$ & $\|\Delta\mathbf{u}\|_2$ $\downarrow$ & $|\theta|_{\max}$ ($^\circ$) $\downarrow$ & Return $\uparrow$ \\",
        r"\midrule",
    ]
    for m in MAIN_ORDER:
        mt = METHOD_TAG[m]
        if m in ("ppo_scratch", "energy_ppo", "aeroalloc_rl"):
            lines.append(r"\midrule")
        lines.append(
            f"{METHOD_LABEL[m]} & {REW_TAG[m]} & \\AAMain{mt}Wp & \\AAMain{mt}QuTwo & "
            f"\\AAMain{mt}Pidx & \\AAMain{mt}Eidx & \\AAMain{mt}Ebat & \\AAMain{mt}Du & "
            f"\\AAMain{mt}Pitch & \\AAMain{mt}Ret \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ]
    (tab_dir / "table1_main_comparison.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table2(tab_dir: Path):
    """Table III: Controlled Ablation (E3) + Full-Loop Single-Step Latency (E6)."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled Single-Factor Ablations Under Realistic+DR (E3, 5 Seeds $\times$ \AAProtoEpsPerSeed{} Held-Out Episodes, Sample Mean $\pm$ SD) and Full-Loop 40~Hz Single-Step Inference Latency (E6, Batch Size 1, Including Allocator, History Update, Policy Forward Pass, and Gate Clipping; Global Best per Column in \textbf{Bold}).}",
        r"\label{tab:ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l c c c c c c c c c c c @{}}",
        r"\toprule",
        r"\multicolumn{12}{@{}l}{\textbf{Part A: Controlled Single-Factor Ablations} (Realistic+DR; Stacked Column Shows Top = CR, Bottom = OOB)} \\",
        r"\midrule",
        r"Variant & SR (\%) $\uparrow$ & \AApp{CR}{OOB} (\%) $\downarrow$ & TO (\%) $\downarrow$ & $T_{\mathrm{suc}}$ (s) $\downarrow$ & $\overline{\tilde{u}_3^2}$ $\downarrow$ & $P_{\mathrm{idx}}$ $\downarrow$ & $E_{\mathrm{idx}}$ $\downarrow$ & $E_{\mathrm{bat}}$ (J) $\downarrow$ & $\|\Delta\mathbf{u}\|_2$ $\downarrow$ & $|\phi|_{\max}$ ($^\circ$) $\downarrow$ & $|\phi|\!>\!90^\circ$ (\%) $\downarrow$ \\",
        r"\midrule",
    ]
    for m in ABL_ORDER:
        mt = METHOD_TAG[m]
        if m == "dp_alloc":
            lines.append(r"\midrule")
        lines.append(
            f"{METHOD_LABEL[m]} & \\AAAbl{mt}Sr & "
            f"\\AApp{{\\AAAbl{mt}Cr}}{{\\AAAbl{mt}Oob}} & \\AAAbl{mt}To & "
            f"\\AAAbl{mt}Tsuc & \\AAAbl{mt}QuTwo & \\AAAbl{mt}Pidx & \\AAAbl{mt}Eidx & "
            f"\\AAAbl{mt}Ebat & \\AAAbl{mt}Du & \\AAAbl{mt}Roll & \\AAAbl{mt}Inv \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{2.5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l c c c c c @{\hspace{4pt}}|@{\hspace{4pt}} l c c c c c @{}}",
        r"\toprule",
        r"\multicolumn{12}{@{}l}{\textbf{Part B: Full-Loop Single-Step Latency (ms)} --- CPU: \AACpuModel{} (\AACpuThreads{} threads); GPU: \AAGpuModel{}} \\",
        r"\midrule",
        r"Method & Mean & p50 & p95 & p99 & GPU p99 & Method & Mean & p50 & p95 & p99 & GPU p99 \\",
        r"\midrule",
    ]
    lat_left = ["se3_pusher", "active_set_wls", "dp_alloc", "ppo_scratch", "residual_ppo"]
    lat_right = ["matched_residual_ppo", "aeroalloc_rl", "ablation_no_gate", "ablation_no_hist", "ablation_se3_base"]
    for ml, mr in zip(lat_left, lat_right):
        tl, tr = METHOD_TAG[ml], METHOD_TAG[mr]
        lines.append(
            f"{METHOD_LABEL[ml]} & \\AAAbl{tl}LatCpuMean & \\AAAbl{tl}LatCpuPfifty & \\AAAbl{tl}LatCpuPnf & \\AAAbl{tl}LatCpuPnn & \\AAAbl{tl}LatGpuPnn & "
            f"{METHOD_LABEL[mr]} & \\AAAbl{tr}LatCpuMean & \\AAAbl{tr}LatCpuPfifty & \\AAAbl{tr}LatCpuPnf & \\AAAbl{tr}LatCpuPnn & \\AAAbl{tr}LatGpuPnn \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ]
    (tab_dir / "table2_ablation_efficiency.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table3(tab_dir: Path):
    """Table IV: Zero-Shot E4 Robustness Sweeps and E5 Compound OOD + Hover Transition."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Robustness (E4) and Compound OOD / Zero-Speed Hover-Transition Stress Tests (E5) on Disjoint Held-Out Seeds $\{2000\text{--}2003\}$ (Stacked Cells: Top = Success Rate \% $\pm$ SD, Bottom = Real Battery Energy $E_{\mathrm{bat}}$ [J] $\pm$ SD; Single-Parameter and Fixed-Plant OOD Regimes Use \texttt{domain\_randomize=False} and Explicit \texttt{\{scale\}} Multipliers; Global Best per Column in \textbf{Bold}).}",
        r"\label{tab:ood_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l " + " ".join(["c"] * len(STRESS_E4)) + r" @{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Part A: E4 Turbulence, Steady Wind, and Single-Parameter Mismatch} (Top: SR \%; Bottom: $E_{\mathrm{bat}}$ J)} \\",
        r"\midrule",
        "Method & " + " & ".join(lbl for _, _, lbl in STRESS_E4) + r" \\",
        r"\midrule",
    ]
    for m in MAIN_ORDER:
        mt = METHOD_TAG[m]
        if m in ("ppo_scratch", "energy_ppo", "aeroalloc_rl"):
            lines.append(r"\midrule")
        cells = [f"\\AApp{{\\AAStress{stag}{mt}Sr}}{{\\AAStress{stag}{mt}Eb}}" for _, stag, _ in STRESS_E4]
        lines.append(f"{METHOD_LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{2.5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l " + " ".join(["c"] * len(STRESS_E5)) + r" @{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{Part B: E5 Compound OOD Regimes and Zero-Speed Hover Takeoff Transition} (Top: SR \%; Bottom: $E_{\mathrm{bat}}$ J)} \\",
        r"\midrule",
        "Method & " + " & ".join(lbl for _, _, lbl in STRESS_E5) + r" \\",
        r"\midrule",
    ]
    for m in MAIN_ORDER:
        mt = METHOD_TAG[m]
        if m in ("ppo_scratch", "energy_ppo", "aeroalloc_rl"):
            lines.append(r"\midrule")
        cells = [f"\\AApp{{\\AAStress{stag}{mt}Sr}}{{\\AAStress{stag}{mt}Eb}}" for _, stag, _ in STRESS_E5]
        lines.append(f"{METHOD_LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ]
    (tab_dir / "table3_ood_summary.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Aggregate v2 results into LaTeX macros and tables.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--tab-dir", type=Path, default=DEFAULT_TAB_DIR)
    ap.add_argument("--pending", action="store_true", help="Emit all metric macros as \\pending{TBD}.")
    ap.add_argument("--stats-out", type=Path, default=None, help="Optional JSON path to save Holm-Bonferroni p-values.")
    args = ap.parse_args()

    args.tab_dir.mkdir(parents=True, exist_ok=True)
    macros, stats_report = compute_macros(args.results_dir, pending_only=args.pending)
    note = "PENDING GPU RETRAINING (all metrics set to TBD)" if args.pending else str(args.results_dir)
    write_metrics_macros(args.tab_dir, macros, note)
    write_table1(args.tab_dir)
    write_table2(args.tab_dir)
    write_table3(args.tab_dir)
    if args.stats_out is not None and stats_report:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats_report, indent=2), encoding="utf-8")
    elif not args.pending and stats_report and (args.results_dir / "eval_summary").exists():
        (args.results_dir / "eval_summary" / "stats_holm.json").write_text(
            json.dumps(stats_report, indent=2), encoding="utf-8"
        )
    print(f"AGGREGATE_V2_DONE ({len(macros)} macros, pending={args.pending}) -> {args.tab_dir}", flush=True)


if __name__ == "__main__":
    main()

"""One-click v2 end-to-end retraining, evaluation, aggregation & plotting pipeline.

Usage:
  # Tiny CPU-safe end-to-end smoke test (does NOT touch GPU memory):
  python experiments/scripts/run_retrain_all.py --smoke

  # Full 5-seed GPU retrain + E1-E6 eval + tables/macros + Fig. 3-7 PDFs:
  python experiments/scripts/run_retrain_all.py

  # Resume / evaluate + aggregate only (if checkpoints are already in results_v2):
  python experiments/scripts/run_retrain_all.py --skip-train

All outputs are written to ``experiments/results_v2/`` (leaving archival
``experiments/results/`` strictly untouched), and manuscript macros/tables/figures
are updated automatically in ``manuscript/tables/`` and ``manuscript/images/figures/``
(or into ``--tab-dir`` / ``--fig-dir`` during isolated smoke tests).
"""

import argparse
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_EXP = _SCRIPTS.parent
_PAPER = _EXP.parent
_ANALYSIS = _EXP / "analysis"


def _run(cmd: list[str], label: str):
    print(f"\n========== [{label}] ==========", flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser(description="One-click AeroAlloc-RL v2 retrain & evaluation pipeline.")
    ap.add_argument("--smoke", action="store_true", help="Run tiny CPU-only end-to-end smoke test (num_envs=2, 1 seed, 2 updates).")
    ap.add_argument("--results-dir", type=Path, default=None, help="Output results directory (default: experiments/results_v2).")
    ap.add_argument("--tab-dir", type=Path, default=None, help="Target LaTeX tables directory (default: manuscript/tables).")
    ap.add_argument("--fig-dir", type=Path, default=None, help="Target PDF figures directory (default: manuscript/images/figures).")
    ap.add_argument("--backend", choices=("gpu", "cpu"), default=None)
    ap.add_argument("--seeds", default=None, help="Training seeds (default: 7,13,21,42,77; smoke: 7).")
    ap.add_argument("--test-seeds", default=None, help="Held-out eval seeds (default: 2000,2001,2002,2003; smoke: 2000).")
    ap.add_argument("--methods", default=None, help="Subset of methods to train (comma-separated).")
    ap.add_argument("--num-envs", type=int, default=None, help="Training envs (default: 1024; smoke: 2).")
    ap.add_argument("--eval-envs", type=int, default=None, help="Eval envs per test seed (default: 64 -> 256 eps/seed; smoke: 2).")
    ap.add_argument("--updates", type=int, default=None, help="PPO updates (default: 500; smoke: 2).")
    ap.add_argument("--suite", default="e1,e2,e3,e4,e5,e6")
    ap.add_argument("--skip-unit-tests", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-aggregate", action="store_true")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        results_dir = args.results_dir or (_EXP / "results_v2_smoke")
        tab_dir = args.tab_dir or (results_dir / "_tables")
        fig_dir = args.fig_dir or (results_dir / "_figures")
        backend = args.backend or "cpu"
        seeds = args.seeds or "7"
        test_seeds = args.test_seeds or "2000"
        train_methods = args.methods or "aeroalloc_rl,energy_ppo,bc_ppo,matched_residual_ppo"
        eval_methods = "se3_pusher,active_set_wls,dp_alloc," + train_methods
        num_envs = args.num_envs or 2
        eval_envs = args.eval_envs or 2
        updates = args.updates or 2
        steps_per_env = 8
        epochs = 1
        max_eval_steps = 8
        lat_warmup, lat_iters = 2, 5
        e4_cases = "dryden_0.0,dryden_0.3,pm_thrust_0.80,pm_cg_1.20"
        e5_cases = "ood_storm,ood_degraded,hover_transition"
        evidence_type = "Pilot"
    else:
        results_dir = args.results_dir or (_EXP / "results_v2")
        tab_dir = args.tab_dir or (_PAPER / "manuscript" / "tables")
        fig_dir = args.fig_dir or (_PAPER / "manuscript" / "images" / "figures")
        backend = args.backend or "gpu"
        seeds = args.seeds or "7,13,21,42,77"
        test_seeds = args.test_seeds or "2000,2001,2002,2003"
        train_methods = args.methods
        eval_methods = None
        num_envs = args.num_envs or 1024
        eval_envs = args.eval_envs or 64
        updates = args.updates or 500
        steps_per_env = 64
        epochs = 10
        max_eval_steps = None
        lat_warmup, lat_iters = 50, 500
        e4_cases = None
        e5_cases = None
        evidence_type = "Test"

    py = sys.executable

    if not args.skip_unit_tests:
        cmd = [py, str(_SCRIPTS / "verify_allocator.py")]
        if args.smoke:
            cmd.append("--with-env")
        _run(cmd, "UNIT TESTS")

    if not args.skip_train:
        cmd = [
            py, str(_SCRIPTS / "run_train_all.py"),
            "--results-dir", str(results_dir),
            "--backend", backend,
            "--seeds", seeds,
            "--num-envs", str(num_envs),
            "--updates", str(updates),
            "--num-steps-per-env", str(steps_per_env),
            "--num-learning-epochs", str(epochs),
            "--evidence-type", evidence_type,
        ]
        if train_methods:
            cmd += ["--methods", train_methods]
        if args.smoke:
            cmd += ["--bc-epochs", "1", "--bc-steps", "12", "--bc-batch-size", "8", "--bc-allow-failed"]
        if args.overwrite:
            cmd.append("--overwrite")
        _run(cmd, "TRAIN")

    if not args.skip_eval:
        cmd = [
            py, str(_SCRIPTS / "run_eval_e1_e6.py"),
            "--results-dir", str(results_dir),
            "--backend", backend,
            "--seeds", seeds,
            "--test-seeds", test_seeds,
            "--num-envs", str(eval_envs),
            "--suite", args.suite,
            "--latency-warmup", str(lat_warmup),
            "--latency-iters", str(lat_iters),
        ]
        if eval_methods:
            cmd += ["--methods", eval_methods, "--e2-methods", eval_methods]
        if max_eval_steps is not None:
            cmd += ["--max-steps", str(max_eval_steps)]
        if e4_cases:
            cmd += ["--e4-cases", e4_cases]
        if e5_cases:
            cmd += ["--e5-cases", e5_cases]
        _run(cmd, "EVALUATE E1-E6")

    if not args.skip_aggregate:
        _run(
            [
                py, str(_ANALYSIS / "aggregate_v2.py"),
                "--results-dir", str(results_dir),
                "--tab-dir", str(tab_dir),
            ],
            "AGGREGATE MACROS & TABLES",
        )

    if not args.skip_figures:
        _run(
            [
                py, str(_ANALYSIS / "generate_paper_figures.py"),
                "--results-dir", str(results_dir),
                "--fig-dir", str(fig_dir),
            ],
            "GENERATE FIGURES (FIG. 3-7)",
        )

    print(f"\nPIPELINE_COMPLETE -> results={results_dir} tables={tab_dir} figures={fig_dir}", flush=True)


if __name__ == "__main__":
    main()

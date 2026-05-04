"""
Full pipeline orchestrator (Windows-friendly Python version of run_all.sh).
Usage:
  python experiments/run_all.py                  # full run
  python experiments/run_all.py --phase 1        # main experiments only
  python experiments/run_all.py --phase 2        # ablation only
  python experiments/run_all.py --phase 3        # analysis only
  python experiments/run_all.py --seeds 42 123   # custom seeds
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

METHODS  = ["frozen_probe", "ia3", "loreft", "deep_supervision", "houlsby", "ss_adp"]
DATASETS = ["sst2", "ag_news", "imdb", "mnli"]
SEEDS    = [42, 123, 456, 789, 1024]
AXES     = ["segment_position", "segment_depth", "aux_dim", "loss_lambda", "num_segments"]


def run(cmd, label=""):
    print(f"\n>>> {label or ' '.join(cmd)}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0
    status = "OK" if r.returncode == 0 else f"FAILED (code {r.returncode})"
    print(f"    {status}  [{elapsed:.0f}s]")
    return r.returncode == 0


def phase1(seeds, device):
    print("\n" + "="*60)
    print(" PHASE 1: MAIN EXPERIMENTS")
    print("="*60)
    total = len(METHODS) * len(DATASETS) * len(seeds)
    done = skipped = failed = 0
    for method in METHODS:
        for ds in DATASETS:
            for seed in seeds:
                out = ROOT / "results" / "main" / f"{method}_{ds}_seed{seed}_result.json"
                if out.exists():
                    print(f"  SKIP  {method}/{ds}/seed{seed}")
                    skipped += 1
                    continue
                label = f"{method} | {ds} | seed={seed}"
                ok = run([sys.executable, "experiments/run_main.py",
                          "--method", method, "--dataset", ds,
                          "--seed", str(seed), "--device", device,
                          "--out_dir", "results/main"], label)
                if ok:
                    done += 1
                else:
                    failed += 1
                    print(f"  FAILED: {label} — continuing...")
    print(f"\nPhase 1 done: {done} ran, {skipped} skipped, {failed} failed")
    return failed == 0


def phase2(device):
    print("\n" + "="*60)
    print(" PHASE 2: ABLATION STUDIES (SST-2, seed=42)")
    print("="*60)
    failed = 0
    for axis in AXES:
        ok = run([sys.executable, "experiments/run_ablation.py",
                  "--axis", axis, "--dataset", "sst2", "--seed", "42",
                  "--device", device, "--out_dir", "results/ablation"],
                 f"ablation: {axis}")
        if not ok:
            failed += 1
    print(f"\nPhase 2 done: {len(AXES)-failed}/{len(AXES)} axes succeeded")
    return failed == 0


def phase3():
    print("\n" + "="*60)
    print(" PHASE 3: ANALYSIS & FIGURES")
    print("="*60)
    cmds = [
        ([sys.executable, "analysis/collect_results.py",
          "--results_dir", "results/main",     "--out_dir", "tables"],
         "collect main results"),
        ([sys.executable, "analysis/collect_results.py",
          "--results_dir", "results/ablation", "--out_dir", "tables", "--mode", "ablation"],
         "collect ablation results"),
        ([sys.executable, "analysis/plot_results.py",
          "--tables_dir",  "tables",           "--out_dir", "figures"],
         "generate figures"),
        ([sys.executable, "analysis/stat_tests.py",
          "--results_dir", "results/main",     "--tables_dir", "tables"],
         "statistical tests"),
    ]
    for cmd, label in cmds:
        run(cmd, label)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase",  type=int, default=0,
                   help="1=main, 2=ablation, 3=analysis, 0=all")
    p.add_argument("--seeds",  type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    t_start = time.time()
    if args.phase in (0, 1):
        phase1(args.seeds, args.device)
    if args.phase in (0, 2):
        phase2(args.device)
    if args.phase in (0, 3):
        phase3()

    total = time.time() - t_start
    h, m = divmod(int(total), 3600)
    m, s = divmod(m, 60)
    print(f"\nTotal time: {h}h {m}m {s}s")
    print("Results in results/main/  results/ablation/")
    print("Tables  in tables/")
    print("Figures in figures/")


if __name__ == "__main__":
    main()

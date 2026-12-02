"""Re-run every scenario and regenerate the figures under scenarios/plots/.

    python regenerate_plots.py                 # everything, slowest last
    python regenerate_plots.py --fast          # skip runs over a minute
    python regenerate_plots.py --only impulsive
    python regenerate_plots.py --list

Each scenario runs in its own subprocess with MPLBACKEND=Agg, so one failure
or hang cannot take the rest down, and none of them can open a window. Every
run carries a timeout: a 90-day transfer in a single solve_ivp call has been
observed to never terminate, burning a core for hours, so an unbounded run
here is not a theoretical risk.

Output is collected into scenarios/results.md rather than per-scenario log
files, with absolute paths rewritten and timings omitted, so a `git diff`
there shows only numbers that actually moved. It is a record, not a test:
a diff says something changed, a test says it is wrong.

Exit status is the number of scenarios that failed, so CI can gate on it.
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).parent
PLOT_DIR = REPO / "scenarios" / "plots"


@dataclass
class Run:
    """One scenario invocation.

    name    : label and, where `plots` is unset, the output directory under
              scenarios/plots/.
    argv    : arguments after `python`, run from the repo root.
    budget  : seconds before the run is killed. Generous; these are wall
              times on a quiet machine times roughly three.
    plots   : output directory if it differs from `name`.
    """

    name: str
    argv: list[str]
    budget: float
    plots: str | None = None
    tags: set[str] = field(default_factory=set)

    @property
    def out_dir(self) -> Path:
        return PLOT_DIR / (self.plots or self.name)


def _module(name: str, *args: str) -> list[str]:
    return ["-m", f"scenarios.{name}", *args]


def _call(name: str, *, show: str = "show=False") -> list[str]:
    """Scenarios with no argparse are driven through their run() directly."""
    return ["-c", f"import scenarios.{name} as m; m.run({show})"]


RUNS: list[Run] = [
    # --- fast: seconds ---
    Run("walker_leo", _call("walker_leo"), 120),
    Run("phased_array", _call("phased_array"), 120),
    Run("phased_array_thrust", _call("phased_array_thrust"), 180),
    Run("low_thrust_drift", _call("low_thrust_drift"), 300),
    # --- minutes ---
    Run("cape_canaveral_sso", _module("cape_canaveral_sso", "--no-show"), 600,
        tags={"slow"}),
    Run("vandenberg_sso", _module("vandenberg_sso", "--no-show"), 600,
        tags={"slow"}),
    Run("gps_impulsive_full_hohmann",
        _module("gps_impulsive", "--mode", "full", "--deadline", "5",
                "--no-show"), 900, tags={"slow"}),
    Run("gps_impulsive_drift_plane3",
        _module("gps_impulsive_drift", "--plane", "3", "--no-show"), 900,
        tags={"slow", "noplots"}),
    Run("gps_deployment_one", _module("gps_deployment", "--mode", "one",
                                      "--no-show"), 900, tags={"slow"}),
    Run("gps_deployment_one_ruggiero_sat4",
        _module("gps_deployment", "--mode", "one", "--satellite", "4",
                "--control", "ruggiero", "--max-days", "70", "--no-show"),
        1800, tags={"slow"}),
    Run("raan_phasing", _module("raan_phasing", "--no-show"), 900,
        tags={"slow"}),
    # --- text only, no figures, but they should still run clean ---
    Run("impulsive_pareto", _module("impulsive_pareto"), 900,
        tags={"slow", "noplots"}),
    Run("apa_reproduction", _module("apa_reproduction", "--no-polish"), 900,
        tags={"slow", "noplots"}),
]


def png_count(directory: Path) -> int:
    return len(list(directory.glob("*.png"))) if directory.is_dir() else 0


def normalise(text: str) -> str:
    """Strip anything that differs between machines or between runs."""
    return text.replace(str(REPO) + "/", "").replace(str(REPO), ".")


def execute(run: Run) -> tuple[str, float, int, str]:
    """Run one scenario. Returns (status, wall seconds, figures, output)."""
    before = png_count(run.out_dir)
    env = os.environ | {"MPLBACKEND": "Agg", "PYTHONPATH": str(REPO)}
    started = time.perf_counter()
    try:
        done = subprocess.run(
            [sys.executable, *run.argv], cwd=REPO, env=env,
            capture_output=True, text=True, timeout=run.budget, check=True,
        )
        status, output = "ok", done.stdout
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or ""
        status = "TIMEOUT"
        output = (raw.decode() if isinstance(raw, bytes) else raw)
        output += f"\n*** killed after {run.budget:.0f} s ***"
    except subprocess.CalledProcessError as exc:
        status = "FAILED"
        output = (exc.stdout or "") + (exc.stderr or "")
    elapsed = time.perf_counter() - started
    return status, elapsed, max(png_count(run.out_dir), before), normalise(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="substring filter on the scenario name")
    parser.add_argument("--fast", action="store_true",
                        help="skip runs tagged slow")
    parser.add_argument("--list", action="store_true",
                        help="print the runs and exit")
    args = parser.parse_args()

    runs = [r for r in RUNS
            if (not args.only or args.only in r.name)
            and not (args.fast and "slow" in r.tags)]
    if args.list:
        for r in runs:
            print(f"  {r.name:36} budget {r.budget:5.0f}s  "
                  f"python {' '.join(r.argv)}")
        return 0
    if not runs:
        print("no scenarios matched")
        return 0

    results_path = REPO / "scenarios" / "results.md"
    print(f"{len(runs)} scenario(s); results -> "
          f"{results_path.relative_to(REPO)}\n")
    header = f"{'scenario':38} {'status':>8} {'wall':>8} {'figures':>8}"
    print(header)
    print("-" * len(header))

    failures, total, sections = [], 0.0, []
    for run in runs:
        # Carriage-return progress only helps on a terminal; piped or
        # captured, it just leaves the word "running" in the transcript.
        if sys.stdout.isatty():
            print(f"{run.name:38} {'running':>8}", end="\r", flush=True)
        status, elapsed, figures, output = execute(run)
        total += elapsed
        shown = "-" if "noplots" in run.tags else str(figures)
        print(f"{run.name:38} {status:>8} {elapsed:7.1f}s {shown:>8}", flush=True)
        if status != "ok":
            failures.append((run.name, status))
            for line in output.strip().splitlines()[-12:]:
                print(f"      | {line}")
        sections.append(
            f"## {run.name}\n\n"
            f"`python {' '.join(run.argv)}` -> **{status}**\n\n"
            f"```\n{output.strip() or '(no output)'}\n```\n"
        )

    # Wall times are deliberately not recorded: they differ every run and
    # would bury the numbers that matter under noise.
    results_path.write_text(
        "# Scenario results\n\n"
        "Regenerated by `python regenerate_plots.py`. Timings are omitted and "
        "absolute paths rewritten, so a `git diff` here shows only numbers "
        "that actually moved.\n\n"
        f"{len(runs) - len(failures)}/{len(runs)} scenarios ok.\n\n"
        + "\n".join(sections)
    )

    print(f"\n{len(runs) - len(failures)}/{len(runs)} ok in {total / 60:.1f} min")
    print(f"results written to {results_path.relative_to(REPO)}")
    return len(failures)


if __name__ == "__main__":
    raise SystemExit(main())

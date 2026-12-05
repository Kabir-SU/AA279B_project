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

try:  # optional: the bar is a convenience, not a dependency
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

REPO = Path(__file__).parent
PLOT_DIR = REPO / "scenarios" / "plots"


@dataclass
class Run:
    """One scenario invocation.

    name     : label and, where `plots` is unset, the output directory under
               scenarios/plots/.
    argv     : arguments after `python`, run from the repo root.
    observed : wall seconds for this run on an otherwise idle machine,
               measured 2026-12-01. The timeout derives from it, so
               re-measure and update here rather than tuning a magic number.
    plots    : output directory if it differs from `name`.
    """

    name: str
    argv: list[str]
    observed: float
    plots: str | None = None
    tags: set[str] = field(default_factory=set)

    @property
    def budget(self) -> float:
        """Seconds before the run is killed: 3x observed, floor 30 s.

        Tight on purpose. The budget is the only thing between a wedged
        integrator and a core burning for hours -- that has happened here,
        for 13 hours -- so a generous budget defeats the point. The floor
        absorbs a loaded machine without hiding a genuine hang.
        """
        return max(30.0, 3.0 * self.observed)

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
    Run("walker_leo", _call("walker_leo"), 2.0),
    Run("phased_array", _call("phased_array"), 1.0),
    Run("phased_array_thrust", _call("phased_array_thrust"), 4.1),
    Run("low_thrust_drift", _call("low_thrust_drift"), 19.6),
    # --- minutes ---
    Run("cape_canaveral_sso", _module("cape_canaveral_sso", "--no-show"), 175.0,
        tags={"slow"}),
    Run("vandenberg_sso", _module("vandenberg_sso", "--no-show"), 12.7,
        tags={"slow"}),
    Run("gps_impulsive_full_hohmann",
        _module("gps_impulsive", "--mode", "full", "--deadline", "5",
                "--no-show"), 9.2, tags={"slow"}),
    Run("gps_impulsive_drift_plane3",
        _module("gps_impulsive_drift", "--plane", "3", "--no-show"), 5.9,
        tags={"slow", "noplots"}),
    Run("gps_deployment_one", _module("gps_deployment", "--mode", "one",
                                      "--no-show"), 38.1, tags={"slow"}),
    Run("gps_deployment_one_ruggiero_sat4",
        _module("gps_deployment", "--mode", "one", "--satellite", "4",
                "--control", "ruggiero", "--max-days", "70",
                "--phase-days", "40", "--no-show"),
        89.0, tags={"slow"}),
    # Ruggiero on the mee/ package's own GPS scenario, so the feedback law
    # and the MEE optimizer can be compared on one problem.
    Run("gps_mee_ruggiero", _module("gps_mee_ruggiero"), 95.6,
        tags={"slow", "noplots"}),
    # All 24 slots, 10 worker processes; measured 2026-12-04 on 10 cores.
    Run("gps_mee_ruggiero_constellation",
        _module("gps_mee_ruggiero", "--constellation"), 1172.0,
        tags={"slow", "noplots"}),
    Run("raan_phasing", _module("raan_phasing", "--no-show"), 62.3,
        tags={"slow"}),
    # leo_to_geo (LEO->LEO) is deliberately absent: its NLP does not
    # converge and validating the resulting plan ran past 19 min.
    Run("leo_to_geo_case_a", _call("leo_to_geo_case_a"), 159.0,
        tags={"slow"}),
    # --- text only, no figures, but they should still run clean ---
    Run("impulsive_pareto", _module("impulsive_pareto"), 7.1,
        tags={"slow", "noplots"}),
    Run("branch_comparison", _module("branch_comparison"), 4.9,
        tags={"noplots"}),
    Run("apa_reproduction", _module("apa_reproduction", "--no-polish"), 79.1,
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


def write_results(path: Path, sections: list[str], ok: int, total: int,
                  finished: bool) -> None:
    """Rewrite the results file. Called after every scenario, not just at the
    end: a run that is killed or times out partway should still leave the
    results it had already earned."""
    state = (f"{ok}/{total} scenarios ok." if finished
             else f"**In progress** -- {len(sections)}/{total} run, {ok} ok.")
    path.write_text(
        "# Scenario results\n\n"
        "Regenerated by `python regenerate_plots.py`. Timings are omitted and "
        "absolute paths rewritten, so a `git diff` here shows only numbers "
        "that actually moved.\n\n"
        f"{state}\n\n" + "\n".join(sections)
    )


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
            print(f"  {r.name:36} ~{r.observed:5.1f}s  kill at {r.budget:5.0f}s  "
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

    # The bar advances by each run's expected time, not by scenario count:
    # these range from under a second to several minutes, so "4 of 13 done"
    # would claim 31% when barely 2% of the work has happened.
    use_bar = tqdm is not None and sys.stdout.isatty()
    bar = tqdm(total=sum(r.observed for r in runs), unit="s", unit_scale=False,
               bar_format="{l_bar}{bar}| {percentage:3.0f}% est") if use_bar else None
    emit = bar.write if bar else print

    failures, total, sections = [], 0.0, []
    write_results(results_path, [], 0, len(runs), finished=False)
    for run in runs:
        if bar:
            bar.set_description(f"{run.name[:30]:30}")
        elif sys.stdout.isatty():
            print(f"{run.name:38} {'running':>8}", end="\r", flush=True)
        status, elapsed, figures, output = execute(run)
        total += elapsed
        shown = "-" if "noplots" in run.tags else str(figures)
        emit(f"{run.name:38} {status:>8} {elapsed:7.1f}s {shown:>8}")
        if bar:
            bar.update(run.observed)
        if status != "ok":
            failures.append((run.name, status))
            for line in output.strip().splitlines()[-12:]:
                emit(f"      | {line}")
        sections.append(
            f"## {run.name}\n\n"
            f"`python {' '.join(run.argv)}` -> **{status}**\n\n"
            f"```\n{output.strip() or '(no output)'}\n```\n"
        )
        write_results(results_path, sections, len(sections) - len(failures),
                      len(runs), finished=False)

    write_results(results_path, sections, len(runs) - len(failures),
                  len(runs), finished=True)

    if bar:
        bar.close()
    print(f"\n{len(runs) - len(failures)}/{len(runs)} ok in {total / 60:.1f} min")
    print(f"results written to {results_path.relative_to(REPO)}")
    return len(failures)


if __name__ == "__main__":
    raise SystemExit(main())

"""Bunch of sats in one orbit"""

from pathlib import Path

import numpy as np
from constants import MIN_TO_SEC
from plots import finish_plots, summary
from sim import Satellite, Simulator

NAME = Path(__file__).stem


def run(show=True):
    phases = [0, 60, 120, 180, 240, 300]
    sats = [
        Satellite.from_elements(
            elements=(7000.0, 0.001, np.deg2rad(55.0), 0.0, 0.0, np.deg2rad(phase)),
            mass=100.0,
            area=1.0,
            cd=2.2,
        )
        for phase in phases
    ]

    t_span = 5 * MIN_TO_SEC

    sim = Simulator(sats, perturbations=("J2", "drag"))
    times, states = sim.propagate(
        (0.0, t_span),
        t_eval=np.linspace(0.0, t_span, 1000),
    )
    summary(times, states, sats, name=NAME, show=False, plot_endpoints=True)
    finish_plots(show)
    return times, states


if __name__ == "__main__":
    run()

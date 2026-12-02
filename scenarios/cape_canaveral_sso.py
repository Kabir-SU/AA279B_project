"""300 km, 51.6 deg circular insertion above Cape Canaveral -> 600 km dawn-dusk SSO.

Run: python -m scenarios.cape_canaveral_sso [--no-eclipses] [--no-show]
Starts after rocket ascent. Launch orientation is chosen for a dawn-dusk plane;
time zero is an idealized equinox, not a specified calendar launch date.

The transfer itself lives in `_sso.py`, shared with the Vandenberg case.
"""

import argparse

from scenarios._sso import CAPE_CANAVERAL
from scenarios._sso import run as _run


def run(show=True, eclipses=True, control=None):
    return _run(CAPE_CANAVERAL, show=show, eclipses=eclipses, control=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--eclipses", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--control", choices=("open-loop", "ruggiero"),
        help="Override the site's steering law. Doing so drops the "
             "calibrated launch-node offset, which belongs to the law it "
             "was measured with.",
    )
    args = parser.parse_args()
    run(show=not args.no_show, eclipses=args.eclipses, control=args.control)

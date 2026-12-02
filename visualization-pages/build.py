"""Rebuild every interactive page in this folder.

    PYTHONPATH=. python3 visualization-pages/build.py

Seconds, because the one slow input -- two full Cape propagations -- is
cached in data/cape.json. Re-export that separately when the steering laws
or the SSO scenario change:

    PYTHONPATH=. python3 visualization-pages/export_cape.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import cape_transfer
import crossover
import orbit_3d
import steering
import trapezoid
import walker_shell

PAGES = [
    (crossover, "crossover",
     "Where impulsive and electric cross over",
     ("Wet mass per satellite at equal delivered payload, with the power-chain "
     "specific mass on a slider. The crossover date moves across the 10-30 kg/kW "
     "band; the hard floor below 40 days does not.")),
    (trapezoid, "trapezoid",
     "Why phase is cheap and the node is not",
     ("Phase and node response to the same semimajor-axis offset, on a log axis. "
     "The vertical gap is why the two are corrected in separate stages.")),
    (cape_transfer, "cape_transfer",
     "Open-loop steering against feedback",
     ("The same 46-degree transfer flown twice. One decays into the 120 km guard "
     "on day 49; the other arrives. Real propagator output.")),
    (orbit_3d, "orbit_3d",
     "The two transfers as moving orbits",
     ("Play the osculating orbit forward. One ellipse climbs while staying round; "
     "the other stretches until its perigee reaches the atmosphere.")),
    (steering, "steering",
     "What the steering laws command",
     ("Throttle and thrust direction over the transfer, sampled from the laws "
     "themselves, plus one revolution seen from the spacecraft.")),
    (walker_shell, "walker_shell",
     "What 162 degrees of slot error looks like",
     ("The GPS Walker 24/6/1 shell in three dimensions, with one satellite at the "
     "along-track position it actually reached.")),
]

INDEX = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deployment figures</title>
<style>
body{{font-family:"IBM Plex Sans",system-ui,sans-serif;background:#f7f8fa;color:#15202b;
margin:0;line-height:1.6}}
main{{max-width:52rem;margin:0 auto;padding:3rem 1.25rem 4rem}}
h1{{font-size:2rem;font-weight:600;letter-spacing:-.02em;margin:0 0 .4rem}}
p.lede{{color:#5c6b7a;margin:0 0 2.5rem;max-width:60ch}}
a.card{{display:block;text-decoration:none;color:inherit;background:#fff;
border:1px solid #d8dee6;border-radius:6px;padding:1.1rem 1.25rem;margin-bottom:1rem}}
a.card:hover{{border-color:#1f4e79}}
a.card h2{{font-size:1.1rem;margin:0 0 .3rem;font-weight:600;color:#1f4e79}}
a.card p{{margin:0;color:#5c6b7a;font-size:.93rem}}
footer{{color:#5c6b7a;font-size:.88rem;border-top:1px solid #d8dee6;padding-top:1.5rem;
margin-top:2rem}}
</style>
<main>
<h1>Deployment figures</h1>
<p class="lede">Interactive companions to the constellation deployment study. Every figure is
generated from the repository's own functions, so none of them can drift from the results.</p>
{cards}
<footer>Rebuild with <code>PYTHONPATH=. python3 visualization-pages/build.py</code>.
Requires <code>plotly</code>, which the core package does not.</footer>
</main>
"""


def main():
    print(f"building {len(PAGES)} pages into {HERE.name}/")
    cards = []
    for module, name, title, blurb in PAGES:
        module.build()
        cards.append(f'<a class="card" href="{name}.html"><h2>{title}</h2>'
                     f"<p>{blurb}</p></a>")
    index = HERE / "index.html"
    index.write_text(INDEX.format(cards="\n".join(cards)))
    print(f"  wrote {index.name:24} {len(index.read_text()) / 1024:6.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

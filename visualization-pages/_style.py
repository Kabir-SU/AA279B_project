"""Shared look for the interactive pages, matching the write-up's figures."""

IMPULSIVE = "#1f4e79"
ELECTRIC = "#b06a12"
FAIL = "#9b2226"
MUTED = "#5c6b7a"
RULE = "#d8dee6"

FONT = "IBM Plex Sans, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, monospace"


def layout(title, x_title, y_title, **kw):
    """Base layout. Light template only: these are read next to the write-up.

    `xaxis`/`yaxis` keywords are merged into the defaults rather than
    replacing them, so a caller can set `type="log"` without restating the
    title and gridcolor.
    """
    base = {
        "template": "plotly_white",
        # yref="container" with automargin makes plotly reserve room for the
        # title instead of letting a long one ride down into the legend.
        "title": {"text": title, "font": {"family": FONT, "size": 18}, "x": 0.01,
                   "xanchor": "left", "y": 0.97, "yanchor": "top",
                   "yref": "container", "automargin": True},
        "font": {"family": FONT, "size": 13, "color": "#15202b"},
        "xaxis": {"title": x_title, "gridcolor": RULE, "zeroline": False},
        "yaxis": {"title": y_title, "gridcolor": RULE, "zeroline": False},
        "margin": {"l": 70, "r": 180, "t": 110, "b": 70},
        "legend": {"x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top",
                    "bgcolor": "rgba(255,255,255,0.85)", "borderwidth": 0},
        "hovermode": "x unified",
        "plot_bgcolor": "white",
        "paper_bgcolor": "white",
    }
    for axis in ("xaxis", "yaxis"):
        if axis in kw:                       # merge, do not replace
            base[axis] = {**base[axis], **kw.pop(axis)}
    base.update(kw)
    return base


def write(fig, name, note=""):
    """Write a standalone page next to this module."""
    from pathlib import Path

    out = Path(__file__).parent / f"{name}.html"
    html = fig.to_html(include_plotlyjs="cdn", full_html=True,
                       config={"displaylogo": False})
    if note:
        html = html.replace(
            "</body>",
            f'<p style="font-family:{FONT};color:{MUTED};max-width:60rem;'
            f'margin:0 auto 3rem;padding:0 1rem;font-size:.92rem">{note}</p></body>',
        )
    out.write_text(html)
    print(f"  wrote {out.name:24} {len(html) / 1024:6.0f} KB")
    return out


def write_multi(figs, name, intro="", note=""):
    """Write several figures onto one page.

    Only the first carries plotly.js; the rest are bare divs, which is what
    `include_plotlyjs=False` with `full_html=False` produces.
    """
    from pathlib import Path

    out = Path(__file__).parent / f"{name}.html"
    head = figs[0].to_html(include_plotlyjs="cdn", full_html=True,
                           config={"displaylogo": False})
    rest = "".join(
        f.to_html(include_plotlyjs=False, full_html=False,
                  config={"displaylogo": False})
        for f in figs[1:]
    )
    wrap = (f'<div style="font-family:{FONT};color:{MUTED};max-width:60rem;'
            f'margin:1.5rem auto;padding:0 1rem;font-size:.95rem">{{}}</div>')
    html = head.replace("</body>", rest + "</body>")
    if intro:
        html = html.replace("<body>", "<body>" + wrap.format(intro), 1)
    if note:
        html = html.replace("</body>", wrap.format(note) + "</body>")
    out.write_text(html)
    print(f"  wrote {out.name:24} {len(html) / 1024:6.0f} KB")
    return out


# ---------------------------------------------------------------------------
# Explainer pages
# ---------------------------------------------------------------------------
#
# `write` and `write_multi` put every figure on the page and the words
# underneath, which suits a page whose figure is self-explanatory. The
# steering pages are the other shape: a law has to be explained before its
# figure means anything, so prose and figures interleave.

ACCENT = IMPULSIVE
SECOND = ELECTRIC

PAGE_CSS = f"""
*{{box-sizing:border-box}}
body{{font-family:{FONT};background:#f7f8fa;color:#15202b;margin:0;line-height:1.65}}
main{{max-width:64rem;margin:0 auto;padding:2.5rem 1.25rem 4rem}}
h1{{font-size:1.9rem;font-weight:600;letter-spacing:-.02em;margin:0 0 .5rem}}
p.lede{{color:{MUTED};margin:0 0 .5rem;max-width:64ch;font-size:1.02rem}}
nav.crumb{{font-size:.88rem;color:{MUTED};margin:0 0 1.5rem}}
nav.crumb a{{color:{ACCENT};text-decoration:none}}
nav.crumb a:hover{{text-decoration:underline}}
section{{margin:2.2rem 0 0}}
section>*{{max-width:62ch}}
section>.plot{{max-width:none}}
h2{{font-size:1.22rem;font-weight:600;margin:0 0 .6rem;color:#15202b;
letter-spacing:-.01em}}
h3{{font-size:1.02rem;font-weight:600;margin:1.4rem 0 .4rem}}
p{{margin:0 0 .85rem}}
ul{{margin:0 0 .9rem;padding-left:1.15rem}}
li{{margin:.25rem 0}}
code{{font-family:{MONO};font-size:.88em;background:#eef1f5;padding:.1em .35em;
border-radius:3px}}
.plot{{background:#fff;border:1px solid {RULE};border-radius:6px;margin:1.1rem 0 .3rem;
padding:.25rem}}
.cap{{font-size:.88rem;color:{MUTED};margin:.1rem 0 0;max-width:72ch}}
.key{{background:#fff;border:1px solid {RULE};border-left:3px solid {ACCENT};
border-radius:4px;padding:.8rem 1rem;margin:1.1rem 0;font-size:.95rem}}
.key strong{{color:{ACCENT}}}
.warn{{border-left-color:{FAIL}}}
.warn strong{{color:{FAIL}}}
table{{border-collapse:collapse;font-size:.9rem;margin:1rem 0;width:100%;
max-width:none;background:#fff}}
th,td{{border:1px solid {RULE};padding:.4rem .6rem;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#eef1f5;font-weight:600}}
td.num{{font-family:{MONO};font-size:.86rem}}
footer{{color:{MUTED};font-size:.88rem;border-top:1px solid {RULE};padding-top:1.3rem;
margin-top:3rem;max-width:none}}
"""

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>{css}</style></head>
<body><main>
<nav class="crumb"><a href="index.html">Deployment figures</a> &rsaquo;
<a href="steering_overview.html">Steering</a>{crumb}</nav>
<h1>{heading}</h1>
<p class="lede">{lede}</p>
{body}
<footer>{footer}</footer>
</main></body></html>
"""

FOOTER = ('Every figure is generated from the repository\'s own functions. '
          'Rebuild with <code>PYTHONPATH=. python3 '
          'visualization-pages/build.py</code>.')


def figure(fig, caption=""):
    """A figure block for `write_page`: a plot card plus an optional caption."""
    return ("fig", fig, caption)


def write_page(name, title, heading, lede, blocks, crumb=True, footer=FOOTER):
    """Write an explainer page: prose and figures interleaved.

    blocks : a list of HTML strings and `figure(...)` tuples, rendered in
        order. Strings are wrapped in a <section>, so each one is a prose
        column at reading width while the figures stay full width.
    """
    from pathlib import Path

    parts = []
    first = True
    for block in blocks:
        if isinstance(block, tuple) and block[0] == "fig":
            _, fig, caption = block
            div = fig.to_html(include_plotlyjs="cdn" if first else False,
                              full_html=False, config={"displaylogo": False})
            first = False
            cap = f'<p class="cap">{caption}</p>' if caption else ""
            parts.append(f'<section><div class="plot">{div}</div>{cap}</section>')
        else:
            parts.append(f"<section>{block}</section>")

    out = Path(__file__).parent / f"{name}.html"
    html = _PAGE.format(
        title=title, css=PAGE_CSS, heading=heading, lede=lede,
        crumb=f" &rsaquo; {heading}" if crumb else "",
        body="\n".join(parts), footer=footer,
    )
    out.write_text(html)
    print(f"  wrote {out.name:24} {len(html) / 1024:6.0f} KB")
    return out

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
    base = dict(
        template="plotly_white",
        # yref="container" with automargin makes plotly reserve room for the
        # title instead of letting a long one ride down into the legend.
        title=dict(text=title, font=dict(family=FONT, size=18), x=0.01,
                   xanchor="left", y=0.97, yanchor="top",
                   yref="container", automargin=True),
        font=dict(family=FONT, size=13, color="#15202b"),
        xaxis=dict(title=x_title, gridcolor=RULE, zeroline=False),
        yaxis=dict(title=y_title, gridcolor=RULE, zeroline=False),
        margin=dict(l=70, r=180, t=110, b=70),
        legend=dict(x=1.02, xanchor="left", y=1, yanchor="top",
                    bgcolor="rgba(255,255,255,0.85)", borderwidth=0),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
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

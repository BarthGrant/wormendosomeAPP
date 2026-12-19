"""One-page HTML report of a run: settings, warnings, a summary per condition and every
image's QC picture with its key numbers and flags (wormendosomeAPP).  It links to the QC PNGs in
images/, so keep it in the results folder."""

from __future__ import annotations

import datetime as _dt
import html
import os

import numpy as np

from . import __version__, APP_NAME

CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1d1d1f;
     background:#fafafa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;
   padding-bottom:4px}
.meta{color:#555}.flag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;
      margin:2px 4px 2px 0;background:#eee}.warn{background:#fde8c8;color:#7a4300}
.bad{background:#f9d6d5;color:#8a1c17}.ok{background:#dcefe2;color:#1c5a33}
table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ddd;padding:4px 9px;
      text-align:right}th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}
.card img{width:100%;border-radius:4px}.card h3{font-size:14px;margin:0 0 6px}
.kv{font-size:12.5px;color:#333}.kv span{display:inline-block;margin-right:12px}
details{margin:6px 0}code{font-size:12px}
"""

KEY = [("signal_mean_in", "signal mean in outline", "{:.3g}"),
       ("n_puncta", "puncta", "{:d}"),
       ("puncta_per_100um2", "puncta / 100 µm²", "{:.3g}"),
       ("punctate_fraction_of_signal", "punctate fraction", "{:.2f}"),
       ("puncta_area_um2_median", "punctum area µm²", "{:.3f}"),
       ("roi_area_um2", "outline µm²", "{:,.0f}")]


def _fmt(v, f):
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "–"
        return f.format(int(v) if f.endswith("d}") else v)
    except Exception:
        return html.escape(str(v))


def _flags(r) -> list:
    out = []
    if r.get("raw_saturated_px", 0) and r.get("raw_saturated_px", 0) > 0:
        out.append((f"{r['raw_saturated_px']} saturated px", "bad"))
    d = str(r.get("deconvolution", ""))
    if d.startswith("blind"):
        out.append((f"blind PSF (SA {r.get('psf_sa_waves', float('nan')):+.2f} waves)", "warn"))
    elif d == "none":
        out.append(("not deconvolved", "warn"))
    elif d == "theoretical":
        out.append(("theoretical PSF", ""))
    g = r.get("granule_area_fraction")
    if isinstance(g, float) and np.isfinite(g):
        out.append((f"granules excluded: {g * 100:.0f}% of outline", ""))
    if r.get("threshold_mode") not in (None, "auto"):
        out.append((f"set {r.get('threshold_mode')}", ""))
    if r.get("puncta_method") == "classifier":
        out.append((f"classifier (cutoff {r.get('classifier_cutoff', 0):.2f})", ""))
    return out


def write_report(outdir: str, rows: list, qc_paths: list, psf_desc: str, params, skipped: list,
                 warnings: list) -> str:
    """Write ``report.html`` in ``outdir`` and return its path."""
    e = html.escape
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{APP_NAME} report"
             f"</title><style>{CSS}</style></head><body>",
             f"<h1>{APP_NAME} report</h1><div class='meta'>version {__version__} · "
             f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · {e(outdir)}</div>"]

    # settings
    parts.append("<h2>Settings</h2><table>")
    for k, v in [("deconvolution", psf_desc),
                 ("iterations / noise", f"{params.decon_iterations} / {params.noise}"
                  if params.deconvolve else "-"),
                 ("computed on", next((r.get("decon_device") for r in rows if r.get("decon_device")), "")
                  if params.deconvolve else "-"),
                 ("optics", f"NA {params.na}, n {params.n_immersion}, emission {params.em_nm:g} nm, "
                            f"{params.modality.replace('_', ' ')}"
                            + (f", {params.pinhole_um:g} µm pinholes, pinhole leak {params.crosstalk:g}"
                               if params.modality == "spinning_disk" else "")),
                 ("z-stacks", {"max": "maximum projection", "sum": "sum projection",
                               "each": "each slice"}.get(params.z_projection, params.z_projection)),
                 ("gut granules", f"excluded using '{params.dapi_channel}' channel"
                  if params.dapi_channel else "no DAPI channel"),
                 ("puncta threshold", f"median + {params.puncta_k_sigma} × robust SD (unless set by hand)"),
                 ("background subtraction", f"{params.background_radius_um:g} µm"
                  if params.background_radius_um else "off")]:
        parts.append(f"<tr><td>{e(k)}</td><td style='text-align:left'>{e(str(v))}</td></tr>")
    parts.append("</table><p class='meta'>Every setting is in run_settings.txt.</p>")

    # summary per condition
    conds = []
    for r in rows:
        c = r.get("condition") or "(ungrouped)"
        if c not in conds:
            conds.append(c)
    parts.append("<h2>Summary</h2><table><tr><th>condition</th><th>n</th>"
                 + "".join(f"<th>{e(lab)}<br><span class='meta'>median</span></th>"
                           for _, lab, _ in KEY) + "</tr>")
    for c in conds:
        rs = [r for r in rows if (r.get("condition") or "(ungrouped)") == c]
        cells = []
        for key, _, f in KEY:
            v = [float(r[key]) for r in rs if key in r and np.isfinite(float(r[key]))]
            cells.append(_fmt(float(np.median(v)) if v else float("nan"),
                              f.replace(":d}", ":.1f}")))
        parts.append(f"<tr><td>{e(c)}</td><td>{len(rs)}</td>"
                     + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    parts.append("</table><p class='meta'>Statistics: open the results in the Stats "
                 "window.</p>")

    # warnings and skipped
    if skipped:
        parts.append(f"<h2>Skipped ({len(skipped)})</h2><ul>")
        for f, why in skipped:
            parts.append(f"<li><b>{e(os.path.basename(str(f)))}</b>: {e(str(why))}</li>")
        parts.append("</ul>")
    if warnings:
        uniq = []
        for w in warnings:
            if w not in uniq:
                uniq.append(w)
        parts.append(f"<details><summary><b>Warnings ({len(uniq)})</b></summary><ul>"
                     + "".join(f"<li>{e(w)}</li>" for w in uniq[:400]) + "</ul></details>")

    # images
    parts.append(f"<h2>Images ({len(rows)})</h2><div class='grid'>")
    for r, qc in zip(rows, qc_paths):
        fl = "".join(f"<span class='flag {cls}'>{e(t)}</span>" for t, cls in _flags(r)) or \
            "<span class='flag ok'>no flags</span>"
        kv = "".join(f"<span>{e(lab)}: <b>{_fmt(r.get(key, float('nan')), f)}</b></span>"
                     for key, lab, f in KEY)
        img = (f"<a href='{e(os.path.relpath(qc, outdir))}'><img loading='lazy' "
               f"src='{e(os.path.relpath(qc, outdir))}'></a>" if qc and os.path.exists(qc)
               else "<p class='meta'>(no QC picture: switch on QC images to include one)</p>")
        parts.append(f"<div class='card'><h3>{e(str(r.get('file')))} "
                     f"<span class='meta'>{e(str(r.get('condition') or ''))}</span></h3>"
                     f"{img}<div>{fl}</div><div class='kv'>{kv}</div></div>")
    parts.append("</div></body></html>")
    p = os.path.join(outdir, "report.html")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return p

"""wormendosomeAPP - endosome and puncta quantification in C. elegans tissues from
spinning-disk z-stacks (MetaMorph), with 3D deconvolution and hand-drawn outlines.

    python app.py                 the window
    python app.py --cli ...       command line (outlines re-used from an earlier run)
    python app.py --make-psf ...  make a session PSF from a stack or from beads
    python app.py --selftest      check the installation
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback

if getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from wormendosome import __version__, APP_NAME
from wormendosome.pipeline import Params

TITLE = f"{APP_NAME} {__version__}"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".wormendosome_settings.json")


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_settings(d: dict):
    try:
        with open(SETTINGS_FILE, "w") as fh:
            json.dump(d, fh, indent=2)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# self-test

def run_selftest() -> int:
    import importlib
    import tempfile
    failures = []
    log_path = os.environ.get("WORMENDOSOME_LOG")
    if log_path:            # a windowed build has no console: copy the report to a file
        class _Tee:
            def __init__(self, path, other):
                self.f, self.o = open(path, "w", encoding="utf-8"), other
            def write(self, t):
                self.f.write(t); self.f.flush()
                if self.o:
                    self.o.write(t)
            def flush(self):
                self.f.flush()
        sys.stdout = _Tee(log_path, sys.stdout)
        sys.stderr = sys.stdout
    print(f"{TITLE} - self-test")
    mods = ["numpy", "scipy", "scipy.fft", "scipy.ndimage", "scipy.optimize", "scipy.stats",
            "skimage", "skimage.filters", "skimage.morphology", "skimage.segmentation",
            "skimage.measure", "skimage.feature", "tifffile", "matplotlib",
            "wormendosome.core", "wormendosome.shape", "wormendosome.metamorph",
            "wormendosome.deconv", "wormendosome.pipeline", "wormendosome.batch",
            "wormendosome.review", "wormendosome.classifier", "wormendosome.report",
            "wormendosome.presets", "gfpstats", "gfpstats.data", "gfpstats.stats",
            "gfpstats.plot", "gfpstats.statsapp", "sklearn", "sklearn.ensemble", "joblib",
            "wormendosome.accel"]
    ok = 0
    for m in mods:
        try:
            importlib.import_module(m)
            ok += 1
        except Exception as exc:
            failures.append(f"import {m}: {exc}")
    print(f"  modules               {ok}/{len(mods)} imported")
    try:
        import tkinter  # noqa: F401
        print("  tkinter               available")
    except Exception as exc:
        print(f"  tkinter               NOT available ({exc}); the window will not open")
    if failures:
        for f in failures:
            print("FAIL", f)
        return 1
    from wormendosome import deconv as D
    from wormendosome.metamorph import find_units
    from wormendosome.pipeline import PSFProvider, prepare_unit, finish_image
    rng = np.random.default_rng(3)
    try:
        opt = D.Optics(pixel_um=0.11, z_step_um=0.25)
        shape = D._psf_shape(opt, nz_max=31)
        p_nom = D.theoretical_psf(opt, shape)
        f = D.psf_fwhm(p_nom, 0.11, 0.25)
        print(f"  theoretical PSF       FWHM {f['lateral_um'] * 1000:.0f} nm lateral, "
              f"{f['axial_um'] * 1000:.0f} nm axial (spinning disk, NA 1.4, 520 nm)")
        if not (150 < f["lateral_um"] * 1000 < 260 and 300 < f["axial_um"] * 1000 < 800):
            failures.append(f"theoretical PSF width implausible: {f}")
        # synthetic puncta, aberrated PSF; blind estimate and flux-conserving RL
        p_true = D.theoretical_psf(opt, shape, sa_waves=0.35)
        obj = np.zeros((33, 150, 150), np.float32)
        zz, yy, xx = np.indices(obj.shape)
        for _ in range(70):
            cz, cy, cx = rng.uniform(12, 21), rng.uniform(12, 138), rng.uniform(12, 138)
            r = rng.uniform(0.12, 0.3)
            obj += ((((zz - cz) * 0.25) ** 2 + ((yy - cy) * 0.11) ** 2 + ((xx - cx) * 0.11) ** 2)
                    <= r * r) * rng.uniform(300, 700)
        big = np.pad(obj, [(n // 2, n // 2) for n in p_true.shape])
        C = D._Conv(big.shape, p_true)
        hz, hy, hx = (n // 2 for n in p_true.shape)
        img = (rng.poisson(np.maximum(C.conv(big)[hz:hz + 33, hy:hy + 150, hx:hx + 150], 0))
               + 100).astype(np.float32)
        est = D.estimate_psf_from_stack(img, opt)
        print(f"  blind PSF estimate    spherical aberration {est['sa_waves']:+.2f} waves "
              f"(true +0.35) from {est['n_puncta']} puncta")
        if abs(est["sa_waves"] - 0.35) > 0.15:
            failures.append(f"blind PSF estimate off: {est['sa_waves']:+.2f} (true +0.35)")
        pz_, py_, px_ = (n // 2 for n in p_true.shape)          # light may leave the stack
        dec = D.richardson_lucy(img, est["psf"], 40, noise="medium")
        inner = (slice(6, -6), slice(15, -15), slice(15, -15))
        ratio = float(dec[inner].sum() / obj[inner].sum())
        cc = lambda a: float(np.corrcoef(a.ravel(), obj.ravel())[0, 1])
        print(f"  deconvolution         r with truth {cc(img - 100):.2f} raw -> {cc(dec):.2f}; "
              f"signal kept {ratio:.2f}")
        if not (cc(dec) > cc(img - 100) + 0.05 and 0.85 < ratio < 1.15):
            failures.append("deconvolution did not improve the image or did not keep the signal")
        # where deconvolution runs, and whether a GPU gives the CPU's answer
        from wormendosome import accel
        import time as _time
        if sys.platform != "darwin":
            rep = accel.cuda_library_report()
            print(f"  CUDA libraries        {rep}")
            if os.environ.get("WORMENDOSOME_REQUIRE_CUDA") and ("NOT" in rep or "not available" in rep):
                failures.append("the bundled CUDA libraries could not be loaded")
        B = accel.select("auto")
        test = img[:, :128, :128]
        t0 = _time.perf_counter()
        ref = D.richardson_lucy(test, est["psf"], 20, noise="high", backend=accel.cpu())
        t_cpu = _time.perf_counter() - t0
        if B.is_gpu:
            D.richardson_lucy(test, est["psf"], 2, noise="high", backend=B)    # warm-up
            t0 = _time.perf_counter()
            got = D.richardson_lucy(test, est["psf"], 20, noise="high", backend=B)
            t_gpu = _time.perf_counter() - t0
            err = float(np.abs(got - ref).max() / max(float(ref.max()), 1e-9))
            print(f"  GPU                   {B.description}: {t_gpu:.2f} s vs CPU {t_cpu:.2f} s "
                  f"on a test stack; differs from CPU by {err:.1e} of the maximum")
            if err > 0.02:
                failures.append(f"GPU deconvolution differs from the CPU result ({err:.1e})")
        else:
            why = "; ".join(accel.notes()) or "none found"
            print(f"  GPU                   not used ({why}); {accel.cpu().description}, "
                  f"test stack {t_cpu:.2f} s")
        # MetaMorph files, DAPI pairing, outline, granules, measurement
        td = tempfile.mkdtemp()
        import tifffile

        def desc(z):
            return ('<MetaData><PlaneInfo><prop id="spatial-calibration-x" type="float" '
                    'value="0.11"/><prop id="spatial-calibration-units" type="string" '
                    f'value="um"/><prop id="z-position" type="float" value="{z}"/>'
                    '</PlaneInfo></MetaData>')
        gfp = img.astype(np.uint16)
        dapi = np.full_like(gfp, 100)
        dapi[14:19, 60:75, 60:75] = 900                         # one 'granule'
        for name, arr in (("W1_w1GFP.tif", gfp), ("W1_w2DAPI.tif", dapi)):
            with tifffile.TiffWriter(os.path.join(td, name)) as tw:
                for i, pl in enumerate(arr):
                    tw.write(pl, description=desc(i * 0.25), metadata=None)
        units = find_units([os.path.join(td, n) for n in os.listdir(td)])
        u = units[0]
        # an .nd whose wave names MetaMorph wrote differently in the file names
        # (L_Confoc_GFP in the .nd, _w1L-Confoc-GFP in the file name)
        nd_dir = os.path.join(td, "nd")
        os.makedirs(nd_dir)
        with open(os.path.join(nd_dir, "Exp_1.nd"), "w") as fh:
            fh.write('"NDInfoFile", Version 2.0\n"DoTimelapse", FALSE\n"DoStage", FALSE\n'
                     '"DoWave", TRUE\n"NWavelengths", 1\n"WaveName1", "L_Confoc_GFP"\n'
                     '"WaveDoZ1", TRUE\n"DoZSeries", TRUE\n"NZSteps", 3\n"ZStepSize", 0\n'
                     '"WaveInFileName", TRUE\n"EndFile"\n')
        with tifffile.TiffWriter(os.path.join(nd_dir, "Exp_1_w1L-Confoc-GFP.TIF")) as tw:
            for i in range(3):
                tw.write(gfp[i], description=desc(i * 0.3), metadata=None)
        nd_units = find_units([os.path.join(nd_dir, "Exp_1.nd")])
        if not (nd_units and abs((nd_units[0].channels["L_Confoc_GFP"].z_step_um or 0) - 0.3) < 1e-6):
            failures.append(".nd with hyphenated file names not read")
        print(f"  MetaMorph reading     {u.label}: channels {', '.join(u.channels)}, "
              f"{u.channels['GFP'].pixel_size_um} µm px, {u.channels['GFP'].z_step_um:.2f} µm z")
        p = Params(signal_channel="GFP", dapi_channel="DAPI", psf_mode="theoretical",
                   decon_iterations=10, shape_factors=False)
        prep = prepare_unit(u, p, PSFProvider(p))[0]
        outline = np.zeros(prep["gfp"].shape, bool)
        outline[10:140, 10:140] = True
        res = finish_image(prep, p, roi_mask=outline)
        r = res["row"]
        print(f"  measurement           {r['n_puncta']} puncta in the outline; granules "
              f"excluded {r['granule_area_fraction'] * 100:.1f}% of it")
        if not (r["n_puncta"] > 10 and 0 < r["granule_area_fraction"] < 0.05):
            failures.append(f"measurement implausible: {r['n_puncta']} puncta, granules "
                            f"{r['granule_area_fraction']}")
        from wormendosome.report import write_report
        from wormendosome.presets import save_preset, load_preset
        rp = write_report(td, [r], [""], "theoretical", p, [], [])
        save_preset(os.path.join(td, "s.json"), Params(puncta_k_sigma=3.3))
        if load_preset(os.path.join(td, "s.json"))[0]["puncta_k_sigma"] != 3.3:
            failures.append("settings file did not round-trip")
        print(f"  report & settings     written ({os.path.getsize(rp)} byte report)")
        rec = D.PSFRecord(psf=est["psf"], optics=opt, source="self-test")
        D.save_psf(rec, os.path.join(td, "psf.tif"))
        if not np.allclose(D.load_psf(os.path.join(td, "psf.tif")).psf, est["psf"] / est["psf"].sum()):
            failures.append("PSF file did not round-trip")
    except Exception as exc:
        failures.append(f"{exc}\n{traceback.format_exc()}")
    if failures:
        for f in failures:
            print("FAIL", f)
        return 1
    print("\nself-test passed")
    return 0


# --------------------------------------------------------------------------- #
# making a session PSF

def make_session_psf(path: str, params: Params, kind: str = "blind", channel: str = "",
                     bead_nm: float = 100.0, on_progress=None) -> dict:
    """Estimate a PSF from one stack: 'blind' (its own puncta) or 'beads'.
    Returns {'record': PSFRecord, 'summary': str}."""
    from wormendosome import deconv as D
    from wormendosome.metamorph import find_units, pick_channel
    units = find_units([path])
    if not units:
        raise ValueError(f"{os.path.basename(path)} is not a MetaMorph stack")
    u = units[0]
    names = u.channel_names()
    ch = pick_channel(names, channel) if channel else names[0]
    if ch is None:
        raise ValueError(f"no channel named like '{channel}' ({', '.join(names)})")
    st = u.channels[ch]
    px = st.pixel_size_um or params.pixel_size_um
    dz = st.z_step_um or params.z_step_um
    if not px or not dz:
        raise ValueError("the stack does not record its pixel size and z step; enter them "
                         "under Calibration")
    data = st.load().astype(np.float32)
    opt = params.optics(px, dz)
    if kind == "beads":
        r = D.psf_from_beads(data, opt, bead_diameter_nm=bead_nm)
        psf, notes = r["psf"], r["notes"]
        src = f"beads: {u.label} ({r['n_beads']} beads, {bead_nm:g} nm)"
    else:
        r = D.estimate_psf_from_stack(data, opt)
        psf, notes = r["psf"], r["notes"]
        src = (f"blind estimate from {u.label} ({r['n_puncta']} puncta; spherical "
               f"aberration {r['sa_waves']:+.2f} waves; misfit {r['misfit']:.2f})")
    rec = D.PSFRecord(psf=psf, optics=opt, source=src, notes=notes,
                      name=os.path.splitext(os.path.basename(path))[0] + "_PSF")
    return {"record": rec, "summary": rec.describe() + ("\n" + "\n".join(notes) if notes else "")}


# --------------------------------------------------------------------------- #
# command line

def main_cli(argv=None) -> int:
    import argparse
    from wormendosome.batch import run_batch, read_thresholds, group_by_folder, group_by_prefix
    from wormendosome.metamorph import collect_inputs, find_units
    ap = argparse.ArgumentParser(prog="wormendosomeAPP", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--make-psf", choices=["blind", "beads"], default=None,
                    help="make a session PSF from --input (one stack) and save it to --output")
    ap.add_argument("--bead-nm", type=float, default=100.0)
    ap.add_argument("--input", nargs="+", default=[], help=".nd files, stacks or folders")
    ap.add_argument("--output", default=None)
    ap.add_argument("--outlines", default=None, metavar="THRESHOLDS_CSV",
                    help="re-use outlines (and thresholds) from an earlier run's thresholds.csv; "
                         "images without an outline there are skipped")
    ap.add_argument("--preset", default=None, help="settings saved from the window")
    ap.add_argument("--conditions", choices=["folder", "prefix", "none"], default="folder")
    for k, v in Params().to_dict().items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes", "on"),
                            default=None, metavar="yes/no")
        elif isinstance(v, (int, float, str)):
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return run_selftest()
    vals = {}
    if a.preset:
        from wormendosome.presets import load_preset
        vals.update(load_preset(a.preset)[0])
    for k in Params().to_dict():
        v = getattr(a, k, None)
        if v is not None:
            vals[k] = v
    params = Params(**vals)
    if a.make_psf:
        if len(a.input) != 1 or not a.output:
            print("--make-psf needs one --input stack and --output file.tif", file=sys.stderr)
            return 2
        from wormendosome import deconv as D
        r = make_session_psf(a.input[0], params, a.make_psf, params.signal_channel, a.bead_nm)
        D.save_psf(r["record"], a.output)
        print(r["summary"])
        print(f"saved {a.output}")
        return 0
    if not a.input or not a.output:
        print("--cli needs --input and --output", file=sys.stderr)
        return 2
    if not a.outlines:
        print("outlines are drawn by hand in the window; on the command line give "
              "--outlines with an earlier run's thresholds.csv", file=sys.stderr)
        return 2
    units = find_units(collect_inputs(a.input))
    srcs = [u.source for u in units]
    conds = (group_by_folder(srcs) if a.conditions == "folder" else
             group_by_prefix(srcs) if a.conditions == "prefix" else {})
    try:
        res = run_batch(a.input, params, a.output, conditions=conds,
                        thresholds=read_thresholds(a.outlines),
                        progress=lambda i, n, nm: print(f"[{i}/{n}] {nm}", flush=True),
                        on_warning=lambda m: print(f"  WARNING: {m}", flush=True))
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(f"\nanalysed {len(res['rows'])}, skipped {len(res['skipped'])}; wrote "
          f"{a.output}/per_animal.csv and report.html")
    return 0


# --------------------------------------------------------------------------- #
# the window

class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.tk, self.ttk = root, tk, ttk
        root.title(TITLE)
        self.settings = load_settings()
        self.files, self.units = [], []
        self.classifier, self.classifier_path = None, ""
        self.recorded_path = ""
        self._clf_session = {}
        self.last_out, self.last_report = "", ""
        d = Params().to_dict()
        d.update({k: v for k, v in self.settings.get("params", {}).items() if k in d})
        self.vars = {}
        pad = dict(padx=6, pady=3)
        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        # files
        r = 0
        ttk.Label(frm, text="Stacks", font=("", 11, "bold")).grid(row=r, column=0, sticky="nw", **pad)
        fl = ttk.Frame(frm)
        fl.grid(row=r, column=1, columnspan=2, sticky="nsew", **pad)
        fl.columnconfigure(0, weight=1)
        self.listbox = tk.Listbox(fl, height=7, selectmode="extended", width=100)
        self.listbox.grid(row=0, column=0, sticky="ew")
        bb = ttk.Frame(fl)
        bb.grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Button(bb, text="Add files...", command=self.add_files).pack(side="left")
        ttk.Button(bb, text="Add folder...", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(bb, text="Remove", command=self.remove_files).pack(side="left", padx=4)
        ttk.Button(bb, text="Clear", command=self.clear_files).pack(side="left")
        ttk.Label(bb, text="  conditions from").pack(side="left")
        self.cond_var = tk.StringVar(value=self.settings.get("conditions", "folder"))
        ttk.Combobox(bb, textvariable=self.cond_var, state="readonly", width=10,
                     values=["folder", "prefix", "none"]).pack(side="left", padx=4)

        # channels and calibration
        r += 1
        ch = ttk.Frame(frm)
        ch.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(ch, text="Channels", font=("", 11, "bold")).pack(side="left")
        ttk.Label(ch, text="  analyse").pack(side="left")
        self.sig_var = tk.StringVar(value=d["signal_channel"])
        self.sig_combo = ttk.Combobox(ch, textvariable=self.sig_var, width=12)
        self.sig_combo.pack(side="left", padx=4)
        ttk.Label(ch, text="  DAPI (gut granules, optional)").pack(side="left")
        self.dapi_var = tk.StringVar(value=d["dapi_channel"] or "(none)")
        self.dapi_combo = ttk.Combobox(ch, textvariable=self.dapi_var, width=12)
        self.dapi_combo.pack(side="left", padx=4)
        ttk.Label(ch, text="   if not in the file:  pixel µm").pack(side="left")
        self._entry(ch, "pixel_size_um", d, 6)
        ttk.Label(ch, text="z step µm").pack(side="left")
        self._entry(ch, "z_step_um", d, 6)

        # optics
        r += 1
        op = ttk.Frame(frm)
        op.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(op, text="Optics", font=("", 11, "bold")).pack(side="left")
        for k, lab, w in (("na", "  NA", 5), ("n_immersion", "immersion n", 6),
                          ("em_nm", "emission nm", 5), ("ex_nm", "excitation nm", 5),
                          ("pinhole_um", "pinhole µm", 5), ("magnification", "magnification", 5),
                          ("crosstalk", "pinhole leak", 4)):
            ttk.Label(op, text=lab).pack(side="left")
            self._entry(op, k, d, w)
        self.mod_var = tk.StringVar(value=d["modality"])
        ttk.Combobox(op, textvariable=self.mod_var, state="readonly", width=13,
                     values=["spinning_disk", "widefield"]).pack(side="left", padx=4)

        # deconvolution
        r += 1
        dc = ttk.Frame(frm)
        dc.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(dc, text="Deconvolution", font=("", 11, "bold")).pack(side="left")
        self.decon_var = tk.BooleanVar(value=d["deconvolve"])
        ttk.Checkbutton(dc, text="on", variable=self.decon_var).pack(side="left", padx=4)
        ttk.Label(dc, text=" PSF").pack(side="left")
        self.PSF_CHOICES = [("session", "session PSF (file)"),
                            ("theoretical", "theoretical (from optics)"),
                            ("blind", "blind, each stack")]
        self.psfmode_var = tk.StringVar()
        self.psf_combo = ttk.Combobox(dc, textvariable=self.psfmode_var, state="readonly",
                                      width=22, values=[l for _, l in self.PSF_CHOICES])
        self.psf_combo.pack(side="left", padx=4)
        keys = [k for k, _ in self.PSF_CHOICES]
        self.psf_combo.current(keys.index(d["psf_mode"]) if d["psf_mode"] in keys else 0)
        self.psf_file = d["psf_file"] if d["psf_file"] and os.path.exists(d["psf_file"]) else ""
        ttk.Button(dc, text="Choose PSF file...", command=self.choose_psf).pack(side="left", padx=2)
        ttk.Button(dc, text="Make session PSF...", command=self.make_psf).pack(side="left", padx=2)
        ttk.Label(dc, text="  iterations").pack(side="left")
        self._entry(dc, "decon_iterations", d, 4)
        ttk.Label(dc, text="noise").pack(side="left")
        self.noise_var = tk.StringVar(value=d["noise"])
        ttk.Combobox(dc, textvariable=self.noise_var, state="readonly", width=7,
                     values=["none", "low", "medium", "high"]).pack(side="left", padx=4)
        self.gpu_var = tk.BooleanVar(value=d.get("gpu", "auto") != "cpu")
        ttk.Checkbutton(dc, text="use GPU if available", variable=self.gpu_var).pack(side="left", padx=4)
        r += 1
        self.psf_lbl = ttk.Label(frm, text="", foreground="#555")
        self.psf_lbl.grid(row=r, column=1, columnspan=2, sticky="w", padx=6)
        self._update_psf_label()
        self.psf_combo.bind("<<ComboboxSelected>>", lambda e: self._update_psf_label())

        # analysis
        r += 1
        an = ttk.Frame(frm)
        an.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(an, text="Puncta", font=("", 11, "bold")).pack(side="left")
        ttk.Label(an, text="  z-stacks").pack(side="left")
        self.Z_CHOICES = [("max", "maximum projection"), ("sum", "sum projection"),
                          ("each", "each slice")]
        self.z_var = tk.StringVar()
        self.z_combo = ttk.Combobox(an, textvariable=self.z_var, state="readonly", width=18,
                                    values=[l for _, l in self.Z_CHOICES])
        self.z_combo.pack(side="left", padx=4)
        zk = [k for k, _ in self.Z_CHOICES]
        self.z_combo.current(zk.index(d["z_projection"]) if d["z_projection"] in zk else 0)
        for k, lab, w in (("puncta_k_sigma", "  threshold k·SD", 4),
                          ("puncta_min_area_um2", "min area µm²", 6),
                          ("background_radius_um", "background radius µm", 4)):
            ttk.Label(an, text=lab).pack(side="left")
            self._entry(an, k, d, w)
        self.shape_var = tk.BooleanVar(value=d["shape_factors"])
        ttk.Checkbutton(an, text="shape factors", variable=self.shape_var).pack(side="left", padx=6)

        r += 1
        ex = ttk.Frame(frm)
        ex.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Button(ex, text="Re-use outlines...", command=self.choose_recorded).pack(side="left")
        self.rec_lbl = ttk.Label(ex, text="outlines are drawn for each image", foreground="#555")
        self.rec_lbl.pack(side="left", padx=6)
        ttk.Button(ex, text="Load classifier...", command=self.load_classifier).pack(side="left", padx=(16, 2))
        self.clf_lbl = ttk.Label(ex, text="(or train one in the review window)", foreground="#555")
        self.clf_lbl.pack(side="left", padx=4)

        # output
        r += 1
        ttk.Label(frm, text="Results folder", font=("", 11, "bold")).grid(row=r, column=0, sticky="w", **pad)
        self.out_var = tk.StringVar(value=self.settings.get("outdir", ""))
        ttk.Entry(frm, textvariable=self.out_var).grid(row=r, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="Choose...", command=self.choose_out).grid(row=r, column=2, **pad)

        r += 1
        bar = ttk.Frame(frm)
        bar.grid(row=r, column=0, columnspan=3, sticky="ew", **pad)
        self.run_btn = ttk.Button(bar, text="Run analysis", command=self.run)
        self.run_btn.pack(side="left")
        ttk.Button(bar, text="Save settings...", command=self.save_preset).pack(side="left", padx=(10, 2))
        ttk.Button(bar, text="Load settings...", command=self.load_preset).pack(side="left", padx=2)
        self.report_btn = ttk.Button(bar, text="Open report", command=self.open_report, state="disabled")
        self.report_btn.pack(side="left", padx=(16, 2))
        ttk.Button(bar, text="Open in Stats", command=self.open_stats).pack(side="left", padx=2)
        self.prog = ttk.Progressbar(bar, mode="determinate", length=260)
        self.prog.pack(side="right")
        r += 1
        self.log = tk.Text(frm, height=12, width=110, wrap="word")
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew", **pad)
        frm.rowconfigure(r, weight=1)
        self.say(f"{TITLE}. Add MetaMorph stacks (.nd files, .stk or .tif stacks, or "
                 f"folders), check the channels and optics, choose a PSF, then Run. You "
                 f"draw the outline of the tissue on each image.")

    # ---------------- helpers ---------------- #
    def _entry(self, parent, key, d, width):
        v = self.tk.StringVar(value=str(d[key]))
        self.vars[key] = v
        self.ttk.Entry(parent, textvariable=v, width=width).pack(side="left", padx=(2, 8))

    def say(self, msg):
        def put():
            self.log.insert("end", msg + "\n")
            self.log.see("end")
        try:
            self.root.after(0, put)
        except Exception:
            print(msg)

    def _psf_key(self):
        return self.PSF_CHOICES[max(self.psf_combo.current(), 0)][0]

    def _z_key(self):
        return self.Z_CHOICES[max(self.z_combo.current(), 0)][0]

    def _update_psf_label(self):
        k = self._psf_key()
        if k == "session":
            if self.psf_file:
                try:
                    from wormendosome.deconv import load_psf
                    txt = load_psf(self.psf_file).describe()
                except Exception as exc:
                    txt = f"{os.path.basename(self.psf_file)}: cannot be read ({exc})"
            else:
                txt = ("no session PSF yet: 'Make session PSF...' from a representative stack "
                       "or from beads, or 'Choose PSF file...'")
        elif k == "theoretical":
            txt = "computed from the optics settings for each stack's pixel size and z step"
        else:
            txt = ("estimated from each stack's own puncta; quick, but each stack gets its own "
                   "PSF - for comparing conditions a session PSF is safer")
        self.psf_lbl.config(text=txt)

    def params(self) -> Params:
        d = Params().to_dict()
        for k, v in self.vars.items():
            t = type(d[k])
            try:
                d[k] = t(float(v.get())) if t is int else t(v.get())
            except ValueError:
                raise ValueError(f"'{v.get()}' is not a valid value for {k}")
        d.update(signal_channel=self.sig_var.get().strip(),
                 dapi_channel="" if self.dapi_var.get() in ("(none)", "") else self.dapi_var.get().strip(),
                 modality=self.mod_var.get(), deconvolve=self.decon_var.get(),
                 psf_mode=self._psf_key(), psf_file=self.psf_file, noise=self.noise_var.get(),
                 gpu="auto" if self.gpu_var.get() else "cpu",
                 z_projection=self._z_key(), shape_factors=self.shape_var.get(),
                 thresholds_file=self.recorded_path, classifier_file=self.classifier_path)
        return Params(**d)

    # ---------------- files ---------------- #
    def _refresh_units(self):
        from wormendosome.metamorph import collect_inputs, find_units
        try:
            self.units = find_units(collect_inputs(self.files)) if self.files else []
        except Exception as exc:
            self.units = []
            self.say(f"could not read the chosen files: {exc}")
        self.listbox.delete(0, "end")
        names = []
        for u in self.units:
            st = next(iter(u.channels.values()))
            cal = (f"{st.pixel_size_um:g} µm px" if st.pixel_size_um else "pixel size not in file")
            z = (f", {st.n_z} slices" + (f" at {st.z_step_um:.3g} µm" if st.z_step_um else ", z step not in file"))
            self.listbox.insert("end", f"{u.label}  —  {', '.join(u.channels)}  ({cal}{z})")
            for n in u.channels:
                if n not in names:
                    names.append(n)
        self.sig_combo.config(values=names)
        self.dapi_combo.config(values=["(none)"] + names)
        if names and not self.sig_var.get():
            non_dapi = [n for n in names if "dapi" not in n.lower() and "405" not in n]
            self.sig_var.set(non_dapi[0] if non_dapi else names[0])
        if names and self.dapi_var.get() in ("(none)", ""):
            dap = [n for n in names if "dapi" in n.lower()]
            if dap:
                self.dapi_var.set(dap[0])
        self.say(f"{len(self.units)} image(s) in {len(self.files)} chosen file(s)/folder(s)")

    def add_files(self):
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(title="MetaMorph stacks", parent=self.root,
                                         filetypes=[("MetaMorph", "*.nd *.stk *.STK *.tif *.TIF *.tiff"),
                                                    ("all files", "*")])
        if fs:
            self.files += [f for f in fs if f not in self.files]
            self._refresh_units()

    def add_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Folder of MetaMorph stacks", parent=self.root)
        if d and d not in self.files:
            self.files.append(d)
            self._refresh_units()

    def remove_files(self):
        sel = set(self.listbox.curselection())
        drop = {self.units[i].source for i in sel}
        drop_paths = {os.path.abspath(s.path) for i in sel for s in self.units[i].channels.values()}
        self.files = [f for f in self.files if f not in drop and os.path.abspath(f) not in drop_paths]
        self._refresh_units()

    def clear_files(self):
        self.files = []
        self._refresh_units()

    def choose_out(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Results folder", parent=self.root)
        if d:
            self.out_var.set(d)

    # ---------------- PSF ---------------- #
    def choose_psf(self):
        from tkinter import filedialog, messagebox
        p = filedialog.askopenfilename(title="Session PSF", parent=self.root,
                                       filetypes=[("PSF", "*.tif *.tiff")])
        if not p:
            return
        try:
            from wormendosome.deconv import load_psf
            load_psf(p)
        except Exception as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        self.psf_file = p
        self.psf_combo.current(0)
        self._update_psf_label()

    def make_psf(self):
        from tkinter import filedialog, messagebox, simpledialog
        kind = "beads" if messagebox.askyesno(
            "Make session PSF", "Make the PSF from a bead stack?\n\nYes: beads (sub-resolution "
            "beads, e.g. 100 nm, imaged like your samples).\nNo: from a representative "
            "stack of your samples, using its own small puncta (blind estimate).",
            parent=self.root) else "blind"
        src = filedialog.askopenfilename(title="Bead stack" if kind == "beads" else
                                         "Representative stack (many small, separate puncta)",
                                         parent=self.root,
                                         filetypes=[("MetaMorph", "*.nd *.stk *.STK *.tif *.TIF *.tiff")])
        if not src:
            return
        bead_nm = 100.0
        if kind == "beads":
            bead_nm = simpledialog.askfloat("Bead size", "Bead diameter (nm):", initialvalue=100,
                                            parent=self.root) or 100.0
        try:
            params = self.params()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        self.say(f"making a session PSF ({'beads' if kind == 'beads' else 'blind'}) from "
                 f"{os.path.basename(src)}...")

        def work():
            try:
                r = make_session_psf(src, params, kind, params.signal_channel if kind == "blind" else "",
                                     bead_nm)
            except Exception as exc:
                self.say(f"could not make the PSF: {exc}")
                self.root.after(0, lambda m=str(exc): messagebox.showerror(TITLE, m, parent=self.root))
                return
            self.root.after(0, lambda: self._save_psf(r))
        threading.Thread(target=work, daemon=True).start()

    def _save_psf(self, r):
        from tkinter import filedialog, messagebox
        from wormendosome.deconv import save_psf
        if not messagebox.askyesno("Session PSF", r["summary"] + "\n\nSave this PSF and use it "
                                   "for the run?", parent=self.root):
            return
        p = filedialog.asksaveasfilename(title="Save session PSF", parent=self.root,
                                         defaultextension=".tif",
                                         initialfile=r["record"].name + ".tif",
                                         filetypes=[("PSF", "*.tif")])
        if not p:
            return
        save_psf(r["record"], p)
        self.psf_file = p
        self.psf_combo.current(0)
        self._update_psf_label()
        self.say(f"session PSF saved: {p}\n  {r['summary']}")

    # ---------------- re-use ---------------- #
    def choose_recorded(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="thresholds.csv of an earlier run", parent=self.root,
                                       filetypes=[("thresholds.csv", "*.csv")])
        if p:
            self.recorded_path = p
            self.rec_lbl.config(text=f"outlines re-used from {p} (others are drawn)")

    def load_classifier(self):
        from tkinter import filedialog, messagebox
        p = filedialog.askopenfilename(title="Saved classifier", parent=self.root,
                                       filetypes=[("classifier", "*.joblib")])
        if not p:
            return
        try:
            from wormendosome.classifier import PunctaClassifier
            self.classifier = PunctaClassifier.load(p)
        except Exception as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        self.classifier_path = p
        self._clf_session["clf"] = self.classifier
        self.clf_lbl.config(text=os.path.basename(p))

    # ---------------- presets ---------------- #
    def save_preset(self):
        from tkinter import filedialog, messagebox
        from wormendosome.presets import save_preset
        try:
            params = self.params()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        p = filedialog.asksaveasfilename(title="Save settings", parent=self.root,
                                         defaultextension=".json",
                                         initialfile="wormendosome_settings.json")
        if p:
            save_preset(p, params)
            self.say(f"settings saved to {p}")

    def load_preset(self):
        from tkinter import filedialog, messagebox
        from wormendosome.presets import load_preset
        p = filedialog.askopenfilename(title="Load settings", parent=self.root,
                                       filetypes=[("settings", "*.json")])
        if not p:
            return
        try:
            d, _ = load_preset(p)
        except Exception as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        self._apply(d)
        self.say(f"settings loaded from {p}")

    def _apply(self, d):
        for k, v in self.vars.items():
            if k in d:
                v.set(str(d[k]))
        if "signal_channel" in d:
            self.sig_var.set(d["signal_channel"])
        if "dapi_channel" in d:
            self.dapi_var.set(d["dapi_channel"] or "(none)")
        if d.get("modality"):
            self.mod_var.set(d["modality"])
        if "deconvolve" in d:
            self.decon_var.set(bool(d["deconvolve"]))
        if d.get("psf_mode") in [k for k, _ in self.PSF_CHOICES]:
            self.psf_combo.current([k for k, _ in self.PSF_CHOICES].index(d["psf_mode"]))
        if d.get("psf_file") and os.path.exists(d["psf_file"]):
            self.psf_file = d["psf_file"]
        if d.get("noise"):
            self.noise_var.set(d["noise"])
        if d.get("gpu"):
            self.gpu_var.set(d["gpu"] != "cpu")
        if d.get("z_projection") in [k for k, _ in self.Z_CHOICES]:
            self.z_combo.current([k for k, _ in self.Z_CHOICES].index(d["z_projection"]))
        if "shape_factors" in d:
            self.shape_var.set(bool(d["shape_factors"]))
        self._update_psf_label()

    # ---------------- results ---------------- #
    def open_report(self):
        import webbrowser
        if self.last_report and os.path.exists(self.last_report):
            webbrowser.open("file://" + os.path.abspath(self.last_report))

    def open_stats(self):
        from tkinter import messagebox
        try:
            from gfpstats.statsapp import open_window
        except Exception as exc:
            messagebox.showerror(TITLE, f"Stats window unavailable: {exc}", parent=self.root)
            return
        folders = ([self.last_out] if self.last_out and
                   os.path.exists(os.path.join(self.last_out, "per_animal.csv")) else [])
        open_window(self.root, folders)

    # ---------------- running ---------------- #
    def _review_from_worker(self, prep, index, total):
        from wormendosome.review import ThresholdReview
        ev = threading.Event()
        box = {}

        def finished(dec):
            if dec.get("puncta_method"):
                self._review_method = dec["puncta_method"]
            box.update(dec)
            ev.set()

        def show():
            try:
                ThresholdReview(self.root, prep, self._run_params, index, total, done=finished,
                                start_mode="drawn", session=self._clf_session,
                                start_method=getattr(self, "_review_method", None)
                                or ("classifier" if self._clf_session.get("clf") else "threshold"))
            except Exception:
                self.say("ERROR opening the review window:\n" + traceback.format_exc())
                box.update(action="stop")
                ev.set()
        self.root.after(0, show)
        ev.wait()
        return box

    def _progress(self, i, n, name):
        def upd():
            self.prog.config(maximum=max(n, 1), value=i)
        self.root.after(0, upd)
        if name not in ("done", "stopped"):
            self.say(f"[{i + 1}/{n}] {name}: reading and deconvolving...")

    def run(self):
        from tkinter import messagebox
        from wormendosome.batch import run_batch, read_thresholds, group_by_folder, group_by_prefix, RunStopped
        if not self.units:
            messagebox.showerror(TITLE, "Add some MetaMorph stacks first.", parent=self.root)
            return
        outdir = self.out_var.get().strip()
        if not outdir:
            messagebox.showerror(TITLE, "Choose a results folder.", parent=self.root)
            return
        try:
            params = self.params()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        if params.deconvolve and params.psf_mode == "session" and not params.psf_file:
            messagebox.showerror(TITLE, "Make or choose a session PSF first, or choose the "
                                 "theoretical or blind PSF.", parent=self.root)
            return
        recorded = {}
        if self.recorded_path:
            try:
                recorded = read_thresholds(self.recorded_path)
            except Exception as exc:
                messagebox.showerror(TITLE, f"could not read {self.recorded_path}: {exc}", parent=self.root)
                return
        srcs = [u.source for u in self.units]
        mode = self.cond_var.get()
        conds = (group_by_folder(srcs) if mode == "folder" else
                 group_by_prefix(srcs) if mode == "prefix" else {})
        self._run_params = params
        self.settings.update(params=params.to_dict(), outdir=outdir, conditions=mode)
        save_settings(self.settings)
        self.run_btn.config(state="disabled")

        def work():
            try:
                res = run_batch(self.files, params, outdir, conditions=conds,
                                progress=self._progress,
                                on_warning=lambda m: self.say("WARNING: " + m),
                                review=self._review_from_worker, thresholds=recorded,
                                classifier=self.classifier)
                self.say(f"\nanalysed {len(res['rows'])}, skipped {len(res['skipped'])}; "
                         f"results in {outdir}")
                self.last_out, self.last_report = outdir, res.get("report", "")
                self.root.after(0, lambda: self.report_btn.state(
                    ["!disabled"] if self.last_report else ["disabled"]))
            except RunStopped:
                self.say("run stopped before any image was analysed; nothing written")
            except RuntimeError as exc:
                self.say(f"\nNOTHING ANALYSED: {exc}")
                self.root.after(0, lambda m=str(exc): messagebox.showerror(
                    TITLE, f"No image could be analysed.\n\n{m}", parent=self.root))
            except Exception:
                self.say("ERROR:\n" + traceback.format_exc())
            finally:
                self.root.after(0, lambda: self.run_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()


def main_gui() -> int:
    import tkinter as tk
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if any(f in sys.argv for f in ("--cli", "--selftest", "--make-psf")):
        rc = main_cli()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(rc or 0))
    sys.exit(main_gui())

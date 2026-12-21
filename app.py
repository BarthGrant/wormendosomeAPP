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

from wormendosome import __version__, APP_NAME
from wormendosome.params import Params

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
    import numpy as np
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
            "wormendosome.accel", "wormendosome.params", "wormendosome.figures",
            "wormendosome.checks", "wormendosome.autooutline", "wormendosome.methods",
            "wormendosome.update", "wormendosome.formats"]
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
    try:
        import tkinterdnd2  # noqa: F401
        print("  drag and drop         available")
    except Exception as exc:
        print(f"  drag and drop         not available ({exc}); use Add files / Add folder")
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
        from wormendosome.methods import methods_text
        mt = methods_text(p, [r], "theoretical")
        if "Richardson-Lucy" not in mt or "version" not in mt:
            failures.append("methods text incomplete")
        rp = write_report(td, [r], [""], "theoretical", p, [], [], methods=mt)
        # checks: a red channel with GFP optics is caught; quality flags are computed
        from wormendosome.checks import optics_mismatch
        if not optics_mismatch("L_Confoc_Red", 519) or optics_mismatch("L_Confoc_GFP", 519):
            failures.append("channel / optics check wrong")
        if "qc_flags" not in r:
            failures.append("quality flags missing from the results")
        # automatic outline of a bright blob with a thin process
        from wormendosome.autooutline import auto_outline
        yy, xx = np.mgrid[:200, :200]
        cell = 400.0 * np.exp(-(((yy - 100) / 14.0) ** 2 + ((xx - 90) / 22.0) ** 2))
        cell[98:101, 100:200] += 150.0                          # a neurite
        cell += np.random.default_rng(1).normal(100, 4, cell.shape)
        am, _seed = auto_outline(cell, 0.11)
        if not (am[100, 90] and not am[99, 190]):
            failures.append("automatic outline did not find the cell body")
        # a FIJI hyperstack (time, z, channel) is split into channels, first time point
        import tifffile
        hs = np.zeros((2, 4, 2, 24, 24), np.uint16)
        hs[:, :, 0] += 100
        hs[:, :, 1] += 200
        hs[1] += 5
        tifffile.imwrite(os.path.join(td, "hyper.tif"), hs, imagej=True, resolution=(10, 10),
                         metadata={"axes": "TZCYX", "spacing": 0.3, "unit": "um"})
        from wormendosome.metamorph import find_units as _fu
        hu = _fu([os.path.join(td, "hyper.tif")])
        if not (len(hu) == 1 and len(hu[0].channels) == 2
                and [int(c.load().max()) for c in hu[0].channels.values()] == [100, 200]
                and hu[0].channels["C1"].n_z == 4 and hu[0].channels["C1"].z_step_um == 0.3):
            failures.append("multi-channel TIFF not split into its channels")
        readers = []
        for mod, ext in (("nd2", ".nd2"), ("czifile", ".czi"), ("readlif", ".lif")):
            try:
                importlib.import_module(mod)
                readers.append(ext)
            except Exception:
                pass
        print("  file formats          MetaMorph .nd/.stk/.tif, multi-channel and OME TIFF"
              + (", " + " ".join(readers) if readers else ""))
        # the Qt windows build and draw (offscreen, so this works without a screen)
        try:
            qt_note = _qt_selftest(td, r)
            print(f"  Qt windows            {qt_note}")
        except ImportError as exc:
            print(f"  Qt windows            not available ({exc}); the Tk windows are used")
        except Exception as exc:
            failures.append(f"Qt windows: {exc}")
        from wormendosome.colours import PALETTE as _pa
        from gfpstats.plot import PALETTE as _pb
        if list(_pa) != list(_pb):
            failures.append("condition colours differ between the app and Stats")
        from wormendosome.update import newer_than
        if not (newer_than("1.2.2", "1.3.0") and not newer_than("1.3.0", "1.2.10")):
            failures.append("version comparison wrong")
        print(f"  checks & outline      channel/optics check, quality flags, automatic outline "
              f"({am.sum()} px), methods text ok")
        save_preset(os.path.join(td, "s.json"), Params(puncta_k_sigma=3.3))
        if load_preset(os.path.join(td, "s.json"))[0]["puncta_k_sigma"] != 3.3:
            failures.append("settings file did not round-trip")
        print(f"  report & settings     written ({os.path.getsize(rp)} byte report)")
        rec = D.PSFRecord(psf=est["psf"], optics=opt, source="self-test")
        D.save_psf(rec, os.path.join(td, "psf.tif"))
        if not np.allclose(D.load_psf(os.path.join(td, "psf.tif")).psf, est["psf"] / est["psf"].sum()):
            failures.append("PSF file did not round-trip")
        # figure panels from a saved deconvolved stack
        from wormendosome.pipeline import save_deconvolution
        from wormendosome.figures import make_panels
        fd = os.path.join(td, "figs")
        save_deconvolution(os.path.join(fd, "deconvolved"), "W1", "k", prep["gfp"][None].repeat(3, 0),
                           {"source": "self-test"}, p, 0.11, 0.25, "W1.tif")
        fr = make_panels(fd, "max", colour="green", scale_bar_um=5)
        if fr["n"] != 1 or not os.path.exists(os.path.join(fr["folder"], "contact_sheet.pdf")):
            failures.append("figure panels were not written")
        print(f"  figure panels         {fr['n']} panel + contact sheet")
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

def _qt_selftest(td: str, row: dict) -> str:
    """Build the main, review and Stats windows offscreen and draw them once."""
    import numpy as np
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import matplotlib
    matplotlib.use("QtAgg")
    app = QApplication.instance() or QApplication([])
    from wormendosome.qtui.main_window import MainWindow
    from wormendosome.qtui.review import ReviewDialog
    from gfpstats.qt_stats import StatsWindow
    import types
    ctx = _qt_context()
    ctx = types.SimpleNamespace(**{**vars(ctx), "load_settings": lambda: {},
                                   "save_settings": lambda d: None})
    w = MainWindow(ctx)
    w.resize(1100, 900)
    w.show()
    app.processEvents()
    img = w.grab()
    if img.width() < 100:
        raise RuntimeError("main window did not draw")
    yy, xx = np.mgrid[:96, :96]
    g = (100 + 400 * np.exp(-((yy - 48) ** 2 + (xx - 48) ** 2) / 300.0)).astype(np.float32)

    class _A:
        pixel_size_nm = 110.0
    prep = {"label": "test", "path": "test", "acq": _A(), "gfp": g, "gfp_seg": g,
            "roi_auto": np.ones(g.shape, bool), "puncta_threshold_auto": 200.0,
            "raw_proj": g, "signal_name": "GFP", "qc": [("weak signal", "warn")]}
    got = {}
    p = Params(auto_outline=True)
    d = ReviewDialog(w, prep, p, 0, 2, done=lambda dec: got.update(dec), session={})
    d.show()
    app.processEvents()
    d._accept()
    app.processEvents()
    if got.get("action") != "accept" or not got["mask"].any():
        raise RuntimeError("review window did not return an outline")
    sw = StatsWindow([os.path.join(td, "per_animal.csv")] if os.path.exists(
        os.path.join(td, "per_animal.csv")) else [])
    sw.show()
    app.processEvents()
    for x in (sw, w):
        x.close()
    return "main, review (automatic outline accepted) and Stats windows draw"


def make_session_psf(path: str, params: Params, kind: str = "blind", channel: str = "",
                     bead_nm: float = 100.0, on_progress=None) -> dict:
    """Estimate a PSF from one stack: 'blind' (its own puncta) or 'beads'.
    Returns {'record': PSFRecord, 'summary': str}."""
    import numpy as np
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

def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


class Tip:
    """A short explanation that appears when the pointer rests on a widget."""

    def __init__(self, widget, text: str, delay: int = 450):
        self.w, self.text, self.delay = widget, text, delay
        self.top, self.job = None, None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._leave, add="+")
        widget.bind("<ButtonPress>", self._leave, add="+")

    def _enter(self, _e=None):
        self.job = self.w.after(self.delay, self._show)

    def _leave(self, _e=None):
        if self.job:
            self.w.after_cancel(self.job)
            self.job = None
        if self.top is not None:
            self.top.destroy()
            self.top = None

    def _show(self):
        import tkinter as tk
        if self.top is not None:
            return
        x = self.w.winfo_rootx() + 12
        y = self.w.winfo_rooty() + self.w.winfo_height() + 6
        self.top = t = tk.Toplevel(self.w)
        t.wm_overrideredirect(True)
        t.wm_geometry(f"+{x}+{y}")
        tk.Label(t, text=self.text, justify="left", wraplength=380, background="#ffffe6",
                 foreground="#222", relief="solid", borderwidth=1, padx=7, pady=5).pack()


TIPS = {
    "pixel_size_um": "Used only for stacks whose files do not record the pixel size "
                     "(MetaMorph files normally do). 0 = must be in the file.",
    "z_step_um": "Used only for stacks whose files do not record the z step. 0 = must be in "
                 "the file.",
    "na": "Numerical aperture of the objective (1.46 for the 100x oil objective).",
    "n_immersion": "Refractive index of the immersion medium (1.515 for oil).",
    "ex_nm": "Excitation wavelength (nm): shapes the spinning-disk PSF.",
    "em_nm": "Centre of the emission filter (nm): GFP 519, red 595.",
    "pinhole_um": "Spinning-disk pinhole diameter (60 µm on the X-Light V2).",
    "magnification": "Objective magnification: sets the pinhole size as seen in the sample.",
    "crosstalk": "Pinhole leak: share of light that reaches the camera through neighbouring "
                 "pinholes (out-of-focus haze a spinning disk does not block). 0.5 suits the "
                 "X-Light V2; lower it if deconvolved images look over-sharpened.",
    "decon_iterations": "Richardson-Lucy iterations. More sharpens further but amplifies "
                        "noise; 30-50 suits most stacks.",
    "puncta_k_sigma": "Threshold for puncta, in robust standard deviations above the median "
                      "of the outlined area (threshold k·SD = median + k × SD). Higher = only "
                      "brighter puncta. It can be adjusted on each image while outlining.",
    "puncta_min_area_um2": "Objects smaller than this area (µm²) are not counted as puncta.",
    "background_radius_um": "Subtract local background (rolling radius in µm) before finding "
                            "puncta. 0 = off. Use a radius larger than the biggest punctum.",
    "auto_outline_width_um": "For the automatic outline: parts of the cell thinner than this "
                             "(neurites, single puncta) are left out of the cell body.",
}


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        from wormendosome.params import MICROSCOPES, microscope_for
        self.root, self.tk, self.ttk = root, tk, ttk
        root.title(TITLE)
        self.settings = load_settings()
        self.files, self.units, self.unit_errors = [], [], []
        self.search_dirs = []
        self.cond_override = {}               # unit label -> condition typed by the user
        self.classifier, self.classifier_path = None, ""
        self.recorded_path = ""
        self._clf_session = {}
        lo = self.settings.get("last_results", "")
        self.last_out = lo if lo and os.path.exists(os.path.join(lo, "per_animal.csv")) else ""
        self.last_report = (os.path.join(self.last_out, "report.html")
                            if self.last_out and os.path.exists(os.path.join(self.last_out, "report.html"))
                            else "")
        self._loading = True                  # no auto-save while the window is built
        self._save_job = None
        self._cur_unit = 0
        self._n_bad = 0
        d = Params().to_dict()
        d.update({k: v for k, v in self.settings.get("params", {}).items() if k in d})
        self.vars, self.entries = {}, {}
        st = ttk.Style()
        st.configure("Bad.TEntry", foreground="#b00020")
        st.configure("Run.TButton", font=("", 13, "bold"), padding=(14, 6))
        st.configure("Step.TLabelframe.Label", font=("", 12, "bold"))
        st.configure("Warn.TLabel", foreground="#b00020")
        self._menus()

        # ---- a newer version (shown only when there is one) ----
        self.update_bar = ttk.Frame(root, padding=(10, 6))
        outer = ttk.Frame(root, padding=(10, 6, 10, 10))
        outer.pack(fill="both", expand=True)
        self.outer = outer
        outer.columnconfigure(0, weight=1)

        def step(row, title):
            f = ttk.LabelFrame(outer, text=title, style="Step.TLabelframe", padding=(8, 4))
            f.grid(row=row, column=0, sticky="nsew", pady=(0, 6))
            f.columnconfigure(0, weight=1)
            return f

        # ================= 1. stacks ================= #
        s1 = step(0, "1  Add stacks and set conditions")
        cols = [("cond", "Condition", 150), ("image", "Image", 230), ("chan", "Channels", 190),
                ("nz", "Slices", 50), ("px", "Pixel µm", 70), ("dz", "z step µm", 70),
                ("status", "Check", 330)]
        tf = ttk.Frame(s1)
        tf.grid(row=0, column=0, sticky="nsew")
        tf.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(tf, columns=[c for c, _, _ in cols], show="headings",
                                  height=7, selectmode="extended")
        for c, lab, w in cols:
            self.table.heading(c, text=lab)
            self.table.column(c, width=w, stretch=(c in ("image", "status")),
                              anchor="center" if c in ("nz", "px", "dz") else "w")
        self.table.tag_configure("bad", foreground="#b00020")
        self.table.tag_configure("note", foreground="#8a5a00")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        self.table.grid(row=0, column=0, sticky="ew")
        sb.grid(row=0, column=1, sticky="ns")
        self.table.bind("<Double-1>", lambda e: self.set_condition())
        bb = ttk.Frame(s1)
        bb.grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Button(bb, text="Add files...", command=self.add_files).pack(side="left")
        ttk.Button(bb, text="Add folder...", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(bb, text="Remove", command=self.remove_files).pack(side="left", padx=4)
        ttk.Button(bb, text="Clear", command=self.clear_files).pack(side="left")
        ttk.Label(bb, text="     conditions from").pack(side="left")
        self.cond_var = tk.StringVar(value=self.settings.get("conditions", "folder"))
        cb = ttk.Combobox(bb, textvariable=self.cond_var, state="readonly", width=8,
                          values=["folder", "prefix", "none"])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._fill_table())
        Tip(cb, "folder: each stack's condition is the name of its folder (e.g. WT_untreated)\n"
                "prefix: the part of the file name before the last - or _ (WT-3 -> WT)\n"
                "none: set conditions yourself with 'Set condition...'")
        ttk.Button(bb, text="Set condition...", command=self.set_condition).pack(side="left", padx=4)
        ttk.Button(bb, text="Find missing stacks...", command=self.find_missing).pack(side="left", padx=4)
        self.summary_lbl = ttk.Label(s1, text="", foreground="#555")
        self.summary_lbl.grid(row=2, column=0, sticky="w", pady=(2, 0))
        self._dnd_ok = self._enable_drop()

        # ================= 2. channel and microscope ================= #
        s2 = step(1, "2  Channel and microscope")
        pr = ttk.Frame(s2)
        pr.grid(row=0, column=0, sticky="w")
        ttk.Label(pr, text="Experiment preset").pack(side="left")
        self.preset_var = tk.StringVar(value="")
        self.preset_combo = ttk.Combobox(pr, textvariable=self.preset_var, state="readonly",
                                         width=30)
        self.preset_combo.pack(side="left", padx=6)
        self.preset_combo.bind("<<ComboboxSelected>>", lambda e: self._preset_chosen())
        Tip(self.preset_combo, "A named set of every setting (channel, microscope, "
                               "deconvolution, puncta) for one kind of experiment, e.g. "
                               "'RAB-7 intestine' or 'FIRE-pHLy ALM'. Choose one to set them all.")
        ttk.Button(pr, text="Save as preset...", command=self._preset_save).pack(side="left", padx=2)
        ttk.Button(pr, text="Delete", command=self._preset_delete).pack(side="left", padx=2)
        ttk.Button(pr, text="Export...", command=self.save_preset).pack(side="left", padx=(12, 2))
        ttk.Button(pr, text="Import...", command=self.load_preset).pack(side="left", padx=2)
        self._refresh_presets()

        ch = ttk.Frame(s2)
        ch.grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(ch, text="Analyse channel").pack(side="left")
        self.sig_var = tk.StringVar(value=d["signal_channel"])
        self.sig_combo = ttk.Combobox(ch, textvariable=self.sig_var, width=16)
        self.sig_combo.pack(side="left", padx=4)
        ttk.Label(ch, text="   DAPI (gut granules, optional)").pack(side="left")
        self.dapi_var = tk.StringVar(value=d["dapi_channel"] or "(none)")
        self.dapi_combo = ttk.Combobox(ch, textvariable=self.dapi_var, width=14)
        self.dapi_combo.pack(side="left", padx=4)
        Tip(self.dapi_combo, "Intestine only: autofluorescent gut granules seen in the DAPI "
                             "channel are left out of the measured area.")
        lab = ttk.Label(ch, text="   if not in the file:  pixel µm")
        lab.pack(side="left")
        self._entry(ch, "pixel_size_um", d, 6)
        ttk.Label(ch, text="z step µm").pack(side="left")
        self._entry(ch, "z_step_um", d, 6)

        mc = ttk.Frame(s2)
        mc.grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Label(mc, text="Microscope").pack(side="left")
        self.CUSTOM = "custom (see Advanced)"
        self.micro_var = tk.StringVar()
        self.micro_combo = ttk.Combobox(mc, textvariable=self.micro_var, state="readonly", width=52,
                                        values=list(MICROSCOPES) + [self.CUSTOM])
        self.micro_combo.pack(side="left", padx=6)
        self.micro_combo.bind("<<ComboboxSelected>>", lambda e: self._microscope_chosen())
        Tip(self.micro_combo, "Sets the optics used to model the point-spread function for "
                              "deconvolution. It must match the channel analysed (GFP or red).")
        self.mismatch = ttk.Frame(s2)
        self.mismatch_lbl = ttk.Label(self.mismatch, text="", style="Warn.TLabel", wraplength=760)
        self.mismatch_lbl.pack(side="left")
        self.mismatch_btn = ttk.Button(self.mismatch, text="", command=self._fix_optics)
        self.mismatch_btn.pack(side="left", padx=8)
        self._mismatch_row = 3

        # ================= 3. analysis ================= #
        s3 = step(2, "3  Analysis")
        dc = ttk.Frame(s3)
        dc.grid(row=0, column=0, sticky="w")
        ttk.Label(dc, text="Deconvolution").pack(side="left")
        self.decon_var = tk.BooleanVar(value=d["deconvolve"])
        ttk.Checkbutton(dc, text="on", variable=self.decon_var).pack(side="left", padx=4)
        ttk.Label(dc, text="  PSF").pack(side="left")
        self.PSF_CHOICES = [("session", "session PSF (file)"),
                            ("theoretical", "theoretical (from optics)"),
                            ("blind", "blind, each stack")]
        self.psfmode_var = tk.StringVar()
        self.psf_combo = ttk.Combobox(dc, textvariable=self.psfmode_var, state="readonly",
                                      width=22, values=[l for _, l in self.PSF_CHOICES])
        self.psf_combo.pack(side="left", padx=4)
        Tip(self.psf_combo, "session PSF: one PSF for the whole imaging session (from beads or "
                            "a representative stack) - best for comparing conditions.\n"
                            "theoretical: computed from the microscope optics.\n"
                            "blind: estimated from each stack's own puncta.")
        keys = [k for k, _ in self.PSF_CHOICES]
        self.psf_combo.current(keys.index(d["psf_mode"]) if d["psf_mode"] in keys else 0)
        self.psf_file = d["psf_file"] if d["psf_file"] and os.path.exists(d["psf_file"]) else ""
        ttk.Button(dc, text="Choose PSF file...", command=self.choose_psf).pack(side="left", padx=2)
        ttk.Button(dc, text="Make session PSF...", command=self.make_psf).pack(side="left", padx=2)
        self.gpu_var = tk.BooleanVar(value=d.get("gpu", "auto") != "cpu")
        ttk.Checkbutton(dc, text="use GPU if available", variable=self.gpu_var).pack(side="left", padx=8)
        self.psf_lbl = ttk.Label(s3, text="", foreground="#555")
        self.psf_lbl.grid(row=1, column=0, sticky="w")
        self._update_psf_label()
        self.psf_combo.bind("<<ComboboxSelected>>", lambda e: (self._update_psf_label(),
                                                                self._schedule_save()))
        an = ttk.Frame(s3)
        an.grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Label(an, text="Measure on").pack(side="left")
        self.Z_CHOICES = [("max", "maximum projection"), ("sum", "sum projection"),
                          ("slice", "one slice (the sharpest)"), ("each", "each slice")]
        self.z_var = tk.StringVar()
        self.z_combo = ttk.Combobox(an, textvariable=self.z_var, state="readonly", width=18,
                                    values=[l for _, l in self.Z_CHOICES])
        self.z_combo.pack(side="left", padx=4)
        zk = [k for k, _ in self.Z_CHOICES]
        self.z_combo.current(zk.index(d["z_projection"]) if d["z_projection"] in zk else 0)
        self.auto_var = tk.BooleanVar(value=bool(d.get("auto_outline", False)))
        ao = ttk.Checkbutton(an, text="start each outline from an automatic outline of the cell "
                                      "body (you check and correct it)", variable=self.auto_var)
        ao.pack(side="left", padx=(16, 0))
        Tip(ao, "Finds the cell body (e.g. an ALM neuron) and proposes its outline; you correct "
                "it with Add / Erase or redraw it. Tested on ALM touch neurons (agreement with "
                "hand outlines: Dice 0.87 median), not yet on intestine. Each image's results "
                "record whether its outline was automatic.")
        ex = ttk.Frame(s3)
        ex.grid(row=3, column=0, sticky="w", pady=(4, 0))
        ttk.Button(ex, text="Re-use outlines...", command=self.choose_recorded).pack(side="left")
        self.rec_lbl = ttk.Label(ex, text="(from an earlier run's thresholds.csv)", foreground="#555")
        self.rec_lbl.pack(side="left", padx=6)
        ttk.Button(ex, text="Load classifier...", command=self.load_classifier).pack(side="left", padx=(16, 2))
        self.clf_lbl = ttk.Label(ex, text="(or train one while outlining)", foreground="#555")
        self.clf_lbl.pack(side="left", padx=4)
        self.adv_open = tk.BooleanVar(value=False)
        self.adv_btn = ttk.Button(ex, text="", command=self._toggle_advanced)
        self.adv_btn.pack(side="left", padx=(24, 0))

        # advanced: optics, deconvolution and puncta details
        self.adv = ttk.Frame(s3, padding=(0, 6, 0, 0))
        self.adv_row = 4
        op = ttk.Frame(self.adv)
        op.pack(anchor="w")
        ttk.Label(op, text="Optics", width=12).pack(side="left")
        for k, lab, w in (("na", "NA", 5), ("n_immersion", "immersion n", 6),
                          ("ex_nm", "excitation nm", 5), ("em_nm", "emission nm", 5),
                          ("pinhole_um", "pinhole µm", 5), ("magnification", "magnification", 5),
                          ("crosstalk", "pinhole leak", 4)):
            ttk.Label(op, text=lab).pack(side="left")
            self._entry(op, k, d, w)
        self.mod_var = tk.StringVar(value=d["modality"])
        ttk.Combobox(op, textvariable=self.mod_var, state="readonly", width=13,
                     values=["spinning_disk", "widefield"]).pack(side="left", padx=4)
        dd = ttk.Frame(self.adv)
        dd.pack(anchor="w", pady=(4, 0))
        ttk.Label(dd, text="Deconvolution", width=12).pack(side="left")
        ttk.Label(dd, text="iterations").pack(side="left")
        self._entry(dd, "decon_iterations", d, 4)
        ttk.Label(dd, text="noise").pack(side="left")
        self.noise_var = tk.StringVar(value=d["noise"])
        nc = ttk.Combobox(dd, textvariable=self.noise_var, state="readonly", width=7,
                          values=["none", "low", "medium", "high"])
        nc.pack(side="left", padx=4)
        Tip(nc, "Regularisation against noise during deconvolution. 'high' for dim, noisy "
                "stacks; 'low' or 'none' for bright ones.")
        self.reuse_var = tk.BooleanVar(value=d.get("reuse_deconvolutions", True))
        ttk.Checkbutton(dd, text="re-use saved deconvolutions when nothing changed",
                        variable=self.reuse_var).pack(side="left", padx=8)
        pu = ttk.Frame(self.adv)
        pu.pack(anchor="w", pady=(4, 0))
        ttk.Label(pu, text="Puncta", width=12).pack(side="left")
        for k, lab, w in (("puncta_k_sigma", "threshold k·SD", 4),
                          ("puncta_min_area_um2", "min area µm²", 6),
                          ("background_radius_um", "background radius µm", 4)):
            ttk.Label(pu, text=lab).pack(side="left")
            self._entry(pu, k, d, w)
        self.shape_var = tk.BooleanVar(value=d["shape_factors"])
        ttk.Checkbutton(pu, text="shape factors", variable=self.shape_var).pack(side="left", padx=6)
        ol = ttk.Frame(self.adv)
        ol.pack(anchor="w", pady=(4, 0))
        ttk.Label(ol, text="Outline", width=12).pack(side="left")
        ttk.Label(ol, text="automatic outline leaves out parts thinner than µm").pack(side="left")
        self._entry(ol, "auto_outline_width_um", d, 4)

        # ================= 4. run ================= #
        s4 = step(3, "4  Run")
        s4.columnconfigure(1, weight=1)
        ttk.Label(s4, text="Results go in").grid(row=0, column=0, sticky="w")
        self.out_var = tk.StringVar(value=self.settings.get("outdir", ""))
        ttk.Entry(s4, textvariable=self.out_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(s4, text="Choose...", command=self.choose_out).grid(row=0, column=2)
        self.newdir_var = tk.BooleanVar(value=self.settings.get("new_folder", True))
        ttk.Checkbutton(s4, text="a new dated folder for each run, e.g. "
                                 "wormendosome_results_2026-12-20 (recommended)",
                        variable=self.newdir_var).grid(row=1, column=1, sticky="w", padx=6)
        rb = ttk.Frame(s4)
        rb.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.run_btn = ttk.Button(rb, text="Run analysis", style="Run.TButton",
                                  command=self.run, default="active")
        self.run_btn.pack(side="left")
        self.ready_lbl = ttk.Label(rb, text="", wraplength=640, justify="left")
        self.ready_lbl.pack(side="left", padx=12)
        self.prog = ttk.Progressbar(rb, mode="determinate", length=200)
        self.prog.pack(side="right")
        self.status_lbl = ttk.Label(rb, text="", foreground="#555")
        self.status_lbl.pack(side="right", padx=8)

        # ================= 5. results ================= #
        s5 = step(4, "5  Results")
        r5 = ttk.Frame(s5)
        r5.grid(row=0, column=0, sticky="w")
        self.report_btn = ttk.Button(r5, text="Open report", command=self.open_report,
                                     state="normal" if self.last_report else "disabled")
        self.report_btn.pack(side="left")
        ttk.Button(r5, text="Open in Stats", command=self.open_stats).pack(side="left", padx=4)
        ttk.Button(r5, text="Make figure panels...", command=self.figure_panels).pack(side="left", padx=4)
        ttk.Button(r5, text="Show results folder",
                   command=lambda: self.last_out and self._open_folder(self.last_out)
                   ).pack(side="left", padx=4)
        self.results_lbl = ttk.Label(r5, text=(f"last results: {self.last_out}" if self.last_out
                                               else ""), foreground="#555")
        self.results_lbl.pack(side="left", padx=10)

        self.log = tk.Text(outer, height=7, width=110, wrap="word")
        self.log.grid(row=5, column=0, sticky="nsew")
        outer.rowconfigure(5, weight=1)

        # microscope preset shown for the current optics
        self._micro_busy = False
        self.micro_var.set(microscope_for(self._optics_values()) or self.CUSTOM)
        self._show_advanced(self.micro_var.get() == self.CUSTOM)
        # keep settings, the table's checks and the preset in step with every change
        for k, v in self.vars.items():
            v.trace_add("write", lambda *a, k=k: self._var_changed(k))
        for v in (self.sig_var, self.dapi_var, self.mod_var, self.decon_var, self.noise_var,
                  self.gpu_var, self.reuse_var, self.z_var, self.shape_var, self.out_var,
                  self.newdir_var, self.cond_var, self.auto_var):
            v.trace_add("write", lambda *a: self._var_changed(""))
        self.sig_var.trace_add("write", lambda *a: self._channel_changed())
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._loading = False
        self._validate()
        self.say(f"{TITLE}. Add MetaMorph stacks (.nd files, .stk or .tif stacks, or folders"
                 + ("; you can drag them onto the table" if self._dnd_ok else "")
                 + "), check the table, then Run. All stacks are deconvolved first; then you "
                   "outline the cell or tissue on each image.")
        root.after(2500, lambda: self._check_updates(quiet=True))

    # ---------------- menus, drag and drop, updates ---------------- #
    def _menus(self):
        tk = self.tk
        mb = tk.Menu(self.root)
        fm = tk.Menu(mb, tearoff=0)
        fm.add_command(label="Add files...", command=self.add_files)
        fm.add_command(label="Add folder...", command=self.add_folder)
        fm.add_separator()
        fm.add_command(label="Export settings to a file...", command=self.save_preset)
        fm.add_command(label="Import settings from a file...", command=self.load_preset)
        mb.add_cascade(label="File", menu=fm)
        hm = tk.Menu(mb, tearoff=0)
        self.updcheck_var = tk.BooleanVar(value=self.settings.get("update_check", True))
        hm.add_command(label="Check for updates now", command=lambda: self._check_updates(quiet=False))
        hm.add_checkbutton(label="Check for updates at start", variable=self.updcheck_var,
                           command=lambda: (self.settings.update(update_check=bool(self.updcheck_var.get())),
                                            save_settings(self.settings)))
        hm.add_separator()
        hm.add_command(label="Instructions (README on GitHub)", command=lambda: self._open_url(
            "https://github.com/BarthGrant/wormendosomeAPP#readme"))
        mb.add_cascade(label="Help", menu=hm)
        self.root.config(menu=mb)

    def _open_url(self, url):
        import webbrowser
        webbrowser.open(url)

    def _enable_drop(self) -> bool:
        """Stacks and folders dropped on the window are added (needs tkinterdnd2)."""
        try:
            from tkinterdnd2 import TkinterDnD, DND_FILES
            TkinterDnD._require(self.root)
        except Exception:
            return False

        def dropped(e):
            try:
                paths = list(self.root.tk.splitlist(e.data))
            except Exception:
                paths = [e.data]
            ok = (".nd", ".stk", ".tif", ".tiff", ".nd2", ".czi", ".lif")
            new = [p for p in paths if (os.path.isdir(p) or p.lower().endswith(ok))
                   and p not in self.files]
            if new:
                self.files += new
                self._refresh_units()
            else:
                self.say("nothing to add: drop .nd, .stk or .tif stacks, or folders of them")
            return e.action
        try:
            for w in (self.table, self.outer):
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", dropped)
        except Exception:
            return False
        return True

    def _check_updates(self, quiet: bool):
        import time
        if quiet:
            if not self.settings.get("update_check", True):
                return
            last = float(self.settings.get("update_checked_at", 0) or 0)
            if time.time() - last < 20 * 3600:
                cached = self.settings.get("update_latest")
                if cached:
                    self._offer_update(cached, quiet=True)
                return

        def work():
            from wormendosome.update import latest_release
            try:
                info = latest_release()
            except Exception as exc:
                if not quiet:
                    self.root.after(0, lambda m=str(exc): self._update_msg(
                        f"Could not check for updates ({m}). The latest version is always at "
                        f"github.com/BarthGrant/wormendosomeAPP/releases"))
                return
            self.settings.update(update_checked_at=time.time(), update_latest=info)
            save_settings(self.settings)
            self.root.after(0, lambda: self._offer_update(info, quiet))
        threading.Thread(target=work, daemon=True).start()

    def _update_msg(self, text):
        from tkinter import messagebox
        messagebox.showinfo(TITLE, text, parent=self.root)

    def _offer_update(self, info: dict, quiet: bool):
        from wormendosome.update import newer_than
        v = info.get("version", "")
        if not newer_than(__version__, v):
            if not quiet:
                self._update_msg(f"You have the latest version ({__version__}).")
            return
        if quiet and self.settings.get("update_skip") == v:
            return
        ttk = self.ttk
        bar = self.update_bar
        for w in bar.winfo_children():
            w.destroy()
        ttk.Label(bar, text=f"Version {v} is available (you have {__version__}).",
                  font=("", 12, "bold")).pack(side="left")
        ttk.Button(bar, text="Download", command=lambda: self._open_url(info.get("download") or info.get("url"))
                   ).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="What's new", command=lambda: self._open_url(info.get("url"))
                   ).pack(side="left", padx=4)
        ttk.Button(bar, text="Skip this version", command=lambda: (
            self.settings.update(update_skip=v), save_settings(self.settings), bar.pack_forget())
                   ).pack(side="right", padx=4)
        ttk.Button(bar, text="Later", command=bar.pack_forget).pack(side="right", padx=4)
        Tip(bar.winfo_children()[1], "Downloads the new version. Quit this app, then open "
                                     "the new one (on a Mac: unzip it; the first time, "
                                     "right-click > Open).")
        bar.pack(fill="x", before=self.outer)

    # ---------------- presets ---------------- #
    def _presets(self) -> dict:
        return dict(self.settings.get("presets", {}))

    def _refresh_presets(self):
        names = sorted(self._presets(), key=str.lower)
        self.preset_combo.config(values=names or ["(none saved yet)"])

    def _preset_chosen(self):
        name = self.preset_var.get()
        d = self._presets().get(name)
        if d:
            self._apply(d)
            self.say(f"preset '{name}' applied")

    def _preset_save(self):
        from tkinter import simpledialog, messagebox
        try:
            p = self.params().to_dict()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        name = simpledialog.askstring("Save preset", "Name for these settings (e.g. "
                                      "'RAB-7 intestine', 'FIRE-pHLy ALM'):",
                                      initialvalue=self.preset_var.get() if self.preset_var.get()
                                      in self._presets() else "", parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()
        for k in ("thresholds_file", "classifier_file"):
            p.pop(k, None)
        pr = self._presets()
        if name in pr and not messagebox.askyesno(TITLE, f"Replace the preset '{name}'?",
                                                  parent=self.root):
            return
        pr[name] = p
        self.settings["presets"] = pr
        save_settings(self.settings)
        self._refresh_presets()
        self.preset_var.set(name)
        self.say(f"preset '{name}' saved (File > Export settings shares it with others)")

    def _preset_delete(self):
        from tkinter import messagebox
        name = self.preset_var.get()
        pr = self._presets()
        if name in pr and messagebox.askyesno(TITLE, f"Delete the preset '{name}'?", parent=self.root):
            del pr[name]
            self.settings["presets"] = pr
            save_settings(self.settings)
            self.preset_var.set("")
            self._refresh_presets()

    # ---------------- checks before a run ---------------- #
    def _optics_problem(self) -> str:
        from wormendosome.checks import optics_mismatch
        if not self.decon_var.get():
            return ""
        ch = self.sig_var.get().strip()
        names = [n for u in self.units for n in u.channels] if self.units else []
        if not ch and names:
            ch = names[0]
        m = optics_mismatch(ch, self.vars["em_nm"].get())
        if m or not self.units:
            return m
        from wormendosome.checks import channel_colour, emission_colour
        from wormendosome.metamorph import pick_channel
        if channel_colour(ch):
            return m
        for u in self.units:                       # e.g. 'C1': go by the file's emission
            k = ch if ch in u.channels else pick_channel(list(u.channels), ch)
            st = u.channels.get(k) if k else None
            if st is not None and st.wavelength_nm:
                file_c = emission_colour(st.wavelength_nm)
                opt_c = emission_colour(self.vars["em_nm"].get())
                if file_c and opt_c and file_c != opt_c:
                    return (f"the '{ch}' channel was recorded at {st.wavelength_nm:g} nm "
                            f"({file_c}), but the optics are set for {opt_c} emission "
                            f"({float(self.vars['em_nm'].get()):g} nm): the PSF, and so the "
                            f"deconvolution, would be wrong")
                break
        return m

    def _channel_colour_now(self) -> "str | None":
        """The analysed channel's colour: from its name, else from the emission
        wavelength recorded in the files (e.g. a channel called 'C1')."""
        from wormendosome.checks import channel_colour, emission_colour
        from wormendosome.metamorph import pick_channel
        ch = self.sig_var.get().strip()
        c = channel_colour(ch)
        if c or not self.units:
            return c
        for u in self.units:
            k = ch if ch in u.channels else pick_channel(list(u.channels), ch)
            st = u.channels.get(k) if k else None
            if st is not None and st.wavelength_nm:
                return emission_colour(st.wavelength_nm)
        return None

    def _preset_for_channel(self) -> str:
        from wormendosome.params import MICROSCOPES
        key = {"red": "red", "green": "GFP"}.get(self._channel_colour_now() or "")
        return next((n for n in MICROSCOPES if key and key in n), "") if key else ""

    def _fix_optics(self):
        name = self._preset_for_channel()
        if name:
            self.micro_var.set(name)
            self._microscope_chosen()
        else:
            self._show_advanced(True)
        self._validate()

    def _problems(self) -> list:
        """Problems that would make the run wrong or fail, in plain words."""
        out = []
        bad = [k for k, v in self.vars.items() if not _is_number(v.get())]
        if bad:
            out.append("not a number: " + ", ".join(bad))
        m = self._optics_problem()
        if m:
            out.append(m)
        if self.decon_var.get() and self._psf_key() == "session" and not self.psf_file:
            out.append("no session PSF: make or choose one, or pick the theoretical or blind PSF")
        if not self.out_var.get().strip():
            out.append("choose where results go")
        if not self.units:
            out.append("add stacks")
        return out

    def _validate(self):
        if self._loading or not hasattr(self, "ready_lbl"):
            return
        for k, v in self.vars.items():
            e = self.entries.get(k)
            if e is not None:
                e.configure(style="TEntry" if _is_number(v.get()) else "Bad.TEntry")
        m = self._optics_problem()
        if m:
            fix = self._preset_for_channel()
            self.mismatch_lbl.config(text="⚠ " + m[0].upper() + m[1:])
            self.mismatch_btn.config(text=("Use " + fix.split(" - ")[-1] + " optics") if fix
                                     else "Open Advanced")
            self.mismatch.grid(row=self._mismatch_row, column=0, sticky="w", pady=(4, 0))
        else:
            self.mismatch.grid_remove()
        probs = self._problems()
        if probs:
            self.ready_lbl.config(text="Before running: " + "; ".join(probs), foreground="#b00020")
        else:
            n = len(self.units)
            extra = f"; {self._n_bad} with problems will be skipped" if self._n_bad else ""
            self.ready_lbl.config(text=f"Ready: {n} image(s){extra}.", foreground="#1c5a33")

    def _estimate(self) -> str:
        rate = self.settings.get("decon_s_per_mvox_iter")
        try:
            rate = rate * max(int(float(self.vars["decon_iterations"].get())), 1) if rate else None
        except ValueError:
            rate = None
        if not self.decon_var.get():
            return "no deconvolution"
        mvox = 0.0
        sig = self.sig_var.get().strip()
        from wormendosome.metamorph import pick_channel
        for u in self.units:
            ch = sig if sig in u.channels else pick_channel(list(u.channels), sig) or next(iter(u.channels))
            st = u.channels.get(ch)
            if st is not None and st.shape_yx:
                mvox += st.n_z * st.shape_yx[0] * st.shape_yx[1] / 1e6
        if not rate or not mvox:
            return "estimated after the first run on this computer"
        sec = rate * mvox
        t = f"about {sec / 60:.0f} min" if sec >= 90 else f"about {sec:.0f} s"
        return f"{t} if none is re-used (saved deconvolutions are re-used)"

    def _confirm_run(self, params) -> bool:
        """One look at what is about to happen; returns True to go ahead."""
        tk, ttk = self.tk, self.ttk
        from collections import Counter
        conds = Counter(c or "(none)" for c in self._conditions().values())
        pxs = sorted({f"{st.pixel_size_um:.4g}" for u in self.units for st in u.channels.values()
                      if st.pixel_size_um})
        zs = sorted({f"{st.z_step_um:.3g}" for u in self.units for st in u.channels.values()
                     if st.z_step_um and st.n_z > 1})
        lines = [("Images", f"{len(self.units) - self._n_bad} to analyse"
                  + (f" ({self._n_bad} with problems skipped)" if self._n_bad else "")),
                 ("Conditions", ", ".join(f"{c} ({n})" for c, n in conds.items())),
                 ("Channel", params.signal_channel or "(first)"),
                 ("Microscope", self.micro_var.get()),
                 ("Pixel / z step", f"{', '.join(pxs) or '?'} µm / {', '.join(zs) or '-'} µm"),
                 ("Deconvolution", (f"{dict(self.PSF_CHOICES)[params.psf_mode]}, "
                                    f"{params.decon_iterations} iterations, noise {params.noise}"
                                    if params.deconvolve else "off")),
                 ("Time", self._estimate()),
                 ("Measure on", dict(self.Z_CHOICES)[params.z_projection]),
                 ("Outlines", "automatic outline proposed, you check each" if params.auto_outline
                  else "drawn by hand on each image")]
        if len(pxs) > 1 or len(zs) > 1:
            lines.append(("Note", "the stacks differ in pixel size or z step: compare "
                                  "intensities only between stacks taken alike"))
        m = self._optics_problem()
        win = tk.Toplevel(self.root)
        win.title("Ready to run")
        win.transient(self.root)
        f = ttk.Frame(win, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Check before the run starts", font=("", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        for i, (k, v) in enumerate(lines, start=1):
            ttk.Label(f, text=k, foreground="#555").grid(row=i, column=0, sticky="nw", padx=(0, 12))
            ttk.Label(f, text=v, wraplength=520, justify="left").grid(row=i, column=1, sticky="w")
        r = len(lines) + 1
        if m:
            ttk.Label(f, text="⚠ " + m[0].upper() + m[1:], style="Warn.TLabel", wraplength=600,
                      justify="left").grid(row=r, column=0, columnspan=2, sticky="w", pady=(10, 0))
            r += 1
        res = {"go": False}
        bb = ttk.Frame(f)
        bb.grid(row=r, column=0, columnspan=2, sticky="e", pady=(14, 0))

        def go(fix=False):
            if fix:
                self._fix_optics()
            res["go"] = True
            win.destroy()
        ttk.Button(bb, text="Cancel", command=win.destroy).pack(side="right")
        if m and self._preset_for_channel():
            ttk.Button(bb, text="Run anyway", command=go).pack(side="right", padx=6)
            ttk.Button(bb, text="Fix the optics and run", style="Run.TButton", default="active",
                       command=lambda: go(True)).pack(side="right", padx=6)
        else:
            ttk.Button(bb, text="Run", style="Run.TButton", default="active",
                       command=go).pack(side="right", padx=6)
        win.bind("<Return>", lambda e: go(bool(m and self._preset_for_channel())))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        x = self.root.winfo_rootx() + max((self.root.winfo_width() - win.winfo_reqwidth()) // 2, 0)
        y = self.root.winfo_rooty() + 120
        win.geometry(f"+{x}+{y}")
        win.grab_set()
        self.root.wait_window(win)
        return res["go"]


    # ---------------- helpers ---------------- #
    def _entry(self, parent, key, d, width):
        v = self.tk.StringVar(value=str(d[key]))
        self.vars[key] = v
        e = self.ttk.Entry(parent, textvariable=v, width=width)
        e.pack(side="left", padx=(2, 8))
        self.entries[key] = e
        if key in TIPS:
            Tip(e, TIPS[key])

    def _optics_values(self) -> dict:
        from wormendosome.params import OPTICS_FIELDS
        out = {k: self.vars[k].get() for k in OPTICS_FIELDS if k in self.vars}
        out["modality"] = self.mod_var.get()
        return out

    def _microscope_chosen(self):
        from wormendosome.params import MICROSCOPES
        name = self.micro_var.get()
        if name in MICROSCOPES:
            self._micro_busy = True
            for k, v in MICROSCOPES[name].items():
                if k == "modality":
                    self.mod_var.set(v)
                elif k in self.vars:
                    self.vars[k].set(f"{v:g}" if isinstance(v, float) else str(v))
            self._micro_busy = False
            self.say(f"microscope: {name}")
        else:
            self._show_advanced(True)
        self._schedule_save()

    def _channel_changed(self):
        """With a Grant lab preset, follow the analysed channel: GFP or red filters."""
        from wormendosome.params import MICROSCOPES
        cur = self.micro_var.get()
        if self._loading or cur not in MICROSCOPES:
            return
        want = self._preset_for_channel()
        if want and want != cur:
            self.micro_var.set(want)
            self._microscope_chosen()

    def _var_changed(self, key):
        if self._loading:
            return
        from wormendosome.params import OPTICS_FIELDS, microscope_for
        if key in OPTICS_FIELDS and not self._micro_busy:
            self.micro_var.set(microscope_for(self._optics_values()) or self.CUSTOM)
        if key in ("pixel_size_um", "z_step_um", "") and self.units is not None:
            self._fill_table()
        self._validate()
        self._schedule_save()

    def _toggle_advanced(self):
        self._show_advanced(not self.adv_open.get())
        self._schedule_save()

    def _show_advanced(self, show: bool):
        self.adv_open.set(bool(show))
        if show:
            self.adv.grid(row=self.adv_row, column=0, sticky="w")
            self.adv_btn.config(text="Advanced settings ▾")
        else:
            self.adv.grid_remove()
            self.adv_btn.config(text="Advanced settings ▸")

    def _schedule_save(self):
        """Settings are kept as they are changed (not only when a run starts)."""
        if self._loading:
            return
        if self._save_job:
            try:
                self.root.after_cancel(self._save_job)
            except Exception:
                pass
        self._save_job = self.root.after(600, self._save_now)

    def _save_now(self):
        self._save_job = None
        try:
            p = self.params().to_dict()
        except ValueError:
            p = None                         # a half-typed number: keep the last good ones
        if p is not None:
            self.settings["params"] = p
        self.settings.update(outdir=self.out_var.get().strip(), conditions=self.cond_var.get(),
                             new_folder=bool(self.newdir_var.get()),
                             advanced_open=bool(self.adv_open.get()))
        save_settings(self.settings)

    def _on_close(self):
        self._save_now()
        self.root.destroy()


    def _status(self, text):
        try:
            self.root.after(0, lambda: self.status_lbl.config(text=text))
        except Exception:
            pass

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
                 reuse_deconvolutions=bool(self.reuse_var.get()),
                 z_projection=self._z_key(), shape_factors=self.shape_var.get(),
                 auto_outline=bool(self.auto_var.get()),
                 thresholds_file=self.recorded_path, classifier_file=self.classifier_path)
        return Params(**d)

    # ---------------- files and the stack table ---------------- #
    def _refresh_units(self):
        from wormendosome.metamorph import collect_inputs, find_units
        self.unit_errors = []
        try:
            self.units = (find_units(collect_inputs(self.files), self.search_dirs,
                                     errors=self.unit_errors) if self.files else [])
        except Exception as exc:
            self.units = []
            self.say(f"could not read the chosen files: {exc}")
        names = []
        for u in self.units:
            for n in u.channels:
                if n not in names:
                    names.append(n)
        self.sig_combo.config(values=names)
        self.dapi_combo.config(values=["(none)"] + names)
        if names and self.sig_var.get() not in names:
            from wormendosome.metamorph import pick_channel
            if not pick_channel(names, self.sig_var.get()):
                non_dapi = [n for n in names if "dapi" not in n.lower() and "405" not in n]
                self.sig_var.set(non_dapi[0] if non_dapi else names[0])
        if names and self.dapi_var.get() in ("(none)", ""):
            dap = [n for n in names if "dapi" in n.lower()]
            if dap:
                self.dapi_var.set(dap[0])
        self._fill_table()
        msg = f"{len(self.units)} image(s) in {len(self.files)} chosen file(s)/folder(s)"
        n_nd = sum(1 for p, _ in self.unit_errors if p.lower().endswith(".nd"))
        if n_nd:
            msg += (f"; {n_nd} .nd file(s) without their stacks - see the "
                    f"table, or use 'Find missing stacks...'")
        if len(self.unit_errors) > n_nd:
            msg += f"; {len(self.unit_errors) - n_nd} file(s) could not be read - see the table"
        self.say(msg)

    def _conditions(self) -> dict:
        """unit label -> condition: from the folder or file name, or as typed."""
        from wormendosome.batch import group_by_folder, group_by_prefix
        mode = self.cond_var.get()
        srcs = [u.source for u in self.units]
        base = (group_by_folder(srcs) if mode == "folder" else
                group_by_prefix(srcs) if mode == "prefix" else {})
        return {u.label: self.cond_override.get(u.label, base.get(u.source, ""))
                for u in self.units}

    def _unit_check(self, u, px_fallback, dz_fallback, decon, sig):
        from wormendosome.metamorph import pick_channel
        problems, notes = [], []
        names = list(u.channels)
        ch = (sig if sig in u.channels else pick_channel(names, sig)) if sig else names[0]
        if sig and not ch:
            problems.append(f"no '{sig}' channel")
        st = u.channels.get(ch) if ch else next(iter(u.channels.values()))
        if st is not None:
            notes += list(getattr(st, "notes", []))
            if not st.pixel_size_um and not px_fallback:
                problems.append("pixel size not in file: enter 'pixel µm'")
            if decon and st.n_z > 1 and not st.z_step_um and not dz_fallback:
                problems.append("z step not in file: enter 'z step µm'")
            if decon and st.n_z == 1:
                notes.append("single plane: 2-D deconvolution")
            nd_dir = os.path.dirname(os.path.abspath(u.source))
            elsewhere = {os.path.dirname(os.path.abspath(s.path)) for s in u.channels.values()}
            if u.source.lower().endswith(".nd") and elsewhere != {nd_dir}:
                notes.append("stacks found in " + ", ".join(os.path.basename(e) or e for e in elsewhere))
        return st, problems, notes

    def _fill_table(self):
        if not hasattr(self, "table"):
            return
        def num(k):
            try:
                return float(self.vars[k].get())
            except ValueError:
                return 0.0
        px_fb, dz_fb = num("pixel_size_um"), num("z_step_um")
        decon, sig = bool(self.decon_var.get()), self.sig_var.get().strip()
        conds = self._conditions()
        self.table.delete(*self.table.get_children())
        self._rows = {}
        n_bad = 0
        pending = []                           # problems first, so they are seen
        for path, exc in self.unit_errors:
            pending.append((0, ("", os.path.basename(path), "", "", "", "",
                                (f"stacks not found: {exc}" if path.lower().endswith(".nd")
                                 else f"cannot read: {exc}")), ("bad",), ("error", path)))
        for u in self.units:
            st, problems, notes = self._unit_check(u, px_fb, dz_fb, decon, sig)
            px = (f"{st.pixel_size_um:.4g}" if st is not None and st.pixel_size_um else
                  (f"{px_fb:g}*" if px_fb else "?"))
            dz = (f"{st.z_step_um:.3g}" if st is not None and st.z_step_um else
                  ("-" if st is not None and st.n_z == 1 else (f"{dz_fb:g}*" if dz_fb else "?")))
            status = "; ".join(problems) if problems else ("ok" + ("; " + "; ".join(notes) if notes else ""))
            tag = "bad" if problems else ("note" if notes else "")
            pending.append((0 if problems else 1,
                            (conds.get(u.label, ""), u.label, ", ".join(u.channels),
                             st.n_z if st is not None else "", px, dz, status),
                            (tag,) if tag else (), ("unit", u)))
        for _, vals, tags, ref in sorted(pending, key=lambda t: t[0]):
            iid = self.table.insert("", "end", values=vals, tags=tags)
            self._rows[iid] = ref
            n_bad += "bad" in tags
        groups = {}
        for c in conds.values():
            groups[c or "(none)"] = groups.get(c or "(none)", 0) + 1
        txt = f"{len(self.units)} image(s)"
        if groups:
            txt += f"  ·  {len(groups)} condition(s): " + ", ".join(f"{c} ({n})" for c, n in groups.items())
        if n_bad:
            txt += f"  ·  {n_bad} with problems (red) - they would be skipped"
        if any(str(v).endswith("*") for iid in self.table.get_children()
               for v in self.table.item(iid, "values")[4:6]):
            txt += "  ·  * = from the 'if not in the file' setting"
        if not self.units and not self.unit_errors:
            txt = ("Drag .nd files, stacks or folders onto this table, or use Add files / Add folder"
                   if getattr(self, "_dnd_ok", False) else
                   "Add .nd files, stacks or folders with Add files / Add folder")
        self.summary_lbl.config(text=txt)
        self._n_bad = n_bad
        self._validate()

    def set_condition(self):
        from tkinter import simpledialog
        sel = [self._rows[i][1] for i in self.table.selection() if self._rows.get(i, ("",))[0] == "unit"]
        if not sel:
            self.say("select one or more images in the table first (click, shift-click), then "
                     "'Set condition...' (or double-click a row)")
            return
        cur = self._conditions().get(sel[0].label, "")
        name = simpledialog.askstring("Condition", f"Condition (genotype, treatment) for the "
                                      f"{len(sel)} selected image(s):", initialvalue=cur,
                                      parent=self.root)
        if name is None:
            return
        for u in sel:
            self.cond_override[u.label] = name.strip()
        self._fill_table()

    def find_missing(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Folder that holds the missing stack files",
                                    parent=self.root)
        if not d:
            return
        before = len(self.unit_errors)
        if d not in self.search_dirs:
            self.search_dirs.append(d)
        self._refresh_units()
        self.say(f"looked in {d}: {before - len(self.unit_errors)} of {before} .nd file(s) "
                 f"now have their stacks")

    def add_files(self):
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(title="Image stacks", parent=self.root,
                                         filetypes=[("Image stacks", "*.nd *.stk *.STK *.tif *.TIF "
                                                     "*.tiff *.nd2 *.czi *.lif"),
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
        sel = [self._rows[i] for i in self.table.selection() if i in self._rows]
        drop, drop_paths = set(), set()
        for kind, x in sel:
            if kind == "unit":
                drop.add(x.source)
                drop_paths |= {os.path.abspath(s.path) for s in x.channels.values()}
            else:
                drop.add(x)
        self.files = [f for f in self.files if f not in drop and os.path.abspath(f) not in drop_paths]
        if any(os.path.isdir(f) for f in self.files) and sel:
            self.say("images inside an added folder come back with the folder; remove the "
                     "folder, or set their condition and leave them out in Stats")
        self._refresh_units()

    def clear_files(self):
        self.files, self.cond_override, self.search_dirs = [], {}, []
        self._refresh_units()

    def choose_out(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Where results go", parent=self.root)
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
        self._loading = True
        try:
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
            if "reuse_deconvolutions" in d:
                self.reuse_var.set(bool(d["reuse_deconvolutions"]))
            if d.get("z_projection") in [k for k, _ in self.Z_CHOICES]:
                self.z_combo.current([k for k, _ in self.Z_CHOICES].index(d["z_projection"]))
            if "shape_factors" in d:
                self.shape_var.set(bool(d["shape_factors"]))
            if "auto_outline" in d:
                self.auto_var.set(bool(d["auto_outline"]))
        finally:
            self._loading = False
        from wormendosome.params import microscope_for
        self.micro_var.set(microscope_for(self._optics_values()) or self.CUSTOM)
        self._update_psf_label()
        self._fill_table()
        self._validate()
        self._schedule_save()

    # ---------------- running ---------------- #
    def _progress(self, i, n, name):
        self._cur_unit, self._n_units = i, max(n, 1)
        def upd():
            self.prog.config(maximum=max(n, 1), value=i)
        self.root.after(0, upd)
        if name.startswith("deconvolved"):
            self.say(f"\n{name}. Draw the outline on each image as it opens.")
            self._status("drawing outlines")
        elif name in ("done", "stopped"):
            self._status(name)
        else:
            self.say(f"[{i + 1}/{n}] {name}: reading and deconvolving...")
            left = name[name.rfind("(about"):] if "(about" in name else ""
            self._status(f"deconvolving {i + 1} of {n} {left}".strip())

    def _decon_progress(self, k, n):
        """Within one stack: moves the bar part of the way to the next stack."""
        i = getattr(self, "_cur_unit", 0)
        self.root.after(0, lambda: self.prog.config(value=i + min(k / max(n, 1), 1.0)))

    def _notify(self, title, msg):
        """A notification (Mac) or a beep (Windows), and the window brought forward,
        for when the user has walked away during the deconvolutions."""
        import subprocess
        try:
            if sys.platform == "darwin":
                t = msg.replace('"', "'")
                subprocess.Popen(["osascript", "-e", f'display notification "{t}" with title '
                                  f'"{APP_NAME}" subtitle "{title}" sound name "Glass"'])
            elif sys.platform.startswith("win"):
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
        def front():
            try:
                self.root.bell()
                self.root.deiconify()
                self.root.lift()
                self.root.attributes("-topmost", True)
                self.root.after(800, lambda: self.root.attributes("-topmost", False))
            except Exception:
                pass
        self.root.after(0, front)

    def _choose_results_folder(self, base: str, sources: list):
        """The folder this run writes into, and whether to continue an earlier run there.
        Returns (folder, continue_earlier) or (None, None) when the user cancels."""
        import datetime
        import glob
        from tkinter import messagebox
        base = os.path.abspath(os.path.expanduser(base))
        os.makedirs(base, exist_ok=True)

        def state(d):
            try:
                with open(os.path.join(d, "run_state.json")) as fh:
                    return json.load(fh)
            except Exception:
                return None

        def counts(d):
            n_dec = len(glob.glob(os.path.join(d, "deconvolved", "*_deconvolved.tif")))
            n_out = 0
            tp = os.path.join(d, "thresholds.csv")
            if os.path.exists(tp):
                with open(tp, encoding="utf-8-sig") as fh:
                    n_out = max(sum(1 for _ in fh) - 1, 0)
            return n_dec, n_out

        def ask_continue(d):
            n_dec, n_out = counts(d)
            if not (n_dec or n_out):
                return True
            ans = messagebox.askyesnocancel(
                TITLE, f"{os.path.basename(d) or d} already has results for some of these "
                f"stacks: {n_dec} deconvolved stack(s) and {n_out} drawn outline(s).\n\n"
                f"Yes: continue there - re-use them, and draw only the missing outlines.\n"
                f"No: start again in a new folder.", parent=self.root)
            return ans

        if not self.newdir_var.get():
            st = state(base)
            mine = st and set(st.get("sources", [])) & set(sources)
            if mine:
                ans = ask_continue(base)
                if ans is None:
                    return None, None
                if ans:
                    return base, True
                # "No": fall through to a new dated folder
            else:
                ours = {"deconvolved", "images", "rois", "classifiers", "per_animal.csv",
                        "per_object.csv", "thresholds.csv", "report.html", "run_settings.txt",
                        "run_state.json", ".DS_Store"}
                other = [f for f in os.listdir(base) if f not in ours and not f.startswith(".")]
                if other and not messagebox.askyesno(
                        TITLE, f"{base} already holds {len(other)} other file(s) or folder(s) "
                        f"(e.g. {other[0]}). Results will be added among them, and Stats may "
                        f"pick up other result tables in its subfolders.\n\nWrite here anyway? "
                        f"(No: tick 'a new dated folder for each run' instead.)", parent=self.root):
                    return None, None
                return base, False
        # newest earlier results folder in base that covers some of these stacks
        cands = []
        for d in glob.glob(os.path.join(base, "wormendosome_results_*")):
            st = state(d)
            if st and set(st.get("sources", [])) & set(sources):
                cands.append((os.path.getmtime(os.path.join(d, "run_state.json")), d))
        if cands:
            d = max(cands)[1]
            ans = ask_continue(d)
            if ans is None:
                return None, None
            if ans:
                return d, True
        stamp = datetime.date.today().isoformat()
        d = os.path.join(base, f"wormendosome_results_{stamp}")
        k = 2
        while os.path.exists(d):
            d = os.path.join(base, f"wormendosome_results_{stamp}_{k}")
            k += 1
        os.makedirs(d)
        return d, False

    def run(self):
        from tkinter import messagebox
        from wormendosome.batch import read_thresholds, RunStopped
        if not self.units:
            messagebox.showerror(TITLE, "Add some MetaMorph stacks first." +
                                 (" The .nd files chosen have no stacks next to them; use "
                                  "'Find missing stacks...'." if self.unit_errors else ""),
                                 parent=self.root)
            return
        self._fill_table()
        hard = [p for p in self._problems() if not p.startswith("the '")]   # mismatch: asked below
        if hard:
            messagebox.showerror(TITLE, "Before running:\n\n" + "\n".join("• " + p for p in hard),
                                 parent=self.root)
            return
        base = self.out_var.get().strip()
        try:
            params = self.params()
        except ValueError as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        if len(self.units) - self._n_bad <= 0:
            messagebox.showerror(TITLE, "Every image in the table has a problem (red).",
                                 parent=self.root)
            return
        if not self._confirm_run(params):
            return
        params = self.params()                   # the optics may have been fixed
        sources = sorted({os.path.abspath(u.source) for u in self.units})
        outdir, cont = self._choose_results_folder(base, sources)
        if outdir is None:
            return
        recorded = {}
        tp = os.path.join(outdir, "thresholds.csv")
        if os.path.exists(tp):
            if cont:
                recorded.update(read_thresholds(tp))
            else:                                # keep the old outlines out of this run
                import datetime
                os.replace(tp, os.path.join(outdir, f"thresholds_before_"
                                                    f"{datetime.datetime.now():%Y-%m-%d_%H%M}.csv"))
        if self.recorded_path:
            try:
                recorded.update(read_thresholds(self.recorded_path))
            except Exception as exc:
                messagebox.showerror(TITLE, f"could not read {self.recorded_path}: {exc}", parent=self.root)
                return
        conds = self._conditions()
        try:
            import datetime
            with open(os.path.join(outdir, "run_state.json"), "w") as fh:
                json.dump({"app": TITLE, "started": datetime.datetime.now().isoformat(timespec="seconds"),
                           "sources": sources, "inputs": self.files, "search_dirs": self.search_dirs,
                           "conditions": conds}, fh, indent=1)
        except OSError:
            pass
        self._run_params = params
        self.out_var.set(base)
        self._save_now()
        self.run_btn.config(state="disabled")
        self.say(f"\nresults: {outdir}" + (f"  (continuing: {len(recorded)} outline(s) re-used)"
                                           if recorded and cont else ""))

        def phase(name, seconds, info=None):
            mv = (info or {}).get("mvox", 0)
            if name == "deconvolved" and mv > 1 and seconds > 5:
                self.settings["decon_s_per_mvox_iter"] = round(
                    seconds / mv / max(params.decon_iterations, 1), 5)
                save_settings(self.settings)
            if name == "deconvolved" and seconds > 20:
                self._notify("Deconvolution finished", "All stacks are deconvolved - time to "
                             "draw the outlines.")

        def work():
            try:
                res = run_batch(self.files, params, outdir, progress=self._progress,
                                on_warning=lambda m: self.say("WARNING: " + m),
                                review=self._review_from_worker, thresholds=recorded,
                                classifier=self.classifier, decon_progress=self._decon_progress,
                                search_dirs=self.search_dirs, conditions_by_label=conds,
                                on_phase=phase)
                self.say(f"\nanalysed {len(res['rows'])}, skipped {len(res['skipped'])}; "
                         f"results in {outdir}")
                self.last_out, self.last_report = outdir, res.get("report", "")
                self.settings["last_results"] = outdir
                save_settings(self.settings)
                self.root.after(0, lambda: self.report_btn.state(
                    ["!disabled"] if self.last_report else ["disabled"]))
                self.root.after(0, lambda: self.results_lbl.config(text=f"last results: {outdir}"))
                n_bad = sum(1 for r in res["rows"] if (r.get("qc_n_bad") or 0) > 0)
                if n_bad:
                    self.say(f"{n_bad} image(s) have quality problems - see the red flags in "
                             f"the report")
                if self.last_report and self.settings.get("open_report", True):
                    self.root.after(0, self.open_report)
            except RunStopped:
                self.say("run stopped before any image was analysed; the deconvolutions are "
                         "saved, so the next run into the same folder starts with the outlines")
                self.last_out = outdir
            except RuntimeError as exc:
                self.say(f"\nNOTHING ANALYSED: {exc}")
                self.root.after(0, lambda m=str(exc): messagebox.showerror(
                    TITLE, f"No image could be analysed.\n\n{m}", parent=self.root))
            except Exception:
                self.say("ERROR:\n" + traceback.format_exc())
            finally:
                self.root.after(0, lambda: self.run_btn.config(state="normal"))
        from wormendosome.batch import run_batch
        threading.Thread(target=work, daemon=True).start()

    # ---------------- figure panels ---------------- #
    def figure_panels(self):
        tk, ttk = self.tk, self.ttk
        from tkinter import filedialog, messagebox
        from wormendosome.figures import COLOURS
        win = tk.Toplevel(self.root)
        win.title("Figure panels")
        f = ttk.Frame(win, padding=12)
        f.pack(fill="both", expand=True)
        pad = dict(padx=4, pady=4)
        ttk.Label(f, text="Results folder").grid(row=0, column=0, sticky="w", **pad)
        dvar = tk.StringVar(value=self.last_out or self.settings.get("last_panels_dir", ""))
        ttk.Entry(f, textvariable=dvar, width=60).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(f, text="Choose...", command=lambda: dvar.set(
            filedialog.askdirectory(title="Results folder (with a 'deconvolved' folder)",
                                    parent=win) or dvar.get())).grid(row=0, column=2, **pad)
        ttk.Label(f, text="Show").grid(row=1, column=0, sticky="w", **pad)
        pf = ttk.Frame(f)
        pf.grid(row=1, column=1, sticky="w")
        how = tk.StringVar(value="maximum projection")
        ttk.Combobox(pf, textvariable=how, state="readonly", width=20,
                     values=["maximum projection", "sum projection", "one slice"]).pack(side="left")
        ttk.Label(pf, text="  slice number (one slice)").pack(side="left")
        zvar = tk.StringVar(value="")
        ttk.Entry(pf, textvariable=zvar, width=5).pack(side="left", padx=4)
        ttk.Label(pf, text="(empty = middle)").pack(side="left")
        ttk.Label(f, text="Colour").grid(row=2, column=0, sticky="w", **pad)
        col = tk.StringVar(value=self.settings.get("panel_colour", "gray"))
        ttk.Combobox(f, textvariable=col, state="readonly", width=16,
                     values=list(COLOURS)).grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(f, text="Display range").grid(row=3, column=0, sticky="nw", **pad)
        rf = ttk.Frame(f)
        rf.grid(row=3, column=1, sticky="w")
        auto = tk.BooleanVar(value=True)
        ttk.Radiobutton(rf, text="the same for every panel, from all images (0.05-99.95 "
                                 "percentile)", variable=auto, value=True).pack(anchor="w")
        mr = ttk.Frame(rf)
        mr.pack(anchor="w")
        ttk.Radiobutton(mr, text="the same for every panel, set:  min", variable=auto,
                        value=False).pack(side="left")
        lo, hi = tk.StringVar(), tk.StringVar()
        ttk.Entry(mr, textvariable=lo, width=8).pack(side="left", padx=4)
        ttk.Label(mr, text="max").pack(side="left")
        ttk.Entry(mr, textvariable=hi, width=8).pack(side="left", padx=4)
        ttk.Label(f, text="Scale bar µm").grid(row=4, column=0, sticky="w", **pad)
        sbv = tk.StringVar(value=str(self.settings.get("panel_scale_um", 5)))
        ttk.Entry(f, textvariable=sbv, width=6).grid(row=4, column=1, sticky="w", **pad)
        crop = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="crop each panel to its drawn outline (2 µm margin)",
                        variable=crop).grid(row=5, column=1, sticky="w", **pad)
        msg = ttk.Label(f, text="Panels, a contact sheet (PDF/PNG) grouped by condition and "
                                "panels_settings.txt (display range etc. for the legend) go in "
                                "figure_panels/ inside the results folder.", foreground="#555",
                        wraplength=520)
        msg.grid(row=6, column=0, columnspan=3, sticky="w", **pad)
        bar = ttk.Frame(f)
        bar.grid(row=7, column=0, columnspan=3, sticky="ew", **pad)
        btn = ttk.Button(bar, text="Make panels")
        btn.pack(side="left")
        pb = ttk.Progressbar(bar, length=260)
        pb.pack(side="left", padx=10)

        def go():
            d = dvar.get().strip()
            try:
                z = int(zvar.get()) if zvar.get().strip() else None
                disp = None if auto.get() else (float(lo.get()), float(hi.get()))
                sbar = float(sbv.get() or 0)
            except ValueError:
                messagebox.showerror(TITLE, "slice, min, max and scale bar must be numbers",
                                     parent=win)
                return
            hw = {"maximum projection": "max", "sum projection": "sum", "one slice": "slice"}[how.get()]
            self.settings.update(last_panels_dir=d, panel_colour=col.get(), panel_scale_um=sbar)
            save_settings(self.settings)
            btn.state(["disabled"])

            def prog(k, n, name):
                win.after(0, lambda: pb.config(maximum=max(n, 1), value=k))

            def work():
                from wormendosome.figures import make_panels
                try:
                    r = make_panels(d, hw, z, col.get(), disp, scale_bar_um=sbar,
                                    crop_to_outline=crop.get(), progress=prog)
                    text = (f"{r['n']} panels in {r['folder']} (display range "
                            f"{r['range'][0]:.4g}-{r['range'][1]:.4g} for all)")
                    self.say(text)
                    win.after(0, lambda: msg.config(text=text, foreground="#060"))
                    self._open_folder(r["folder"])
                except Exception as exc:
                    win.after(0, lambda m=str(exc): messagebox.showerror(TITLE, m, parent=win))
                finally:
                    win.after(0, lambda: btn.state(["!disabled"]))
            threading.Thread(target=work, daemon=True).start()
        btn.config(command=go)

    def _open_folder(self, path):
        import subprocess
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif sys.platform.startswith("win"):
                os.startfile(path)
        except Exception:
            pass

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
        # only this run's own table: adding the folder would also pull in every
        # per_animal.csv in its subfolders (e.g. older runs of other apps)
        csv_path = os.path.join(self.last_out, "per_animal.csv") if self.last_out else ""
        open_window(self.root, [csv_path] if csv_path and os.path.exists(csv_path) else [])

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


def _qt_context():
    import types
    return types.SimpleNamespace(TITLE=TITLE, APP_NAME=APP_NAME, load_settings=load_settings,
                                 save_settings=save_settings, make_session_psf=make_session_psf,
                                 TIPS=TIPS)


def main_gui() -> int:
    """The Qt windows; the older Tk windows if Qt is missing or with --tk."""
    if "--tk" not in sys.argv and not os.environ.get("WORMENDOSOME_TK"):
        try:
            from wormendosome.qtui.main_window import run_qt
        except Exception as exc:                    # no PySide6: fall back to Tk
            print(f"Qt windows unavailable ({exc}); using the Tk windows")
        else:
            return run_qt(_qt_context())
    return main_gui_tk()


def main_gui_tk() -> int:
    import tkinter as tk
    root = tk.Tk()
    root.title(TITLE)
    # something on screen at once; the window itself is built next
    splash = tk.Label(root, text=f"{TITLE}\n\nstarting...", font=("", 14), padx=60, pady=40)
    splash.pack()
    root.update()
    try:
        splash.destroy()
        App(root)
    except Exception:
        import traceback as _tb
        tk.Label(root, text="could not start:\n" + _tb.format_exc(), justify="left").pack()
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

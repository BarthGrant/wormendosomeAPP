"""Per-image analysis: read a MetaMorph z-stack, deconvolve it, project it, and
measure puncta inside a hand-drawn tissue outline.

``prepare_unit`` does everything up to segmentation (reading, deconvolution,
projection); ``finish_image`` measures with the outline and thresholds chosen in the
review window (or re-used from an earlier run).
"""

from __future__ import annotations

import datetime as _dt
import os
import time
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

import numpy as np
import tifffile
from scipy import ndimage as ndi

from . import __version__, APP_NAME
from . import deconv as D
from .core import measure_puncta, remove_small, roi_robust_stats, segment_puncta, subtract_background
from .metamorph import Unit, pick_channel
from .shape import shape_factors, stability_scan


from .params import Params  # noqa: E402  (re-exported)


def safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name).strip("_")


# --------------------------------------------------------------------------- #
# PSFs for a run

class PSFProvider:
    """Hands out the PSF for each stack, according to ``params.psf_mode``, and keeps
    a record of what was used."""

    def __init__(self, params: Params, on_warning=None):
        self.p = params
        self.warn = on_warning or (lambda m: None)
        self.session = None
        self._cache = {}
        if params.deconvolve and params.psf_mode == "session":
            if not params.psf_file:
                raise ValueError("a session PSF was chosen but no PSF file was given; make "
                                 "one with 'Make session PSF...' or choose another PSF")
            self.session = D.load_psf(params.psf_file)
            o = self.session.optics
            diffs = [f"{k} {getattr(o, k)} vs settings {getattr(params, k)}"
                     for k in ("na", "em_nm", "n_immersion", "crosstalk")
                     if abs(float(getattr(o, k)) - float(getattr(params, k))) > 1e-6]
            if diffs:
                self.warn(f"session PSF {os.path.basename(params.psf_file)} was made with "
                          f"other optics settings ({'; '.join(diffs)}); the PSF file is used")

    def describe(self) -> str:
        if not self.p.deconvolve:
            return "no deconvolution"
        if self.p.psf_mode == "session":
            return f"session PSF {os.path.basename(self.p.psf_file)} ({self.session.describe()})"
        if self.p.psf_mode == "theoretical":
            return "theoretical PSF from the optics settings"
        return "blind: PSF estimated from each stack's own puncta"

    def get(self, data: np.ndarray, pixel_um: float, z_step_um: float, label: str) -> dict:
        optics = self.p.optics(pixel_um, z_step_um)
        nz = data.shape[0]
        nz_max = max(2 * nz - 1, 7) if nz > 1 else 1
        if self.p.psf_mode == "session":
            psf = D.resample_psf(self.session.psf, self.session.optics, pixel_um, z_step_um)
            if nz == 1:
                psf = psf[[psf.shape[0] // 2]]
            elif psf.shape[0] > nz_max:
                c = psf.shape[0] // 2
                h = nz_max // 2
                psf = psf[c - h:c + h + 1]
            return {"psf": psf / psf.sum(), "source": f"session PSF {os.path.basename(self.p.psf_file)}",
                    "sa_waves": float("nan"), "optics": self.session.optics}
        if self.p.psf_mode == "blind" and nz >= 7:
            try:
                r = D.estimate_psf_from_stack(data, optics)
                for n in r["notes"]:
                    self.warn(f"{label}: {n}")
                src = (f"blind ({r['n_puncta']} puncta)" if r.get("reliable", True)
                       else "theoretical (blind estimate unreliable)")
                return {"psf": r["psf"], "source": src,
                        "sa_waves": r["sa_waves"], "optics": optics}
            except ValueError as exc:
                self.warn(f"{label}: blind PSF estimate failed ({exc}); the theoretical PSF "
                          f"was used")
        elif self.p.psf_mode == "blind":
            self.warn(f"{label}: a blind PSF estimate needs a z-stack of at least 7 slices; "
                      f"the theoretical PSF was used")
        key = (round(pixel_um, 5), round(z_step_um, 5), nz_max)
        if key not in self._cache:
            shape = D._psf_shape(optics, nz_max=nz_max) if nz > 1 else (1,) + D._psf_shape(optics)[1:]
            if nz > 1:
                self._cache[key] = D.theoretical_psf(optics, shape)
            else:
                full = D.theoretical_psf(optics, D._psf_shape(optics))
                self._cache[key] = (full[[full.shape[0] // 2]] / full[full.shape[0] // 2].sum())
        return {"psf": self._cache[key], "source": "theoretical", "sa_waves": 0.0,
                "optics": optics}


# --------------------------------------------------------------------------- #

def _choose_channels(unit: Unit, params: Params) -> "tuple[str, str | None]":
    names = unit.channel_names()
    dapi = pick_channel(names, params.dapi_channel) if params.dapi_channel else None
    if params.dapi_channel and dapi is None:
        raise ValueError(f"no channel named like '{params.dapi_channel}' (channels: "
                         f"{', '.join(names)}); pair the DAPI stack as name_w2DAPI, or "
                         f"clear the DAPI channel setting")
    if params.signal_channel:
        sig = pick_channel(names, params.signal_channel)
        if sig is None:
            raise ValueError(f"no channel named like '{params.signal_channel}' (channels: "
                             f"{', '.join(names)})")
    else:
        rest = [n for n in names if n != dapi]
        if not rest:
            raise ValueError("the only channel is the DAPI channel")
        if len(rest) > 1:
            raise ValueError(f"several channels ({', '.join(rest)}); say which to analyse "
                             f"under 'signal channel'")
        sig = rest[0]
    return sig, dapi


def _calibration(stack, params: Params, label: str, warn) -> "tuple[float, float]":
    px, dz = stack.pixel_size_um, stack.z_step_um
    if px is None:
        if not params.pixel_size_um:
            raise ValueError("the pixel size is not recorded in the file; enter it under "
                             "Calibration (µm per pixel in the sample)")
        px = params.pixel_size_um
    elif params.pixel_size_um and abs(px - params.pixel_size_um) > 0.01 * px:
        warn(f"{label}: the file records {px:.4g} µm pixels; the calibration setting "
             f"({params.pixel_size_um:g}) is only used for files that do not record it")
    if stack.n_z > 1 and dz is None and params.deconvolve:   # only 3-D deconvolution needs it
        if not params.z_step_um:
            raise ValueError("the z step is not recorded in the file; enter it under "
                             "Calibration")
        dz = params.z_step_um
    return float(px), float(dz or params.z_step_um or 0.2)


# --------------------------------------------------------------------------- #
# saved deconvolutions

DECON_CACHE_VERSION = 1      # raise when the deconvolution itself changes
DECON_DIR = "deconvolved"            # in the results folder
EARLIER_DIR = "earlier_settings"     # inside DECON_DIR


def _file_fingerprint(path: str) -> str:
    """Name, size and a hash of the first and last MB: the same stack is recognised
    after it is moved or copied, and a changed one is not."""
    import hashlib
    size = os.path.getsize(path)
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read(1 << 20))
        if size > (2 << 20):
            fh.seek(-(1 << 20), os.SEEK_END)
            h.update(fh.read(1 << 20))
    return f"{os.path.basename(path)}|{size}|{h.hexdigest()}"


def decon_cache_key(stack_path: str, params: Params, px: float, dz: float,
                    member: str = "") -> str:
    """Everything the deconvolution depends on.  The GPU / CPU choice is left out:
    both give the same result (they are checked to agree before a GPU is used)."""
    import hashlib
    import json
    psf_id = ""
    if params.psf_mode == "session" and params.psf_file:
        psf_id = _file_fingerprint(params.psf_file)
    k = dict(v=DECON_CACHE_VERSION, stack=_file_fingerprint(stack_path) + (f"|{member}" if member else ""),
             px=round(float(px), 6), dz=round(float(dz or 0), 6),
             psf_mode=params.psf_mode, psf=psf_id, na=params.na,
             n_immersion=params.n_immersion, em_nm=params.em_nm, ex_nm=params.ex_nm,
             modality=params.modality, pinhole_um=params.pinhole_um,
             magnification=params.magnification, crosstalk=params.crosstalk,
             iterations=int(params.decon_iterations), noise=params.noise)
    return hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:20]


def decon_settings_text(params: Params, info: dict) -> dict:
    """Human-readable record of how a deconvolved stack was made (written next to it)."""
    return {"PSF": info.get("source", ""),
            "PSF file": os.path.basename(params.psf_file) if params.psf_mode == "session" else "",
            "iterations": int(params.decon_iterations), "noise": params.noise,
            "optics": (f"NA {params.na}, n {params.n_immersion}, ex {params.ex_nm:g} nm, "
                       f"em {params.em_nm:g} nm, {params.modality}, pinholes "
                       f"{params.pinhole_um:g} um at {params.magnification:g}x, pinhole "
                       f"leak {params.crosstalk:g}")}


def _stack_paths(folder: str, stem: str, key: "str | None" = None):
    base = os.path.join(folder, f"{stem}_deconvolved" + (f"_{key[:10]}" if key else ""))
    return base + ".tif", base + ".json"


def _read_json(path):
    import json
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def _move_pair(src: tuple, dst: tuple):
    os.makedirs(os.path.dirname(dst[0]), exist_ok=True)
    for a, b in zip(src, dst):
        if os.path.exists(a):
            os.replace(a, b)


def load_saved_deconvolution(folder: str, stem: str, key: str, shape):
    """The saved deconvolution of this stack with these settings, or None.  The one
    made with the latest settings is in ``folder``; ones made with other settings are
    in ``folder/earlier_settings``.  A match found there is moved back to ``folder``
    (and the one it replaces moved out), so ``folder`` always holds the stacks used by
    the latest run."""
    import tifffile as _tf
    main = _stack_paths(folder, stem)
    meta = _read_json(main[1])
    if not (meta and meta.get("key") == key and os.path.exists(main[0])):
        old = _stack_paths(os.path.join(folder, EARLIER_DIR), stem, key)
        old_meta = _read_json(old[1])
        if not (old_meta and old_meta.get("key") == key and os.path.exists(old[0])):
            return None
        if meta and meta.get("key"):
            _move_pair(main, _stack_paths(os.path.join(folder, EARLIER_DIR), stem, meta["key"]))
        _move_pair(old, main)
        meta = old_meta
    try:
        arr = _tf.imread(main[0])
    except Exception:
        return None
    arr = np.asarray(arr, np.float32).reshape(arr.shape[-3:] if arr.ndim >= 3 else arr.shape)
    if arr.shape != tuple(shape):
        return None
    return arr, meta, main[0]


def save_deconvolution(folder: str, stem: str, key: str, decon: np.ndarray, info: dict,
                       params: Params, px_um: float, dz_um: float, source_file: str) -> str:
    """Write a deconvolved stack as a calibrated 32-bit TIFF (opens in FIJI with its
    pixel size and z step), with a .json saying how it was made."""
    import json
    os.makedirs(folder, exist_ok=True)
    main = _stack_paths(folder, stem)
    meta = _read_json(main[1])
    if meta and meta.get("key") and meta.get("key") != key:     # keep the earlier one
        _move_pair(main, _stack_paths(os.path.join(folder, EARLIER_DIR), stem, meta["key"]))
    tmp = main[0][:-4] + ".part.tif"            # written whole, then renamed, so a
    _imwrite(tmp, decon, px_um, dz_um)          # stopped run leaves no half file
    os.replace(tmp, main[0])
    rec = {"key": key, "made": time.strftime("%Y-%m-%d %H:%M"),
           "from": source_file, "pixel_um": px_um, "z_step_um": dz_um,
           "computed on": info.get("device") or "CPU",
           **decon_settings_text(params, info),
           "sa_waves": info.get("sa_waves"), "fwhm": info.get("fwhm", {}),
           "source": info.get("source", ""), "app": f"{APP_NAME} {__version__}"}
    with open(main[1] + ".part", "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    os.replace(main[1] + ".part", main[1])
    return main[0]


def unit_stem(unit: Unit, with_folder: bool = False) -> str:
    """File-name stem for a unit's outputs; ``with_folder`` prefixes the folder name,
    used when two units in a run share a name."""
    lab = unit.label.replace(".nd", "")
    if with_folder:
        lab = os.path.basename(os.path.dirname(os.path.abspath(unit.source))) + "_" + lab
    return safe_name(lab)


def prepare_unit(unit: Unit, params: Params, psfs: PSFProvider, on_warning=None,
                 progress=None, decon_dir: "str | None" = None, stem: "str | None" = None) -> list:
    """Read, deconvolve and project one unit.  Returns a list of 'prep' dicts: one,
    or one per slice when ``z_projection`` is 'each'."""
    label = unit.label
    warn = on_warning or (lambda m: None)
    sig_name, dapi_name = _choose_channels(unit, params)
    st = unit.channels[sig_name]
    for n in st.notes:
        warn(f"{label}: {n}")
    px, dz = _calibration(st, params, label, warn)
    data = st.load().astype(np.float32)
    bits = st.bit_depth or (16 if data.dtype == np.uint16 else None)
    raw = np.asarray(st.data)
    top = (2 ** int(bits) - 1) if (bits and np.issubdtype(raw.dtype, np.integer)) else None
    sat = int((raw >= top).any(axis=0).sum()) if top else -1
    bg = D.estimate_background(data)
    info = {"source": "none", "sa_waves": float("nan"), "fwhm": {}}
    saved, key, stack_file = None, None, ""
    stem = stem or unit_stem(unit)
    if params.deconvolve and decon_dir:
        try:
            key = decon_cache_key(st.path, params, px, dz, getattr(st, "member", ""))
            if params.reuse_deconvolutions:
                saved = load_saved_deconvolution(decon_dir, stem, key, data.shape)
        except OSError:
            key = None
    if saved is not None:
        decon, inf, stack_file = saved
        info = {"source": inf.get("source", ""), "sa_waves": float(inf.get("sa_waves") or float("nan")),
                "fwhm": inf.get("fwhm", {}) or {}, "cached": True,
                "device": f"saved {inf.get('made', '')} ({inf.get('computed on') or 'CPU'})"}
    elif params.deconvolve:
        pr = psfs.get(data, px, dz, label)
        psf = pr["psf"]
        D.GPU_MODE = params.gpu
        decon = D.richardson_lucy_tiled(data, psf, n_iter=params.decon_iterations,
                                        background=bg, noise=params.noise,
                                        progress=progress)
        f = D.psf_fwhm(psf if psf.shape[0] > 1 else np.repeat(psf, 3, axis=0), px, dz or 1.0)
        info = {"source": pr["source"], "sa_waves": pr["sa_waves"], "fwhm": f, "psf": psf,
                "device": D.LAST_DEVICE}
        if decon_dir and key:
            try:
                stack_file = save_deconvolution(decon_dir, stem, key, decon, info, params,
                                                px, dz, st.path)
            except OSError as exc:
                warn(f"{label}: could not save the deconvolved stack ({exc})")
    else:
        decon = np.maximum(data - bg, 0)
    raw_proj = np.maximum(data.max(axis=0) - bg, 0)
    try:
        from .checks import stack_qc
        qc = stack_qc(data, raw, top, px, decon if params.deconvolve else None)
    except Exception as exc:                  # a check must never stop the analysis
        qc = [(f"quality check failed ({exc})", "warn")]
    for t, sev in qc:
        if sev == "bad":
            warn(f"{label}: {t}")

    dapi_proj = None
    if dapi_name:
        ds = unit.channels[dapi_name]
        dd = ds.load().astype(np.float32)
        if dd.shape[-2:] != data.shape[-2:]:
            raise ValueError(f"the DAPI stack is {dd.shape[-2:]} pixels, the signal "
                             f"stack {data.shape[-2:]}")
        dapi_proj = ndi.gaussian_filter(np.maximum(dd.max(axis=0) - D.estimate_background(dd), 0), 1.0)

    acq = SimpleNamespace(pixel_size_nm=px * 1000.0, z_step_um=dz, n_z=data.shape[0],
                          bands=[], bit_depth=[bits] if bits else [])
    one_slice = params.z_projection == "slice"
    if one_slice:
        from .checks import sharpest_slice
        z0 = sharpest_slice(data)
        planes = [(decon[z0], label, z0)]
    elif params.z_projection == "each" and data.shape[0] > 1:
        planes = [(decon[z], f"{label} [z{z + 1}]", z) for z in range(data.shape[0])]
    elif params.z_projection == "sum":
        planes = [(decon.sum(axis=0), label, None)]
    else:
        planes = [(decon.max(axis=0), label, None)]
    preps = []
    for img, lab, z in planes:
        img = np.asarray(img, np.float32)
        seg = subtract_background(img, params.background_radius_um, acq.pixel_size_nm)
        whole = np.ones(img.shape, bool)
        med, sig = roi_robust_stats(seg, whole)
        left = dapi_proj if dapi_proj is not None else raw_proj
        prep = {"path": unit.source, "label": lab, "acq": acq,
                "check": {"warnings": [], "refuse": False},
                "gfp": img, "gfp_seg": seg, "autofluor": left, "roi_smoothed": left,
                "roi_auto": whole, "roi_threshold_auto": float("nan"),
                "puncta_threshold_auto": float(med + params.puncta_k_sigma * sig),
                "residual": None, "raw_max": float(data.max()), "saturated_px": sat,
                "n_spikes": 0, "draw_only": True, "signal_name": sig_name,
                "left_title": (f"{dapi_name} (gut granules)" if dapi_proj is not None
                               else f"{sig_name} before deconvolution"),
                "dapi": dapi_proj, "raw_proj": raw_proj if z is None else np.maximum(data[z] - bg, 0),
                "background": bg, "decon": info, "z": z, "n_z": data.shape[0],
                "decon_stack": None, "decon_stack_file": stack_file if (one_slice or z in (None, 0)) else "",
                "stem": safe_name(stem + lab[len(label):]) if lab != label else stem,
                "channel": sig_name, "dapi_channel": dapi_name or "", "qc": qc}
        if one_slice:
            prep["sharpest_z"] = z
            prep["slice_fn"] = _slice_reader(decon if params.deconvolve else None,
                                             stack_file if params.deconvolve else "", data, bg)
        if dapi_proj is not None:
            prep["exclude_fn"] = (lambda roi, _d=dapi_proj: granule_mask(_d, roi, params, acq.pixel_size_nm))
        preps.append(prep)
    return preps


def _slice_reader(decon, stack_file, data, bg):
    """A function z -> (deconvolved slice, slice before deconvolution) for choosing the
    slice in the review window.  A deconvolved stack saved to disk is read a slice at a
    time instead of being kept in memory."""
    keep = None if stack_file else decon
    raw = data

    def read(z):
        if not stack_file and keep is None:          # not deconvolved
            d = np.maximum(raw[z] - bg, 0)
        elif keep is not None:
            d = keep[z]
        else:
            import tifffile as _tf
            try:
                d = _tf.imread(stack_file, key=int(z))
            except Exception:
                d = _tf.imread(stack_file)[int(z)]
        return np.asarray(d, np.float32), np.maximum(raw[z] - bg, 0)
    return read


def set_slice(prep: dict, z: int, params: Params) -> None:
    """Make a prepared image (measured on one slice) use slice ``z`` instead: the image
    shown, measured and saved, and its automatic puncta threshold."""
    fn = prep.get("slice_fn")
    if fn is None:
        raise ValueError("this image is not measured on a single slice")
    z = int(min(max(z, 0), prep["n_z"] - 1))
    img, raw = fn(z)
    seg = subtract_background(img, params.background_radius_um, prep["acq"].pixel_size_nm)
    med, sig = roi_robust_stats(seg, np.ones(seg.shape, bool))
    prep.update(gfp=img, gfp_seg=seg, raw_proj=raw, z=z,
                puncta_threshold_auto=float(med + params.puncta_k_sigma * sig))
    if prep.get("dapi") is None:
        prep["autofluor"] = prep["roi_smoothed"] = raw


def granule_mask(dapi: np.ndarray, roi: np.ndarray, params: Params, pixel_size_nm: float) -> np.ndarray:
    """Autofluorescent gut granules in the DAPI channel: Otsu's threshold of the DAPI
    signal inside the outline (granules against tissue), never below median + k·SD
    (so tissue without granules loses nothing), cleaned of specks and dilated a
    little."""
    if dapi is None or not roi.any():
        return np.zeros(roi.shape, bool)
    from skimage.filters import threshold_otsu
    med, sig = roi_robust_stats(dapi, roi)
    v = dapi[roi]
    try:
        t_otsu = float(threshold_otsu(v)) if np.ptp(v) > 0 else float("inf")
    except ValueError:
        t_otsu = float("inf")
    thr = max(t_otsu, med + params.granule_k_sigma * sig)
    m = (dapi > thr) & roi
    px_um2 = (pixel_size_nm / 1000.0) ** 2
    m = remove_small(m, max(int(params.granule_min_area_um2 / px_um2), 1))
    r = params.granule_dilate_um / (pixel_size_nm / 1000.0)
    if r >= 0.5:
        m = ndi.binary_dilation(m, structure=_disk(int(round(r))))
    return m & roi


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def finish_image(prep: dict, params: Params, roi_threshold=None,
                 puncta_threshold: "float | None" = None, mode: "str | None" = None,
                 roi_mask: "np.ndarray | None" = None,
                 puncta_upper: "float | None" = None, classifier=None,
                 prob_cut: "float | None" = None) -> dict:
    """Measure a prepared image inside its hand-drawn outline."""
    if roi_mask is None:
        raise ValueError("no outline was drawn for this image")
    acq = prep["acq"]
    img = prep["gfp"]
    seg = prep.get("gfp_seg", img)
    outline = np.asarray(roi_mask, bool)
    if outline.shape != img.shape:
        raise ValueError(f"the drawn outline is {outline.shape}, the image {img.shape}")
    gran = (granule_mask(prep["dapi"], outline, params, acq.pixel_size_nm)
            if prep.get("dapi") is not None else np.zeros(img.shape, bool))
    roi = outline & ~gran
    manual = puncta_threshold is not None or puncta_upper is not None or classifier is not None
    med, sig = roi_robust_stats(seg, roi)
    if puncta_threshold is None:
        k_eff = params.puncta_k_sigma
        p_thr = med + k_eff * sig if roi.any() else None
    else:
        p_thr = float(puncta_threshold)
        k_eff = (p_thr - med) / sig if sig and sig > 0 else float("nan")
    px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
    if classifier is not None:
        cut = classifier.cutoff if prob_cut is None else float(prob_cut)
        lbl = classifier.segment(seg, roi, acq.pixel_size_nm, cut,
                                 min_area_um2=params.puncta_min_area_um2,
                                 smooth_px=params.puncta_smooth_px)
        puncta_thr, puncta_upper, k_eff = float("nan"), None, float("nan")
    else:
        cut = float("nan")
        # objects are found in the whole outline (threshold from the granule-free part);
        # any object touching a granule is part of that granule and is dropped below, so
        # a granule cannot leave rims or fragments behind
        lbl, puncta_thr = segment_puncta(seg, outline if gran.any() else roi, acq.pixel_size_nm,
                                         k_sigma=params.puncta_k_sigma,
                                         min_area_um2=params.puncta_min_area_um2,
                                         smooth_px=params.puncta_smooth_px,
                                         threshold=p_thr, upper=puncta_upper)
    n_granule_objects = 0
    if gran.any() and lbl.max():
        touching = np.unique(lbl[ndi.binary_dilation(gran) & (lbl > 0)])
        n_granule_objects = int(touching.size)
        if touching.size:
            lbl = lbl.copy()
            lbl[np.isin(lbl, touching)] = 0
            from skimage.segmentation import relabel_sequential   # keeps watershed splits
            lbl = relabel_sequential(lbl)[0].astype(np.int32)
    pm = measure_puncta(lbl, img, acq.pixel_size_nm)
    s_in = img[roi]
    outside = ~outline
    punct_sum = float(img[(lbl > 0) & roi].sum())
    dec = prep.get("decon", {})
    fw = dec.get("fwhm", {}) or {}
    row = {
        "file": prep["label"], "path": prep["path"], "channel": prep.get("channel", ""),
        "signal_mean_in": float(s_in.mean()) if s_in.size else float("nan"),
        "signal_integrated_in": float(s_in.sum()),
        "signal_p95_in": float(np.percentile(s_in, 95)) if s_in.size else float("nan"),
        "signal_mean_out": float(img[outside].mean()) if outside.any() else float("nan"),
        "signal_mean_in_incl_granules": float(img[outline].mean()) if outline.any() else float("nan"),
        "roi_area_um2": float(outline.sum() * px_um2),
        "roi_area_fraction": float(outline.mean()),
        "granule_area_fraction": (float(gran.sum() / outline.sum()) if prep.get("dapi") is not None
                                  and outline.any() else float("nan")),
        "granule_objects_dropped": n_granule_objects if prep.get("dapi") is not None else float("nan"),
        "n_puncta": int(lbl.max()),
        "puncta_per_100um2": float(lbl.max() / (roi.sum() * px_um2) * 100) if roi.any() else float("nan"),
        "puncta_area_um2_median": float(np.median(pm["area_um2"])) if pm["area_um2"].size else float("nan"),
        "puncta_intensity_median": float(np.median(pm["mean_intensity"])) if pm["mean_intensity"].size else float("nan"),
        "punctate_fraction_of_signal": float(punct_sum / s_in.sum()) if s_in.sum() > 0 else float("nan"),
        "puncta_threshold": float(puncta_thr),
        "puncta_threshold_upper": float(puncta_upper) if puncta_upper is not None else float("nan"),
        "threshold_mode": (mode or "manual") if manual else "auto",
        "puncta_method": "classifier" if classifier is not None else "threshold",
        "classifier_cutoff": cut,
        "background_radius_um": float(params.background_radius_um),
        "outline_mode": "drawn",
        "roi_threshold": float("nan"), "roi_threshold_auto": float("nan"),
        "puncta_threshold_auto": float(med + params.puncta_k_sigma * sig) if roi.any() else float("nan"),
        "puncta_k_sigma_effective": float(k_eff),
        # acquisition / deconvolution
        "pixel_size_nm": acq.pixel_size_nm,
        "z_step_um": float(acq.z_step_um),
        "n_z": int(prep.get("n_z", 1)),
        "z_projection": params.z_projection if prep.get("z") is None else f"slice {prep['z'] + 1}",
        "camera_background": float(prep.get("background", float("nan"))),
        "raw_max": prep["raw_max"], "raw_saturated_px": prep["saturated_px"],
        "deconvolution": dec.get("source", "none") if params.deconvolve else "none",
        "decon_iterations": int(params.decon_iterations) if params.deconvolve else 0,
        "decon_noise": params.noise if params.deconvolve else "",
        "decon_device": dec.get("device", "") if params.deconvolve else "",
        "psf_sa_waves": float(dec.get("sa_waves", float("nan"))),
        "psf_fwhm_lateral_nm": float(fw.get("lateral_um", float("nan"))) * 1000.0,
        "psf_fwhm_axial_nm": float(fw.get("axial_um", float("nan"))) * 1000.0,
        "dapi_channel": prep.get("dapi_channel", ""),
        "qc_flags": "; ".join(t for t, _ in prep.get("qc", [])),
        "qc_bad": "; ".join(t for t, v in prep.get("qc", []) if v == "bad"),
        "qc_n_bad": sum(1 for _, v in prep.get("qc", []) if v == "bad"),
        "qc_n_warn": sum(1 for _, v in prep.get("qc", []) if v == "warn"),
    }
    if params.shape_factors:
        sf = shape_factors(seg, roi, acq.pixel_size_nm,
                           k_sigma=k_eff if np.isfinite(k_eff) else params.puncta_k_sigma,
                           min_area_um2=params.puncta_min_area_um2,
                           smooth_px=params.puncta_smooth_px,
                           mask=lbl > 0)   # the same objects as the puncta measurements
        row.update({f"shape_{k}": v for k, v in sf.items()})
        if params.shape_stability and classifier is None:
            kc = k_eff if (puncta_threshold is not None and np.isfinite(k_eff)) else 2.5
            ss = stability_scan(seg, roi, acq.pixel_size_nm,
                                k_values=tuple(max(kc + d, 0.1) for d in (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)),
                                min_area_um2=params.puncta_min_area_um2,
                                smooth_px=params.puncta_smooth_px)
            for m in ("tubule_length_per_area", "mean_branch_length_um", "junctions_per_um",
                      "tubularity_index"):
                row[f"shape_{m}_cv"] = ss[m]["cv"]
    return {"row": row, "gfp": img, "roi": outline, "granules": gran, "labels": lbl,
            "acq": acq, "per_object": pm, "prep": prep}


# --------------------------------------------------------------------------- #
# outputs

def _imwrite(path, arr, px_um, z_um=None):
    px_per_cm = 1e4 / px_um
    md = {"unit": "um", "axes": "ZYX" if arr.ndim == 3 else "YX"}
    if z_um and arr.ndim == 3:
        md["spacing"] = z_um
    tifffile.imwrite(path, arr.astype(np.float32), imagej=True,
                     resolution=(px_per_cm / 1e4, px_per_cm / 1e4), metadata=md)


def save_outputs(result: dict, outdir: str, stem: str, params: Params) -> list:
    os.makedirs(outdir, exist_ok=True)
    written = []
    prep = result["prep"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    if params.save_tifs:
        p = os.path.join(outdir, f"{stem}_deconvolved_projection.tif" if params.deconvolve
                         else f"{stem}_projection.tif")
        _imwrite(p, result["gfp"], px_um)
        written.append(p)
    if prep.get("decon_stack_file"):
        written.append(prep["decon_stack_file"])
    if params.save_qc:
        written.append(_qc_panel(result, outdir, stem, params))
        try:
            written.append(_outline_thumb(result, outdir, stem))
        except Exception:
            pass
    return written


def _outline_thumb(result: dict, outdir: str, stem: str, margin_um: float = 3.0) -> str:
    """A close-up of the outlined cell (outline green, puncta magenta) for the report."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    img, roi, lbl = result["gfp"], result["roi"], result["labels"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    ys, xs = np.nonzero(roi)
    if not ys.size:
        ys, xs = np.array([0, img.shape[0] - 1]), np.array([0, img.shape[1] - 1])
    m = int(margin_um / px_um)
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, img.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, img.shape[1])
    h, w = y1 - y0, x1 - x0
    side = max(h, w)                                      # square, so cards line up
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, y1 = max(cy - side // 2, 0), min(cy - side // 2 + side, img.shape[0])
    x0, x1 = max(cx - side // 2, 0), min(cx - side // 2 + side, img.shape[1])
    crop = img[y0:y1, x0:x1]
    inside = crop[roi[y0:y1, x0:x1]]
    lo = float(np.percentile(crop, 1))
    hi = float(np.percentile(inside if inside.size else crop, 99.8))
    fig = Figure(figsize=(3.2, 3.2 * (y1 - y0) / max(x1 - x0, 1)), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, interpolation="nearest")
    ax.contour(roi[y0:y1, x0:x1], [0.5], colors=["#3ddc84"], linewidths=1.2)
    if lbl is not None and lbl[y0:y1, x0:x1].any():
        ax.contour(lbl[y0:y1, x0:x1] > 0, [0.5], colors=["#ff4fd8"], linewidths=0.6)
    bar = 5.0 if (x1 - x0) * px_um > 12 else 2.0
    bx = (x1 - x0) * 0.06
    ax.plot([bx, bx + bar / px_um], [(y1 - y0) * 0.93] * 2, color="white", lw=2.5)
    ax.text(bx, (y1 - y0) * 0.89, f"{bar:g} µm", color="white", fontsize=8)
    ax.set_axis_off()
    p = os.path.join(outdir, f"{stem}_outline.png")
    fig.savefig(p)
    return p


def _qc_panel(result: dict, outdir: str, stem: str, params: Params) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prep = result["prep"]
    img, roi, lbl = result["gfp"], result["roi"], result["labels"]
    raw = prep["raw_proj"]
    psf = prep.get("decon", {}).get("psf")
    n = 4 if psf is not None and psf.shape[0] > 1 else 3
    fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.8),
                            gridspec_kw={"width_ratios": [1, 1, 1, 0.45][:n]})
    hi = lambda im: max(float(np.percentile(im[roi] if roi.any() else im, 99.7)), 1e-6)
    axs[0].imshow(raw, cmap="gray", vmin=0, vmax=hi(raw))
    axs[0].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.0)
    axs[0].set_title(f"{prep.get('channel', '')} before deconvolution", fontsize=9, loc="left")
    axs[1].imshow(img, cmap="gray", vmin=0, vmax=hi(img))
    axs[1].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.0)
    if lbl.max():
        axs[1].contour(lbl > 0, levels=[0.5], colors="#d6336c", linewidths=0.6)
    r = result["row"]
    axs[1].set_title(("deconvolved" if params.deconvolve else "background-subtracted")
                     + f", puncta outlined\n{r['n_puncta']} puncta, "
                     f"{r['puncta_per_100um2']:.1f} per 100 µm²", fontsize=9, loc="left")
    if prep.get("dapi") is not None:
        d = prep["dapi"]
        axs[2].imshow(d, cmap="Blues_r", vmin=0, vmax=hi(d))
        if result["granules"].any():
            axs[2].contour(result["granules"], levels=[0.5], colors="#f59f00", linewidths=0.6)
        axs[2].set_title(f"{prep.get('dapi_channel', 'DAPI')}: granules excluded "
                         f"({r['granule_area_fraction'] * 100:.1f}% of outline)", fontsize=9, loc="left")
    else:
        crop = img * roi
        axs[2].imshow(crop, cmap="magma", vmin=0, vmax=hi(img))
        axs[2].set_title("measured region", fontsize=9, loc="left")
    if n == 4:
        c = psf.shape[1] // 2
        xz = psf[:, c, :]
        dz = result["acq"].z_step_um
        axs[3].imshow(xz ** 0.5, cmap="gray", aspect=dz / (result["acq"].pixel_size_nm / 1000.0))
        f = prep["decon"]["fwhm"]
        axs[3].set_title(f"PSF (x-z, √)\n{prep['decon']['source']}\nFWHM "
                         f"{f.get('lateral_um', float('nan')) * 1000:.0f} / "
                         f"{f.get('axial_um', float('nan')) * 1000:.0f} nm", fontsize=8, loc="left")
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    px_um = result["acq"].pixel_size_nm / 1000.0
    h, w = img.shape
    bar = 10.0 if w * px_um > 40 else 2.0
    axs[0].plot([0.03 * w, 0.03 * w + bar / px_um], [0.95 * h, 0.95 * h], lw=3, color="w")
    axs[0].text(0.03 * w, 0.92 * h, f"{bar:g} µm", color="w", fontsize=8)
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout()
    p = os.path.join(outdir, f"{stem}_QC.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def write_run_settings(path: str, params: Params, psf_desc: str, units: list,
                       conditions: dict, warnings_seen: list, thresholds_used: list):
    with open(path, "w") as fh:
        fh.write(f"{APP_NAME} version {__version__}\n")
        fh.write(f"run finished     {_dt.datetime.now().isoformat(timespec='seconds')}\n\n")
        fh.write("DECONVOLUTION\n")
        fh.write(f"  {psf_desc}\n")
        if params.deconvolve:
            fh.write(f"  Richardson-Lucy (accelerated), {params.decon_iterations} iterations, "
                     f"noise regularisation '{params.noise}'; camera background removed\n")
            fh.write(f"  computed on: {D.LAST_DEVICE or 'CPU'}\n")
        fh.write("\nPARAMETERS\n")
        for k, v in params.to_dict().items():
            fh.write(f"  {k:28s} {v}\n")
        fh.write("\nIMAGES\n")
        for u in units:
            fh.write(f"  {u.label}  [{conditions.get(u.source, '')}]  channels: "
                     + ", ".join(f"{n} ({os.path.basename(s.path)})" for n, s in u.channels.items())
                     + "\n")
        fh.write("\nOUTLINES AND THRESHOLDS (see thresholds.csv)\n")
        for t in thresholds_used:
            fh.write(f"  {t['file']}: outline {t.get('outline_mask', '')}; puncta "
                     f"{t.get('puncta_method')} {t.get('puncta_threshold')}\n")
        if warnings_seen:
            fh.write("\nWARNINGS\n")
            for w in warnings_seen:
                fh.write(f"  {w}\n")

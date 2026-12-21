"""Analysis parameters, kept apart from the analysis code so that the window can start
without loading the image-processing libraries."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# microscope presets: the optics fields they set
MICROSCOPES = {
    "Grant lab X-Light V2, 100x/1.46 oil - GFP (470 ex / 519 em)":
        dict(na=1.46, n_immersion=1.515, ex_nm=470.0, em_nm=519.0, modality="spinning_disk",
             pinhole_um=60.0, magnification=100.0, crosstalk=0.5),
    "Grant lab X-Light V2, 100x/1.46 oil - red (555 ex / 595 em)":
        dict(na=1.46, n_immersion=1.515, ex_nm=555.0, em_nm=595.0, modality="spinning_disk",
             pinhole_um=60.0, magnification=100.0, crosstalk=0.5),
}
OPTICS_FIELDS = ("na", "n_immersion", "ex_nm", "em_nm", "modality", "pinhole_um",
                 "magnification", "crosstalk")


def microscope_for(values: dict) -> str:
    """The preset whose optics match ``values``, or '' (custom)."""
    for name, opt in MICROSCOPES.items():
        if all(str(values.get(k)) == str(v) or _same(values.get(k), v) for k, v in opt.items()):
            return name
    return ""


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


@dataclass
class Params:
    """Every analysis parameter, recorded verbatim into run_settings.txt."""
    # channels
    signal_channel: str = ""          # part of the channel name; "" = the only / first channel
    dapi_channel: str = ""            # part of the DAPI channel's name; "" = no granule masking
    # calibration, used only when the file does not record it (0 = must be in the file)
    pixel_size_um: float = 0.0
    z_step_um: float = 0.0
    # optics (for the theoretical PSF and the blind estimate)
    # defaults: Grant lab X-Light V2 (60 um pinholes), 100x/1.46 oil, LDI 470 nm,
    # Chroma 519/26 emission
    na: float = 1.46
    n_immersion: float = 1.515
    em_nm: float = 519.0
    ex_nm: float = 470.0
    modality: str = "spinning_disk"   # 'spinning_disk' or 'widefield'
    pinhole_um: float = 60.0
    magnification: float = 100.0
    crosstalk: float = 0.5            # light through neighbouring pinholes (share of the PSF)
    # deconvolution
    deconvolve: bool = True
    psf_mode: str = "session"         # 'session' (saved PSF file), 'theoretical', 'blind'
    psf_file: str = ""
    decon_iterations: int = 40
    gpu: str = "auto"                 # 'auto' (use a GPU when one works) or 'cpu'
    noise: str = "high"               # 'none', 'low', 'medium', 'high'
    reuse_deconvolutions: bool = True # keep each deconvolution in the results folder and
                                      # reuse it while the stack and settings are unchanged
    blind_review: bool = False        # review in shuffled order without condition or file names
    z_projection: str = "max"         # 'max', 'sum', 'slice' (one slice, chosen for each
                                      # image in the review window) or 'each' (every slice)
    # gut granules (DAPI channel)
    granule_k_sigma: float = 3.0
    granule_dilate_um: float = 0.3
    granule_min_area_um2: float = 0.1
    # puncta
    puncta_k_sigma: float = 2.5
    puncta_min_area_um2: float = 0.05
    puncta_smooth_px: float = 1.0
    background_radius_um: float = 0.0
    shape_factors: bool = True
    # outline: start from an automatic outline of the cell body (checked and corrected
    # by hand); structures thinner than auto_outline_width_um (neurites) are left out
    auto_outline: bool = False
    auto_outline_width_um: float = 1.6
    shape_stability: bool = False
    # outputs and re-use
    save_tifs: bool = True
    save_deconvolved_stack: bool = True   # deconvolved/<name>_deconvolved.tif, 32-bit, calibrated
    save_qc: bool = True
    thresholds_file: str = ""
    classifier_file: str = ""

    def to_dict(self):
        return asdict(self)

    def optics(self, pixel_um: float, z_step_um: float):
        from . import deconv as D
        return D.Optics(na=self.na, n_immersion=self.n_immersion, em_nm=self.em_nm,
                        ex_nm=self.ex_nm, pixel_um=pixel_um, z_step_um=z_step_um,
                        modality=self.modality, pinhole_um=self.pinhole_um,
                        magnification=self.magnification, crosstalk=self.crosstalk)



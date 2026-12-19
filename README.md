# wormendosomeAPP

Version 1.1.1

Quantifies endosomes and other fluorescent puncta in *C. elegans* tissues (intestine,
coelomocytes, hypodermis, ALM neurons, ...) from spinning-disk z-stacks acquired in
MetaMorph. Each stack is **deconvolved in 3D**, the tissue is **outlined by hand**,
and puncta are found by thresholds or a trained classifier. Optionally a **DAPI
channel** marks autofluorescent gut granules, which are then left out.

It shares its review window, puncta methods, report and Stats window with
IntestinalGFP; the spectral unmixing of IntestinalGFP is replaced here by MetaMorph
input and deconvolution.

## Installing

Download the zip for your computer from the
[latest release](https://github.com/BarthGrant/wormendosomeAPP/releases/latest).
No GitHub account is needed. The apps are not signed by Apple or Microsoft, so the
first launch needs one extra step.

**Mac (Apple silicon, macOS 15 Sequoia or later)**

1. Unzip, drag **wormendosomeAPP** to Applications and double-click it. macOS blocks
   it; click **Done** (not Move to Trash).
2. Open **System Settings > Privacy & Security** and scroll down to **Security**.
3. Click **Open Anyway** (shown for about an hour after the blocked attempt), enter
   your login password, then click **Open**.

This is needed only once; afterwards it opens normally. Right-click > Open no longer
works for this on current macOS. Alternatively, in Terminal, run once:
`xattr -dr com.apple.quarantine /Applications/wormendosomeAPP.app`

**Windows 10/11**

1. Right-click the zip and choose **Extract All**. Keep the whole folder together;
   the program will not run from inside the zip.
2. Double-click **wormendosomeAPP.exe** in the extracted folder.
3. If "Windows protected your PC" appears, click **More info**, then **Run anyway**.

On a computer with an NVIDIA graphics card, deconvolution runs on the GPU. To check,
open PowerShell in the extracted folder (Shift+right-click in the folder > Open
PowerShell window here) and run:

```
$env:WORMENDOSOME_LOG="$PWD\selftest.txt"; Start-Process .\wormendosomeAPP.exe --selftest -Wait; notepad selftest.txt
```

The GPU line should name your card. If it reports an insufficient driver, update the
NVIDIA driver.

## Running it

```
python app.py                         the window
python app.py --selftest              check the installation
python app.py --make-psf blind --input stack.stk --output session_PSF.tif
python app.py --make-psf beads --input beads.nd --output beads_PSF.tif --bead-nm 100
python app.py --cli --input FOLDERS --output RESULTS --outlines earlier/thresholds.csv
```

Every analysis setting is also a command-line option (`--na 1.4`, `--psf-mode session`,
`--psf-file session_PSF.tif`, `--dapi-channel DAPI`, ...), or comes from `--preset`
(settings saved from the window). On the command line outlines are re-used from an
earlier run, since they are drawn by hand.

## Input

* **`.nd` files** (MetaMorph multi-dimensional acquisition): every stage position
  (and time point) becomes one image; its wavelengths are its channels, found as
  `<name>_w1GFP_s1.STK` etc. next to the `.nd`.
* **`.stk`** stacks, and **multi-page MetaSeries `.tif`** stacks. Loose stacks are
  paired into channels by name: `Worm1_w1GFP.stk` + `Worm1_w2DAPI.stk`.
* **Folders** are searched for both.

Pixel size and z step are read from each file (STK UIC tags; MetaSeries plane
metadata; `.nd` ZStepSize). If a file does not record them, enter them under
*if not in the file* — nothing is assumed silently. Files from other programs
(`_deconvolved`, AutoQuant output) are skipped.

## Channels

* **analyse**: the channel whose puncta are measured (part of its name, e.g. `GFP`).
* **DAPI (optional)**: a channel in which gut granules are bright (405 nm excitation).
  Inside the drawn outline the granules are found by Otsu's threshold of the DAPI
  signal (never below median + 3 SD, so granule-free tissue loses nothing), cleaned
  and dilated by 0.3 µm. Granule pixels are left out of all signal measures, and any
  punctum that touches a granule is treated as part of it and not counted. The QC
  picture outlines the granules in orange; `granule_area_fraction` and
  `granule_objects_dropped` are reported. Leave it empty for coelomocytes,
  hypodermis or neurons.

## Deconvolution

Richardson–Lucy maximum-likelihood deconvolution in 3D (the Poisson model of a
photon-counting camera), accelerated, with the camera background as part of the
model and optional total-variation regularisation (*noise*: none / low / medium /
high). Signal is conserved: on simulated stacks the deconvolved signal matched the
true object to within 3% at the default 40 iterations. It is an open
re-implementation of the same family of methods AutoQuant uses, not AutoQuant's code:
results are similar in kind but not identical.

**The PSF** — three choices:

1. **Session PSF (recommended for comparing conditions).** Made once per imaging
   session with **Make session PSF...** and used unchanged for every stack, so every
   condition is deconvolved identically:
   * *from beads*: sub-resolution beads (e.g. 100 nm) imaged like the samples; isolated,
     unsaturated beads are centred and averaged. On simulated beads the averaged PSF
     matched the true PSF's widths to within 1%.
   * *blind, from a representative stack*: the stack's own small, isolated puncta are
     centred, and the optical model (below) is fitted to them — the amount of
     spherical aberration shared by all puncta, with each punctum's own size fitted
     separately so that larger endosomes do not widen the PSF. On simulated stacks
     with aberrations of −0.4 to +0.6 waves it recovered the aberration to within
     0.05 waves, and deconvolution with the estimated PSF was as good as with the true
     one. Choose a stack with many small, separate puncta.
   A session PSF is saved as a TIFF with its optics and source; it is resampled
   automatically to stacks taken with another pixel size or z step.
2. **Theoretical**: computed from the optics (NA, immersion index, emission and
   excitation wavelengths, pinhole and magnification for the spinning disk) without
   aberration. Good when the sample is thin and index-matched.
3. **Blind, each stack**: every stack gets its own PSF estimate. Quick, but the PSF
   then differs between stacks, which can create differences between conditions that
   are not biological; prefer a session PSF for comparisons.

**The optical model**: scalar pupil-function PSF with aplanatic apodisation, computed
on a 3× finer grid and binned to camera pixels; for a spinning disk the excitation PSF
times the emission PSF blurred by the pinhole (pinhole diameter / magnification in the
sample), plus the light that passes neighbouring pinholes on the disk (*pinhole
leak*: that share of the PSF is the widefield emission PSF). Spherical aberration
(primary, Zernike Z₄⁰) is the free parameter of the blind fit; when the fit is poor
(fewer than 10 usable puncta or misfit above 0.4) the aberration-free PSF is used and
the report says so.

**Defaults** are the Grant lab spinning disk: CrestOptics X-Light V2, single-pattern
disk with 60 µm pinholes, 100×/1.46 oil objective, LDI 470 nm excitation with a Chroma
519/26 emission filter for GFP (for the red channel use 555 nm and 595 nm), pinhole
leak 0.5, noise *high*. The z step is read from the stage positions MetaMorph records
in each file. The pinhole leak of 0.5 was chosen on real RAB-7 ALM stacks (it removes
the out-of-focus haze about as well as AutoQuant); a bead stack would measure it.

**Checked against AutoQuant** on two RAB-7 ALM stacks (Dec 2026): correlation of the
deconvolved maximum projections with AutoQuant's 0.92 and 0.93 (raw: 0.78 and 0.82).

**Where it runs**: on an NVIDIA GPU (CUDA, Windows build) or an Apple GPU (Metal, Mac
build) when one is found, otherwise on all CPU cores. A GPU is used only after a test
convolution on it matches the CPU; the self-test prints which was found and how long a
test stack takes on each. Untick *use GPU if available* (or set WORMENDOSOME_GPU=off)
to force the CPU. The report records where each run was computed.

**z-stacks**: after deconvolution the stack is reduced to a maximum or sum projection,
or every slice is analysed. The deconvolved stack is saved (32-bit, calibrated) next
to the results.

## Outlines and puncta

The review window opens for every image. Draw the tissue outline on the deconvolved
image (*Draw*, then *Add* / *Erase*); the left panel shows the DAPI channel with the
excluded granules, or the image before deconvolution. Then choose the puncta:
**Thresholds** (lower: median + k·SD of the outline, upper optional) or a
**Classifier** you train by painting puncta and background (*Train*, *Check*). The
preview shows exactly what will be counted. Outlines are saved in `rois/` and listed
in `thresholds.csv`; **Re-use outlines...** applies them again to a later run.

## Outputs

| file | contents |
|------|----------|
| `per_animal.csv` | one row per image: signal mean/integrated/95th percentile in the outline, outline area, granule fraction, puncta count, density, area, intensity, punctate fraction, shape factors, and the deconvolution used (PSF source, spherical aberration, PSF FWHM, iterations) |
| `per_object.csv` | one row per punctum, with its position (x_um, y_um) |
| `images/*_deconvolved_projection.tif`, `*_deconvolved_stack.tif` | 32-bit, calibrated |
| `images/*_QC.png` | before / after deconvolution with outline and puncta, DAPI granules, PSF (x-z) |
| `thresholds.csv`, `rois/` | outlines and thresholds, for re-use |
| `report.html` | settings, per-condition summary, every image's QC picture |
| `run_settings.txt` | every parameter, the PSF, each image's files |

**Open in Stats** compares conditions (rank or t tests, figures).

## Reading the numbers

Intensities after deconvolution are in the camera's units with the background
removed; they are comparable between images deconvolved with the same PSF and the
same number of iterations. Puncta counts and areas are less sensitive to these
choices than intensities. Compare conditions only within one run's settings.

## Building

Mac: double-click `build_mac.command` (installs MLX for Metal when it is available for
your Python). Windows and Mac builds are made by GitHub Actions on a `v*` tag; each
runs the self-test inside the built program. The Windows build bundles CuPy with the
CUDA runtime, NVRTC, cuFFT, cuBLAS and cuRAND (about 1 GB more); it needs a recent NVIDIA driver on
the machine and nothing else. The build machines have no GPU, so the GPU path is first
tested by running the self-test on the workstation.

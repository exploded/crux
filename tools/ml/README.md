# crux's trained networks

Training for crux's own networks: the denoiser (below), the star corrector
(`deconv.py`) and the star remover (`starless.py`), both near the end.

The denoiser's approach is Noise2Noise
(Lehtinen et al. 2018): two stacks of the same field, made from different
frames, are two independent noisy views of one scene. A network trained to
turn one into the other learns to remove noise without ever seeing a clean
image.

**Never use RC Astro software (BlurXTerminator, NoiseXTerminator,
StarXTerminator) or anything it has processed here: not for training, not
for scoring, not for comparison.** Its licence (clause 10) forbids using the
software or its outputs to train, test, benchmark, validate or improve a
model that does what it does. Everything here is built from crux's own
stacks of raw subs.

## 1. Make training bundles

PowerShell, in the repository root:

```powershell
crux collect "<workspace>\2026-10-05_M 17" --yes
```

`<dir>` is a data folder crux has processed, its workspace folder, or a
folder of registered frames from WBPP (`*_r.xisf`) or Siril (`r_*.fit`).
Bundles go to `<workspace>\train\<folder>` (500 MB at most; `--max-mb`).
Each bundle's `bundle.html` shows what's in it. Bundles hold image patches,
star cutouts and camera details only: no file names, paths, site, observer
or day.

## 2. Set up Python (once)

PowerShell, in the repository root:

```powershell
python -m venv .local\ml\venv
.local\ml\venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.local\ml\venv\Scripts\python -m pip install numpy onnx onnxscript
```

## 3. Train

PowerShell, in `tools\ml`:

```powershell
..\..\.local\ml\venv\Scripts\python train.py --bundles <workspace>\train --test-camera STL QHY9 --out ..\..\.local\ml\runs\r1
```

Sets whose camera name contains a `--test-camera` string are held out: their
score shows how the network does on an optical train it has never seen.
The run writes `model.pt`, `log.csv`, `denoise.onnx` and `denoise.json`
(the input transform and the scores).

## 4. Score and check

```powershell
..\..\.local\ml\venv\Scripts\python evaluate.py --model ..\..\.local\ml\runs\r1\model.pt --bundles "<workspace>\train\2010-02-25 QHY9 NGC 3324"
..\..\.local\ml\venv\Scripts\python check_rust.py --run ..\..\.local\ml\runs\r1 --bundle "<workspace>\train\2010-02-25 QHY9 NGC 3324" --crux <crux.exe built with --features ml>
```

**Gain** is how many times lower the error is than the stack's own noise
error: ×2 is worth twice the frames. With A and B independent,
E|A−B|² = V_A + V_B, so a denoised D's true error is E|D−B|² − V_B, measured
without a clean image. "faint" scores only pixels near their patch's median,
where noise shows most. `evaluate.py` compares the network with a
multiscale wavelet denoise and a Gaussian blur.

## 5. Run it in crux

The networks are built into crux (the `ml` feature, on by default). To try a new model before building it in:

```powershell
crux dev denoise <master.xisf> --model ..\..\.local\ml\runs\r1\denoise.onnx --out denoised.xisf --png compare.png
```

The network sees `asinh((v − sky) / (3 · noise))` and a channel holding
FWHM ÷ 4, in 512 px tiles blended over 32 px.

## Star corrector (`deconv.py`)

Truths are painted: a master with its stars taken out (made as for the star
remover, below), with real stars put on it that have been made round. Each
input is a truth blurred by a random aberration kernel, plus real stack noise
from the bundles (half-stack differences) and the stars' own shot noise. A
"sharpen" control channel picks between correcting shapes only and also
undoing extra symmetric blur. A flux term keeps every star's light.

- **Round stars.** Each star stamp is averaged over rotations about its
  centre, leaving out neighbours; further out over four, which keeps
  diffraction spikes. Stars straight from masters won't do: even near the
  centre their median eccentricity is 0.4, and a network that learns from
  them stops correcting early.
- **Kernels** are elongation, a coma tail, both, light spread three ways
  (pinched or tilted optics) or none, and their size goes with the star's.
  In fixed pixels, small stars only ever saw extreme errors, and mild ones
  weren't corrected.
- **Faint stars** (`--p-faint` of the patches get many near the noise).
  Without them the network took faint stars for noise and removed them.

`fwhm.json`, beside the `masters` folder, gives each master's FWHM in pixels
by file stem, as `crux info <master>` prints it. crux feeds the network its
own measurement, so training must use the same one; the trainers stop if a
master is missing from the table.

```powershell
..\..\.local\ml\venv\Scripts\python deconv.py --masters <workspace>\train\masters --bundles <workspace>\train --denoiser ..\..\.local\ml\runs\r9\model.pt --corrector ..\..\.local\ml\runs\d5\model.pt --remover ..\..\.local\ml\runs\s14\model.pt --init ..\..\.local\ml\runs\d9\model.pt --iters 14000 --out ..\..\.local\ml\runs\d10
bash eval_sharpen.sh ..\..\.local\ml\runs\d5 <crux.exe> <scratch> <workspace>\train
```

`eval_sharpen.sh` prints crux's 3 × 3 FWHM/eccentricity, the flux kept, dark
rings and the faint stars' light kept (`faint_kept.py`) on M 17 H and the
held-out NGC 6188 (STL-11000M) and NGC 3324 (QHY9). Look at every one of
them: the first run with round stars had the best shapes and lost 40% of
the faintest stars' light.

## Star remover (`starless.py`)

The network learns from pairs: a starless background with stars painted on
it, and the same background without them. Both carry the same noise, so it
learns to remove stars and nothing else.

- **Backgrounds** are the masters after the star corrector, an earlier star
  remover (`--teacher`) and the denoiser. The teacher isn't perfect, so
  places where the original has a star don't count in the loss, and
  `--min-used 0.75` keeps only masters with at least 75% of their area free
  of stars.
- **Stars** are real ones: cutouts from the bundles' PSF samples, denoised,
  at one size per patch (`--one-size`). They add their own shot noise to the
  input (`--shot`); without it the network leaves black specks where stars
  were.
- **Bright stars** (`--p-real` of the patches) are cut from the masters where
  they sit on flat sky, with halo, spikes and saturated core. `--saturate`
  of those patches make them up to 8× brighter and clip them, like a star
  under a bright sky. Synthetic halos were tried and dropped: they look like
  nebula, and the network learned to remove nebula.
- **Small nebulae** (`--p-nebula` of the patches): ragged clouds, shells and
  soft clusters are painted into input and target alike. Without them
  everything small and bright in training is a star, and the network erases
  small nebulae while every star score improves.
- **`--p-enhanced`** of the patches go through the denoiser first, because
  that is what crux feeds the network.

```powershell
..\..\.local\ml\venv\Scripts\python starless.py --masters <workspace>\train\masters --bundles <workspace>\train --denoiser ..\..\.local\ml\runs\r9\model.pt --corrector ..\..\.local\ml\runs\d5\model.pt --teacher ..\..\.local\ml\runs\s4\model.pt --init ..\..\.local\ml\runs\s4\model.pt --real-radius 96 --min-used 0.75 --p-enhanced 0.75 --shot 1.0 --p-real 0.5 --saturate 0.5 --iters 20000 --out ..\..\.local\ml\runs\s14
..\..\.local\ml\venv\Scripts\python eval_starless.py --denoiser ..\..\.local\ml\runs\r9\model.pt --corrector ..\..\.local\ml\runs\d5\model.pt --runs ..\..\.local\ml\runs\s4 ..\..\.local\ml\runs\s14 --masters <held-out masters, FITS> --fwhm <fwhm.json> --nebulae <nebulae.json> --png <dir>
```

The built-in `starless-3` went through four such rounds, each starting from
the one before while the options above were added.

`eval_starless.py` runs each star remover the way crux does and prints the
stars left, dark pixels and specks where stars were, the glow or hole at the
brightest stars, and the change away from stars. Those figures can't tell a
nebula knot from a star, so `--nebulae` lists known small nebulae (file stem
→ `[[row, column], …]`) and prints how much of their light is kept. Look at
the `--png` crops too. `bright_residual.py original.fits starless.fits...` checks
files crux has written.

## Putting a model into crux

Copy the `.onnx` and a trimmed `.json` into `crates/crux-core/models/` with
a new version number (e.g. `sharpen-4`), and name it in `models/extra.rs`
(the denoiser is in `render/net.rs`). The version tag is part of every
cache key, so results from the old model are remade. `export.py` turns any
checkpoint into ONNX + JSON.


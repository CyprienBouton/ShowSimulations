# ShowSimulations

Dash app to inspect MR sequences:

* **k-space trajectory** of Pulseq `.seq` files (read with `pypulseq`) and pickled
  MRzero sequences `.pkl`: 2D projections, 3D, k(t), gradient/RF waveforms (`.seq` only).
* **LGE timing** of cardiac-triggered segmented IR sequences: acquisition time and
  recovery duration per k-space line, RD histogram, longitudinal magnetization model
  (needs MRzero; a `.seq` is imported with `MRzeroCore.Sequence.import_file`).

Companion of [ShowTwix](https://github.com/CyprienBouton/ShowTwix) (same information for Siemens raw data).

## Installation

```bash
git clone https://github.com/CyprienBouton/ShowSimulations.git
cd ShowSimulations
conda create -n ShowSimulations python=3.10
conda activate ShowSimulations
pip install -r requirements.txt
```

## Usage

```bash
conda activate ShowSimulations
cd ShowSimulations
python app.py
```

Open http://localhost:8050 in a browser (under WSL, the Windows browser works: WSL forwards localhost)
and click **📂 Browse…**: the system file explorer opens (Windows Explorer under WSL or Windows,
a tkinter dialog elsewhere) and starts in the last folder used. The chosen file is loaded and the
other `.seq` / `.pkl` files of its folder are listed in the dropdown.

Files are read from disk, with no browser upload, so big files work. You can also paste a
file or folder path in the text box (Linux or Windows path), or give it on the command line:
`python app.py FOLDER_OR_FILE`. Options: `--port 8051`, `--debug` (auto-reload on code change).

The explorer is opened by the server, so it appears on the computer running `app.py`
(the app is meant to be run locally).

Errors are shown in red in the page and the full traceback is printed in the terminal.

### Step by step tab

Shows how the trajectory is built, one ADC sample at a time, in 3D (default) or in a 2D plane
(kx-ky, kx-kz, ky-kz).

* **Play / Pause**, **◀ / ▶|** one frame back / forward (also while paused), **⏮** back to start.
* **Speed** = points added per frame, **Frame interval** = time between frames.
* **Readouts**: all, first readout of each shot (shots are split where the time between
  readouts jumps), or first readout only. **Only the first sample of each readout**: one point
  per readout (e.g. to see the spoke order of a radial / phyllotaxis trajectory).
* Red = recent points (current readout, or current shot in "first sample" mode), black ✕ = current point.
* Light: a `.seq` is not converted as a whole. Only a cheap index is built when the file is
  loaded and the k-space of the displayed readouts is integrated block by block
  (`showsim/stream.py`, starting at the last excitation, as `pypulseq.calculate_kspace`).
  Only the new points are sent to the browser each frame; "Points kept on screen" caps the history.
* The animation position is kept by the server (single-user local app).

### Static export (no server)

```bash
python plot_traj.py file.seq                    # kx-ky, coloured by time -> file_kspace_kx-ky.html
python plot_traj.py file.seq --plane ky-kz --color readout --readouts 0 100
python plot_traj.py file.pkl --3d
python plot_traj.py file.seq --kt               # kx, ky, kz vs time
```

## Notes

* k-space is in 1/m. Readouts are split where the ADC sampling has a gap (`.seq`) or per
  repetition (`.pkl`).
* Large files are thinned to "Max points plotted" (uniform stride) for display; narrow the
  readout range to see every sample.
* The 2D / k(t) view frames the ADC samples; double-click the plot to also see the spoilers
  of the gradient trajectory.

## Code layout

* `app.py`: Dash app (layout + callbacks).
* `plot_traj.py`: command-line HTML export.
* `showsim/filedialog.py`: native "open file" dialog (Windows Explorer from WSL / Windows, tkinter otherwise).
* `showsim/loaders.py`: `.seq` / `.pkl` reading into a numpy `Trajectory`, in-memory cache.
* `showsim/figures.py`: trajectory / waveform figures.
* `showsim/stream.py`: readout-by-readout k-space (`.seq` block by block, `.pkl` from memory).
* `showsim/animation.py`: point selection and figures of the step-by-step tab.
* `showsim/timing.py`: LGE timing figures (uses `utils/`).
* `utils/RecoMRzero.py`, `utils/correct_mrzero_seq.py`, `utils/optimized_pulse.py`: timing and Mz model.

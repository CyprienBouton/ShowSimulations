"""Load a sequence file (.seq Pulseq or .pkl pickled MRzero sequence) into a
plain-numpy :class:`Trajectory`, plus a small in-memory cache.

Everything downstream (figures, CLI, Dash app) only uses ``Trajectory``, so the
plotting code does not depend on pypulseq / MRzero / torch.
"""
from __future__ import annotations

import os
import pickle
import re
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

SUPPORTED_EXTENSIONS = (".seq", ".pkl")


@dataclass
class Trajectory:
    """k-space trajectory of a sequence, in 1/m and seconds.

    Attributes:
        path: source file.
        kind: ``"pulseq"`` (read with pypulseq) or ``"mrzero"`` (pickled MRzero sequence).
        k_adc: ``(N, 3)`` k-space position of every ADC sample [1/m].
        t_adc: ``(N,)`` time of every ADC sample [s].
        readout: ``(N,)`` index of the readout (ADC block / repetition) each sample belongs to.
        k_full: ``(M, 3)`` full (continuous) trajectory, or ``None``.
        t_full: ``(M,)`` times of ``k_full`` [s], or ``None``.
        t_excitation: times of the excitation pulses [s].
        duration: total sequence duration [s].
        info: free-form metadata shown in the UI.
    """

    path: str
    kind: str
    k_adc: np.ndarray
    t_adc: np.ndarray
    readout: np.ndarray
    k_full: np.ndarray | None = None
    t_full: np.ndarray | None = None
    t_excitation: np.ndarray = field(default_factory=lambda: np.zeros(0))
    duration: float = 0.0
    info: dict = field(default_factory=dict)
    source: object = field(default=None, repr=False)  # pypulseq.Sequence for .seq files

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def n_readouts(self) -> int:
        return int(self.readout.max()) + 1 if self.readout.size else 0


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

_WIN_DRIVE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def normalize_path(path: str) -> str:
    """Strip quotes/spaces and, when running on Linux/WSL, turn ``C:\\...`` into ``/mnt/c/...``."""
    path = (path or "").strip().strip('"').strip("'")
    if os.name != "nt":
        m = _WIN_DRIVE.match(path)
        if m:
            path = f"/mnt/{m.group(1).lower()}/{m.group(2)}".replace("\\", "/")
    return os.path.expanduser(path)


def list_sequence_files(folder: str, max_files: int = 2000) -> list[str]:
    """Recursively list .seq / .pkl files under ``folder`` (sorted, at most ``max_files``)."""
    folder = normalize_path(folder)
    if os.path.isfile(folder):
        return [folder]
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "__")))
        for f in sorted(files):
            if f.lower().endswith(SUPPORTED_EXTENSIONS):
                found.append(os.path.join(root, f))
                if len(found) >= max_files:
                    return found
    return found


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #

def _readout_index_from_gaps(t_adc: np.ndarray) -> np.ndarray:
    """Split ADC samples into readouts wherever the time step is much larger than the dwell time."""
    if t_adc.size < 2:
        return np.zeros(t_adc.size, dtype=np.int64)
    dt = np.diff(t_adc)
    dwell = np.median(dt)
    new_readout = dt > 1.5 * dwell
    return np.concatenate([[0], np.cumsum(new_readout)]).astype(np.int64)


def read_pulseq(path: str) -> Trajectory:
    """Read a Pulseq ``.seq`` file with pypulseq and compute its k-space trajectory."""
    import pypulseq as pp

    seq = pp.Sequence()
    seq.read(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = seq.calculate_kspace(output_as_dict=True)
        except TypeError:  # older pypulseq: tuple output, no t_ktraj
            k_adc, k_traj, t_exc, _, t_adc = seq.calculate_kspace()
            d = dict(k_traj_adc=k_adc, k_traj=k_traj, t_excitation=t_exc, t_adc=t_adc)

    t_adc = np.asarray(d["t_adc"], dtype=float)
    k_full = np.asarray(d["k_traj"], dtype=float).T
    t_full = np.asarray(d["t_ktraj"], dtype=float) if "t_ktraj" in d else None
    duration = seq.duration()[0]

    defs = {k: v for k, v in seq.definitions.items()}
    info = {
        "blocks": len(seq.block_events),
        "ADC samples": int(t_adc.size),
        "duration (s)": round(float(duration), 4),
    }
    for key in ("Name", "FOV", "Matrix", "TR", "TE"):
        if key in defs:
            info[key] = defs[key]

    return Trajectory(
        path=path,
        kind="pulseq",
        k_adc=np.asarray(d["k_traj_adc"], dtype=float).T,
        t_adc=t_adc,
        readout=_readout_index_from_gaps(t_adc),
        k_full=k_full,
        t_full=t_full,
        t_excitation=np.asarray(d.get("t_excitation", []), dtype=float),
        duration=float(duration),
        info=info,
        source=seq,
    )


def load_mrzero_sequence(path: str):
    """Return an ``MRzeroCore.Sequence`` from a .pkl (pickled) or .seq (Pulseq import) file."""
    import MRzeroCore as mr0  # noqa: F401  (needed to unpickle)

    if path.lower().endswith(".pkl"):
        with open(path, "rb") as f:
            seq = pickle.load(f)
        if not isinstance(seq, mr0.Sequence):
            raise TypeError(f"{os.path.basename(path)} contains a {type(seq).__name__}, not an MRzeroCore.Sequence")
        return seq
    return mr0.Sequence.import_file(path)


def mrzero_to_trajectory(seq, path: str) -> Trajectory:
    """Convert an MRzero sequence to a :class:`Trajectory` (k in 1/m, as in MRzero)."""
    import torch

    k_adc, t_adc, readout, k_full, t_full, t_exc = [], [], [], [], [], []
    t0 = 0.0
    n_ro = 0
    with torch.no_grad():
        full_kspace = seq.get_full_kspace()
        for rep, k_rep in zip(seq, full_kspace):
            dt = rep.event_time.detach().cpu().numpy().astype(float)
            t_events = t0 + np.cumsum(dt)  # time at the end of each event
            k_rep = k_rep[:, :3].detach().cpu().numpy().astype(float)
            k_full.append(k_rep)
            t_full.append(t_events)
            if float(rep.pulse.angle) > 0:
                t_exc.append(t0)
            mask = rep.adc_usage.detach().cpu().numpy() > 0
            if mask.any():
                k_adc.append(k_rep[mask])
                t_adc.append(t_events[mask])
                readout.append(np.full(int(mask.sum()), n_ro, dtype=np.int64))
                n_ro += 1
            t0 = t_events[-1] if t_events.size else t0

    def cat(x, shape):
        return np.concatenate(x) if x else np.zeros(shape)

    t_adc = cat(t_adc, (0,))
    return Trajectory(
        path=path,
        kind="mrzero",
        k_adc=cat(k_adc, (0, 3)),
        t_adc=t_adc,
        readout=cat(readout, (0,)).astype(np.int64),
        k_full=cat(k_full, (0, 3)),
        t_full=cat(t_full, (0,)),
        t_excitation=np.asarray(t_exc, dtype=float),
        duration=float(t0),
        info={
            "repetitions": len(seq),
            "readouts": n_ro,
            "ADC samples": int(t_adc.size),
            "duration (s)": round(float(t0), 4),
        },
    )


def read_trajectory(path: str) -> Trajectory:
    """Read ``path`` (.seq with pypulseq, .pkl as a pickled MRzero sequence)."""
    path = normalize_path(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".seq":
        return read_pulseq(path)
    if ext == ".pkl":
        return mrzero_to_trajectory(load_mrzero_sequence(path), path)
    raise ValueError(f"Unsupported extension {ext!r} (expected .seq or .pkl)")


# --------------------------------------------------------------------------- #
# Cache (the app is single-user and local: keep the last few files in memory)
# --------------------------------------------------------------------------- #

class _LRU:
    def __init__(self, size: int):
        self.size = size
        self.data: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key, factory):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        value = factory()  # compute outside the lock
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.size:
                self.data.popitem(last=False)
        return value


_traj_cache = _LRU(4)
_mr0_cache = _LRU(2)


def _key(path: str):
    path = normalize_path(path)
    return (os.path.abspath(path), os.path.getmtime(path))


def get_trajectory(path: str) -> Trajectory:
    """Cached :func:`read_trajectory` (invalidated when the file changes)."""
    return _traj_cache.get(_key(path), lambda: read_trajectory(path))


def get_mrzero_sequence(path: str):
    """Cached :func:`load_mrzero_sequence`."""
    path = normalize_path(path)
    return _mr0_cache.get(_key(path), lambda: load_mrzero_sequence(path))

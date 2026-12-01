"""Read the k-space trajectory of a sequence *as you go*, readout by readout.

``PulseqStream`` never computes the k-space of the whole .seq file: it only
builds a cheap index (one entry per ADC block) and integrates the gradients of
the few blocks needed for the requested readouts. Pulseq resets k at every
excitation, so a chunk starts at the last excitation before its first readout
(same convention as ``pypulseq.Sequence.calculate_kspace``).

``TrajectoryStream`` offers the same interface for an already loaded
:class:`showsim.loaders.Trajectory` (e.g. a pickled MRzero sequence).

Interface: ``n_readouts``, ``n_samples`` (per readout), ``t_readout`` (start
time of each readout), ``samples(r0, r1) -> (k [n,3] 1/m, t [n] s, readout [n])``.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


class TrajectoryStream:
    """Stream view of an in-memory :class:`Trajectory`."""

    def __init__(self, traj):
        self.traj = traj
        self.n_samples = np.bincount(traj.readout).astype(np.int64)
        self.n_readouts = len(self.n_samples)
        self.offsets = np.r_[0, np.cumsum(self.n_samples)]
        self.t_readout = traj.t_adc[self.offsets[:-1]] if self.n_readouts else np.zeros(0)
        self.duration = traj.duration

    def samples(self, r0, r1):
        s = slice(self.offsets[r0], self.offsets[r1])
        return self.traj.k_adc[s], self.traj.t_adc[s], self.traj.readout[s]


class PulseqStream:
    """Block-by-block k-space of a Pulseq file (pypulseq >= 1.5)."""

    def __init__(self, path, cache_chunks=8):
        import pypulseq as pp

        self.path = path
        self.seq = pp.Sequence()
        self.seq.read(path)
        seq = self.seq

        block_ids = list(seq.block_durations.keys())
        durations = np.array([seq.block_durations[b] for b in block_ids], dtype=float)
        self.block_ids = block_ids
        self.block_end = np.cumsum(durations)
        self.block_start = self.block_end - durations
        self.duration = float(self.block_end[-1]) if len(block_ids) else 0.0

        rf_ids = np.array([seq.block_events[b][1] for b in block_ids])
        adc_ids = np.array([seq.block_events[b][5] for b in block_ids])
        self.rf_blocks = np.flatnonzero(rf_ids > 0)                       # positions in block_ids
        self.adc_blocks = np.flatnonzero(adc_ids > 0)
        adc_lib = seq.adc_library.data
        self.n_samples = np.array([int(adc_lib[a][0]) for a in adc_ids[self.adc_blocks]], dtype=np.int64)
        delays = np.array([float(adc_lib[a][2]) for a in adc_ids[self.adc_blocks]])
        self.t_readout = self.block_start[self.adc_blocks] + delays
        self.n_readouts = len(self.adc_blocks)
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_chunks

    # ------------------------------------------------------------------ public
    def samples(self, r0, r1):
        """ADC samples of readouts ``r0 .. r1-1``: k (n, 3) [1/m], t (n,) [s], readout index (n,)."""
        r0, r1 = max(0, int(r0)), min(self.n_readouts, int(r1))
        if r1 <= r0:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64)
        key = (r0, r1)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        out = self._compute(r0, r1)
        self._cache[key] = out
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return out

    # ---------------------------------------------------------------- internal
    def _window(self, b_first, b_last):
        """Time range selecting exactly blocks ``b_first .. b_last`` (positions) in pypulseq."""
        eps = 1e-9
        return [self.block_start[b_first] + eps, self.block_end[b_last] - eps]

    def _start_block(self, b0):
        """Position of the block of the last excitation at or before block ``b0`` (0 if none)."""
        i = np.searchsorted(self.rf_blocks, b0, side="right") - 1
        while i >= 0:
            b = self.rf_blocks[i]
            t_exc, _, _, _ = self.seq.rf_times(time_range=self._window(b, b))
            if len(t_exc):
                return b
            i -= 1  # refocusing pulse: k history is needed, go further back
        return 0

    def _compute(self, r0, r1):
        b0, b1 = self.adc_blocks[r0], self.adc_blocks[r1 - 1]
        bs = self._start_block(b0)
        tr = self._window(bs, b1)
        seq = self.seq
        waves = seq.waveforms(time_range=tr)
        t_exc, _, t_ref, _ = seq.rf_times(time_range=tr)
        t_adc, _ = seq.adc_times(time_range=tr)
        t_adc = np.asarray(t_adc, dtype=float)

        # keep only the ADC samples of the requested readouts
        t_first = self.block_start[b0]
        t_adc = t_adc[t_adc >= t_first - 1e-9]
        expected = int(self.n_samples[r0:r1].sum())
        if t_adc.size != expected:
            raise RuntimeError(f"ADC sample mismatch for readouts {r0}-{r1}: {t_adc.size} != {expected}")

        # reset events (k = 0 at excitation, k = -k at refocusing), in time order
        events = sorted([(t, 0) for t in t_exc] + [(t, 1) for t in t_ref])
        t_start = self.block_start[bs]
        k = np.zeros((t_adc.size, 3))
        for axis in range(min(3, len(waves))):
            w = waves[axis]
            if w is None or np.size(w) == 0:
                continue
            k[:, axis] = _integrate_with_resets(np.asarray(w[0], float), np.asarray(w[1], float),
                                                t_adc, events, t_start)
        readout = np.repeat(np.arange(r0, r1), self.n_samples[r0:r1])
        return k, t_adc, readout


def _antiderivative(tw, gw):
    """Knots and cumulative integral of the piecewise-linear waveform (tw, gw)."""
    area = np.concatenate([[0.0], np.cumsum(0.5 * (gw[1:] + gw[:-1]) * np.diff(tw))])
    return area


def _eval_integral(tw, gw, area, tq):
    """Integral of the piecewise-linear waveform from tw[0] to tq (0 outside the waveform support before)."""
    tq = np.atleast_1d(np.asarray(tq, float))
    out = np.zeros(tq.shape)
    if tw.size == 0:
        return out
    after = tq >= tw[-1]
    out[after] = area[-1]
    inside = (tq > tw[0]) & ~after
    if inside.any():
        i = np.searchsorted(tw, tq[inside], side="right") - 1
        i = np.clip(i, 0, tw.size - 2)
        dt = tq[inside] - tw[i]
        seg = tw[i + 1] - tw[i]
        slope = np.divide(gw[i + 1] - gw[i], seg, out=np.zeros_like(seg), where=seg > 0)
        out[inside] = area[i] + gw[i] * dt + 0.5 * slope * dt ** 2
    return out


def _integrate_with_resets(tw, gw, tq, events, t_start):
    """k(tq) for one axis: integral of the gradient since ``t_start``, with excitation /
    refocusing resets applied in time order."""
    area = _antiderivative(tw, gw)

    def K(t):
        return _eval_integral(tw, gw, area, t)

    ev_t = np.array([e[0] for e in events], float)
    k_after = np.zeros(len(events))
    k_prev, t_prev = 0.0, t_start
    for j, (t, kind) in enumerate(events):
        k_here = k_prev + (K(t)[0] - K(t_prev)[0])
        k_after[j] = 0.0 if kind == 0 else -k_here
        k_prev, t_prev = k_after[j], t
    idx = np.searchsorted(ev_t, tq, side="right") - 1
    base_t = np.where(idx >= 0, ev_t[np.clip(idx, 0, None)] if len(ev_t) else t_start, t_start)
    base_k = np.where(idx >= 0, k_after[np.clip(idx, 0, None)] if len(ev_t) else 0.0, 0.0)
    return base_k + K(tq) - K(base_t)

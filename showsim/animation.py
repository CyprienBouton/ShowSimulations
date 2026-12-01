"""Step-by-step display of a trajectory: which ADC points to show, in which order.

An :class:`Animator` maps a point counter ``p = 0 .. total-1`` onto ADC samples of
a stream (:mod:`showsim.stream`) and fetches only the points it is asked for.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

READOUT_MODES = {
    "all": "All readouts",
    "shot": "First readout of each shot",
    "first": "First readout only",
}
VIEWS = ["kx-ky", "kx-kz", "ky-kz", "3D"]
AXES = {"kx": 0, "ky": 1, "kz": 2}
MAX_RUN = 500  # readouts fetched per stream call


def shot_starts(t_readout: np.ndarray) -> np.ndarray:
    """Index of the first readout of each shot (a shot ends where the readout spacing jumps)."""
    if t_readout.size < 3:
        return np.arange(min(1, t_readout.size))
    gaps = np.diff(t_readout)
    return np.r_[0, np.flatnonzero(gaps > 3 * np.median(gaps)) + 1]


class Animator:
    def __init__(self, stream, first_sample_only: bool, readout_mode: str):
        self.stream = stream
        self.first_only = first_sample_only
        if readout_mode == "first":
            self.R = np.arange(min(1, stream.n_readouts))
        elif readout_mode == "shot":
            self.R = shot_starts(stream.t_readout)
        else:
            self.R = np.arange(stream.n_readouts)
        if first_sample_only:
            self.total = len(self.R)
        else:
            self.cum = np.cumsum(stream.n_samples[self.R])  # points up to and including readout i
            self.total = int(self.cum[-1]) if len(self.R) else 0
        starts = shot_starts(stream.t_readout)
        self.n_shots = len(starts)
        # red "recent" trail: the current readout (all samples) or the current shot (first samples)
        if first_sample_only:
            per_shot = np.diff(np.r_[starts, stream.n_readouts])
            self.trail = int(max(1, np.median(per_shot))) if readout_mode == "all" else 1
        else:
            self.trail = int(max(1, np.median(stream.n_samples))) if stream.n_readouts else 1

    def _fetch(self, rs):
        """Samples of readouts ``rs`` (sorted), fetched in contiguous runs."""
        ks, ts, ros = [], [], []
        if len(rs) == 0:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64)
        breaks = np.flatnonzero(np.diff(rs) != 1) + 1
        for run in np.split(rs, breaks):
            for a in range(0, len(run), MAX_RUN):
                part = run[a:a + MAX_RUN]
                k, t, ro = self.stream.samples(part[0], part[-1] + 1)
                ks.append(k); ts.append(t); ros.append(ro)
        return np.concatenate(ks), np.concatenate(ts), np.concatenate(ros)

    def points(self, p0: int, p1: int):
        """k (n,3), t (n,), readout (n,), sample index in readout (n,) of points ``p0 .. p1-1``."""
        p0, p1 = max(0, p0), min(self.total, p1)
        if p1 <= p0:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        if self.first_only:
            rs = self.R[p0:p1]
            k, t, ro = self._fetch(rs)
            first = np.r_[0, np.flatnonzero(np.diff(ro)) + 1]
            return k[first], t[first], ro[first], np.zeros(len(first), dtype=np.int64)
        i0 = int(np.searchsorted(self.cum, p0, side="right"))
        i1 = int(np.searchsorted(self.cum, p1 - 1, side="right"))
        rs = self.R[i0:i1 + 1]
        k, t, ro = self._fetch(rs)
        base = int(self.cum[i0] - self.stream.n_samples[self.R[i0]])
        s = slice(p0 - base, p1 - base)
        starts = np.searchsorted(ro, ro, side="left")
        return k[s], t[s], ro[s], (np.arange(len(ro)) - starts)[s]

    def describe(self, p: int) -> str:
        """Human-readable position of the last displayed point (``p`` points displayed)."""
        if p <= 0:
            return f"0 / {self.total:,} points"
        k, t, ro, smp = self.points(p - 1, p)
        n = self.stream.n_samples[ro[0]]
        return (f"point {p:,} / {self.total:,}  ·  readout {ro[0] + 1:,} / {self.stream.n_readouts:,}"
                f"  ·  sample {smp[0] + 1} / {n}  ·  t = {t[0] * 1e3:.2f} ms  ·  "
                f"k = ({k[0, 0]:.1f}, {k[0, 1]:.1f}, {k[0, 2]:.1f}) 1/m")


# --------------------------------------------------------------------------- #
# Figure (3 traces: acquired points, trail of recent points, current point)
# --------------------------------------------------------------------------- #

def _xyz(view, k):
    if view == "3D":
        return k[:, 0], k[:, 1], k[:, 2]
    a, b = view.split("-")
    return k[:, AXES[a]], k[:, AXES[b]], None


def base_figure(view: str, duration: float, k, t, trail: int, title: str = "") -> go.Figure:
    """Figure showing the points (k, t) already acquired; the last ``trail`` ones highlighted."""
    x, y, z = _xyz(view, k)
    tr = slice(max(0, len(t) - trail), len(t))
    cur = slice(max(0, len(t) - 1), len(t))
    hist_marker = dict(size=3, color=list(t), colorscale="Turbo", cmin=0, cmax=max(duration, 1e-6),
                       colorbar=dict(title="Time (s)"))
    if view == "3D":
        hist_marker["size"] = 2
        traces = [
            go.Scatter3d(x=x, y=y, z=z, mode="markers", marker=hist_marker, name="acquired"),
            go.Scatter3d(x=x[tr], y=y[tr], z=z[tr], mode="lines+markers", name="recent",
                         marker=dict(size=3, color=["red"] * len(x[tr])), line=dict(color="red", width=2)),
            go.Scatter3d(x=x[cur], y=y[cur], z=z[cur], mode="markers", name="current",
                         marker=dict(size=7, color=["black"] * len(x[cur]), symbol="x")),
        ]
        layout = dict(scene=dict(xaxis_title="kx (1/m)", yaxis_title="ky (1/m)", zaxis_title="kz (1/m)",
                                 aspectmode="data"))
    else:
        a, b = view.split("-")
        traces = [
            go.Scattergl(x=x, y=y, mode="markers", marker=hist_marker, name="acquired"),
            go.Scattergl(x=x[tr], y=y[tr], mode="lines+markers", name="recent",
                         marker=dict(size=5, color=["red"] * len(x[tr])), line=dict(color="red", width=1)),
            go.Scattergl(x=x[cur], y=y[cur], mode="markers", name="current",
                         marker=dict(size=12, color=["black"] * len(x[cur]), symbol="x")),
        ]
        layout = dict(xaxis=dict(title=f"{a} (1/m)", zeroline=True),
                      yaxis=dict(title=f"{b} (1/m)", zeroline=True, scaleanchor="x", scaleratio=1))
    fig = go.Figure(traces)
    fig.update_layout(template="simple_white", height=720, title=title, uirevision=view,
                      legend=dict(orientation="h", y=1.02, x=0), **layout)
    return fig


def extend_data(view: str, k, t, max_history: int, trail: int):
    """``extendData`` payload appending points (k, t) to the 3 traces."""
    x, y, z = _xyz(view, k)
    n = len(t)
    cur = slice(max(0, n - 1), n)
    data = {
        "x": [list(x), list(x), list(x[cur])],
        "y": [list(y), list(y), list(y[cur])],
        "marker.color": [list(t), ["red"] * n, ["black"] * len(x[cur])],
    }
    if z is not None:
        data["z"] = [list(z), list(z), list(z[cur])]
    # plotly.js extendTraces: maxPoints must have the same keys as the update, one value per trace
    max_points = {key: [max_history, trail, 1] for key in data}
    return [data, [0, 1, 2], max_points]

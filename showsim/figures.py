"""Plotly figures for a :class:`showsim.loaders.Trajectory`.

All functions are pure (Trajectory + options -> go.Figure) so they are used both
by the Dash app and by the ``plot_traj.py`` command-line exporter.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .loaders import Trajectory

AXES = {"kx": 0, "ky": 1, "kz": 2}
PLANES = {"kx-ky": ("kx", "ky"), "kx-kz": ("kx", "kz"), "ky-kz": ("ky", "kz")}
COLOR_BY = {
    "time": "Time (s)",
    "readout": "Readout #",
    "sample": "Sample in readout",
    "none": None,
}
TEMPLATE = "simple_white"


def _message_figure(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(size=16), x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_layout(template=TEMPLATE, xaxis_visible=False, yaxis_visible=False, height=500)
    return fig


def empty_figure(text: str = "Load a .seq or .pkl file") -> go.Figure:
    return _message_figure(text)


# --------------------------------------------------------------------------- #
# Selection / decimation
# --------------------------------------------------------------------------- #

def select_adc(traj: Trajectory, readout_range=None, time_range=None, max_points: int | None = None):
    """Boolean mask of ADC samples within ``readout_range`` (inclusive) and ``time_range`` [s],
    thinned to at most ``max_points`` samples (uniform stride). Returns indices."""
    mask = np.ones(traj.t_adc.size, dtype=bool)
    if readout_range is not None:
        lo, hi = readout_range
        mask &= (traj.readout >= lo) & (traj.readout <= hi)
    if time_range is not None:
        lo, hi = time_range
        mask &= (traj.t_adc >= lo) & (traj.t_adc <= hi)
    idx = np.flatnonzero(mask)
    if max_points and idx.size > max_points:
        idx = idx[:: int(np.ceil(idx.size / max_points))]
    return idx


def _select_full(traj: Trajectory, t_lo, t_hi, max_points):
    if traj.k_full is None or traj.t_full is None or traj.k_full.size == 0:
        return None
    idx = np.flatnonzero((traj.t_full >= t_lo) & (traj.t_full <= t_hi))
    if max_points and idx.size > max_points:
        idx = idx[:: int(np.ceil(idx.size / max_points))]
    return idx


def _sample_in_readout(traj: Trajectory, idx):
    starts = np.searchsorted(traj.readout, traj.readout[idx], side="left")
    return idx - starts


def _color_values(traj: Trajectory, idx, color_by: str):
    if color_by == "time":
        return traj.t_adc[idx]
    if color_by == "readout":
        return traj.readout[idx]
    if color_by == "sample":
        return _sample_in_readout(traj, idx)
    return None


def _hover(traj: Trajectory, idx):
    custom = np.column_stack([traj.t_adc[idx] * 1e3, traj.readout[idx], _sample_in_readout(traj, idx)])
    template = (
        "kx=%{customdata[3]:.1f}  ky=%{customdata[4]:.1f}  kz=%{customdata[5]:.1f} 1/m<br>"
        "t=%{customdata[0]:.3f} ms<br>readout %{customdata[1]:.0f}, sample %{customdata[2]:.0f}"
        "<extra></extra>"
    )
    custom = np.column_stack([custom, traj.k_adc[idx]])
    return custom, template


def _marker(traj, idx, color_by, size):
    values = _color_values(traj, idx, color_by)
    if values is None:
        return dict(size=size, color="#1f77b4")
    return dict(
        size=size,
        color=values,
        colorscale="Turbo",
        colorbar=dict(title=COLOR_BY[color_by]),
        showscale=True,
    )


# --------------------------------------------------------------------------- #
# Trajectory figures
# --------------------------------------------------------------------------- #

def kspace_2d(
    traj: Trajectory,
    plane: str = "kx-ky",
    color_by: str = "time",
    readout_range=None,
    max_points: int = 200_000,
    marker_size: float = 3,
    show_full: bool = False,
    connect: bool = False,
) -> go.Figure:
    """2D projection of the ADC samples (optionally with the full gradient trajectory)."""
    a, b = PLANES[plane]
    ia, ib = AXES[a], AXES[b]
    idx = select_adc(traj, readout_range=readout_range, max_points=max_points)
    if idx.size == 0:
        return _message_figure("No ADC samples in the selected range")

    fig = go.Figure()
    if show_full:
        t_lo, t_hi = traj.t_adc[idx[0]], traj.t_adc[idx[-1]]
        if readout_range is None:
            t_lo, t_hi = -np.inf, np.inf
        fidx = _select_full(traj, t_lo, t_hi, max_points)
        if fidx is not None and fidx.size:
            fig.add_trace(go.Scattergl(
                x=traj.k_full[fidx, ia], y=traj.k_full[fidx, ib], mode="lines",
                line=dict(color="rgba(120,120,120,0.5)", width=1), name="gradient trajectory",
                hoverinfo="skip",
            ))

    custom, template = _hover(traj, idx)
    fig.add_trace(go.Scattergl(
        x=traj.k_adc[idx, ia], y=traj.k_adc[idx, ib],
        mode="lines+markers" if connect else "markers",
        line=dict(width=1, color="rgba(31,119,180,0.4)"),
        marker=_marker(traj, idx, color_by, marker_size),
        customdata=custom, hovertemplate=template, name="ADC samples",
    ))
    # Frame the ADC samples (spoilers in the gradient trajectory go much further out).
    def _range(v):
        lo, hi = float(v.min()), float(v.max())
        pad = 0.05 * max(hi - lo, 1.0)
        return [lo - pad, hi + pad]

    fig.update_layout(
        template=TEMPLATE, height=750,
        xaxis=dict(title=f"{a} (1/m)", zeroline=True, range=_range(traj.k_adc[idx, ia])),
        yaxis=dict(title=f"{b} (1/m)", zeroline=True, scaleanchor="x", scaleratio=1,
                   range=_range(traj.k_adc[idx, ib])),
        legend=dict(orientation="h", y=1.02, x=0),
        title=_title(traj, idx),
        uirevision=f"{traj.path}|{plane}",  # keep zoom when changing colour / readouts
    )
    return fig


def kspace_3d(
    traj: Trajectory,
    color_by: str = "time",
    readout_range=None,
    max_points: int = 50_000,
    marker_size: float = 2,
    connect: bool = False,
) -> go.Figure:
    """3D scatter of the ADC samples."""
    idx = select_adc(traj, readout_range=readout_range, max_points=max_points)
    if idx.size == 0:
        return _message_figure("No ADC samples in the selected range")
    custom, template = _hover(traj, idx)
    fig = go.Figure(go.Scatter3d(
        x=traj.k_adc[idx, 0], y=traj.k_adc[idx, 1], z=traj.k_adc[idx, 2],
        mode="lines+markers" if connect else "markers",
        line=dict(width=1, color="rgba(31,119,180,0.4)"),
        marker=_marker(traj, idx, color_by, marker_size),
        customdata=custom, hovertemplate=template,
    ))
    fig.update_layout(
        template=TEMPLATE, height=800, title=_title(traj, idx),
        scene=dict(xaxis_title="kx (1/m)", yaxis_title="ky (1/m)", zaxis_title="kz (1/m)", aspectmode="data"),
        uirevision=traj.path,
    )
    return fig


def kspace_vs_time(
    traj: Trajectory,
    readout_range=None,
    max_points: int = 200_000,
    show_full: bool = True,
) -> go.Figure:
    """kx, ky, kz as a function of time (ADC samples as markers, full trajectory as lines)."""
    idx = select_adc(traj, readout_range=readout_range, max_points=max_points)
    if idx.size == 0:
        return _message_figure("No ADC samples in the selected range")
    fig = go.Figure()
    colors = {"kx": "#1f77b4", "ky": "#d62728", "kz": "#2ca02c"}
    t_lo, t_hi = traj.t_adc[idx[0]], traj.t_adc[idx[-1]]
    fidx = _select_full(traj, t_lo, t_hi, max_points) if show_full else None
    for name, i in AXES.items():
        if fidx is not None and fidx.size:
            fig.add_trace(go.Scattergl(
                x=traj.t_full[fidx], y=traj.k_full[fidx, i], mode="lines",
                line=dict(color=colors[name], width=1), opacity=0.5,
                name=f"{name} (gradients)", legendgroup=name, hoverinfo="skip",
            ))
        fig.add_trace(go.Scattergl(
            x=traj.t_adc[idx], y=traj.k_adc[idx, i], mode="markers",
            marker=dict(size=3, color=colors[name]), name=f"{name} (ADC)", legendgroup=name,
        ))
    fig.update_layout(
        template=TEMPLATE, height=600, title=_title(traj, idx),
        xaxis_title="Time (s)", uirevision=traj.path,
        # frame the ADC samples (spoilers in the gradient trajectory go much further out)
        yaxis=dict(title="k (1/m)", range=[float(traj.k_adc[idx].min()) * 1.1 - 1, float(traj.k_adc[idx].max()) * 1.1 + 1]),
    )
    return fig


def _title(traj: Trajectory, idx) -> str:
    shown = f"{idx.size:,} / {traj.t_adc.size:,} ADC samples shown"
    return f"{traj.name}  <span style='font-size:12px;color:gray'>({shown})</span>"


# --------------------------------------------------------------------------- #
# Gradient / RF waveforms (Pulseq only)
# --------------------------------------------------------------------------- #

def pulseq_waveforms(traj: Trajectory, time_range) -> go.Figure:
    """Gradient (and RF magnitude) waveforms of a .seq file inside ``time_range`` [s]."""
    from plotly.subplots import make_subplots

    seq = traj.source
    if seq is None:
        return _message_figure("Waveforms are only available for Pulseq .seq files")
    wave, *_ = seq.waveforms_and_times(append_RF=True, time_range=list(time_range))
    labels = ["Gx", "Gy", "Gz"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=["RF |B1| (Hz)"] + [f"{l} (Hz/m)" for l in labels])
    if len(wave) > 3 and wave[3] is not None and np.size(wave[3]):
        fig.add_trace(go.Scattergl(x=np.real(wave[3][0]), y=np.abs(wave[3][1]), mode="lines", name="RF"), row=1, col=1)
    for i, label in enumerate(labels):
        w = wave[i]
        if w is not None and np.size(w):
            fig.add_trace(go.Scattergl(x=w[0], y=w[1], mode="lines", name=label), row=i + 2, col=1)
    fig.update_layout(template=TEMPLATE, height=850, showlegend=False, uirevision=traj.path)
    fig.update_xaxes(title_text="Time (s)", row=4, col=1)
    return fig

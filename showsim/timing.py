"""Timing analysis of cardiac-triggered segmented IR (LGE) sequences.

Ported from the former Streamlit pages: per-line acquisition time, recovery
duration (RD, time between inversions) and longitudinal magnetization model.
Works on an ``MRzeroCore.Sequence`` (pickled .pkl, or a .seq imported with MRzero).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TEMPLATE = "simple_white"


class TimingAnalysis:
    """Lazy wrapper around :class:`utils.RecoMRzero.RecoMRzero` for one sequence."""

    def __init__(self, seq0):
        from utils.RecoMRzero import RecoMRzero

        self.seq0 = seq0
        self.reco = RecoMRzero(seq0)
        self.df: pd.DataFrame = self.reco.get_reco_dataframe().dropna(subset=["Time"])
        self._mz_inputs = None

    def mz_inputs(self):
        """(TI [s], readout_times [s], trigger_times [s], default readout flip angle [deg])."""
        if self._mz_inputs is None:
            import torch
            from utils.correct_mrzero_seq import get_IR, get_TI_from_seq

            seq0 = self.seq0.cpu() if hasattr(self.seq0, "cpu") else self.seq0
            TI = get_TI_from_seq(seq0).mean().item()
            readout_times = self.reco.get_timing_matrix().unique().cpu().numpy()
            readout_times = readout_times[~np.isnan(readout_times)]
            trigger_times, _ = get_IR(seq0)
            fa = [torch.rad2deg(r.pulse.angle).item() for r in seq0 if r.adc_usage.sum() > 0][0]
            self._mz_inputs = (TI, readout_times, np.asarray(trigger_times), fa)
        return self._mz_inputs


def _kspace_map(df, values, colorbar_title, hover_label, marker_size, cmin=None, cmax=None):
    fig = go.Figure(go.Scattergl(
        x=df.Lin, y=df.Par, mode="markers",
        marker=dict(size=marker_size, color=values, colorscale="Jet",
                    colorbar=dict(title=colorbar_title), cmin=cmin, cmax=cmax),
        customdata=np.asarray(values),
        hovertemplate=f"Line: %{{x}}<br>Partition: %{{y}}<br>{hover_label}: %{{customdata:.3f}}<extra></extra>",
    ))
    fig.update_layout(template=TEMPLATE, height=750, xaxis_title="Line", yaxis_title="Partition")
    return fig


def acquisition_timeline(ta: TimingAnalysis, marker_size=6) -> go.Figure:
    """k-space map (line x partition) coloured by acquisition time relative to the first line."""
    df = ta.df
    t = df.Time - df.Time.min()
    return _kspace_map(df, t, "Time (s)", "Time (s)", marker_size)


def recovery_duration_map(ta: TimingAnalysis, marker_size=6, crange_ms=None) -> go.Figure:
    """k-space map coloured by the recovery duration (ms) of each line."""
    df = ta.df
    rd_ms = df.RD * 1e3
    cmin, cmax = crange_ms if crange_ms else (None, None)
    return _kspace_map(df, rd_ms, "Time between<br>triggers (ms)", "RD (ms)", marker_size, cmin, cmax)


def recovery_duration_hist(ta: TimingAnalysis, x_range=None) -> go.Figure:
    """Histogram of the per-line recovery durations (s)."""
    rd = ta.df.RD.dropna()
    fig = go.Figure(go.Histogram(x=rd, nbinsx=50))
    fig.update_layout(
        template=TEMPLATE, height=600, bargap=0.1,
        xaxis=dict(title="Recovery duration (s)", range=list(x_range) if x_range else None),
        yaxis_title="Number of lines",
    )
    return fig


def parse_species(text: str) -> dict[str, float]:
    """Parse ``"myocardium=1.0, scar=0.4"`` or ``"1.0, 0.4"`` into ``{name: T1 [s]}``."""
    out = {}
    for i, item in enumerate(p.strip() for p in (text or "").replace(";", ",").split(",")):
        if not item:
            continue
        if "=" in item:
            name, value = item.split("=", 1)
            out[name.strip()] = float(value)
        else:
            out[f"Species {chr(65 + i)}"] = float(item)
    return out


def magnetization_figure(
    ta: TimingAnalysis, T1_dict: dict, flip_angle: float, do_SPPRESS=True, reordering="Centric",
    correction="None", t_a=None, alpha_b=None,
):
    """Mz(t) for each T1 species. Returns (figure, info message)."""
    from utils.optimized_pulse import find_1_optimal_pulse, find_corrupted_shot, series_Mz_1FA_SPPRESS

    TI, readout_times, trigger_times, _ = ta.mz_inputs()
    msg = f"TI = {TI * 1e3:.1f} ms, {len(trigger_times)} inversions, {len(readout_times)} readouts."
    corrupted = np.zeros(len(trigger_times), dtype=bool)
    if correction in ("Custom pulse", "One optimized pulse"):
        corrupted = find_corrupted_shot(np.diff(trigger_times), tolerance=0.15, precision=5e-2)
        msg += f" {int(np.sum(corrupted))} corrupted shots out of {len(trigger_times)}."
    if correction == "One optimized pulse":
        t_a, alpha_b = find_1_optimal_pulse(trigger_times, readout_times, TI)  # one (t_a, alpha_b) per corrupted shot
        for i, (ta_i, ab_i) in enumerate(zip(t_a, alpha_b)):
            msg += f" Shot {i}: t_a = {ta_i * 1e3:.1f} ms, alpha_b = {ab_i:.1f} deg."
    elif correction != "Custom pulse" or t_a is None or alpha_b is None:
        t_a, alpha_b = None, None

    fig = go.Figure(go.Scattergl(x=readout_times, y=np.zeros_like(readout_times), mode="markers",
                                 marker=dict(size=3, color="gray"), name="Readouts"))
    for name, T1 in T1_dict.items():
        t, mz, tc, mzc = series_Mz_1FA_SPPRESS(
            TI, T1, flip_angle, readout_times, trigger_times,
            corrupted_shots=np.where(corrupted)[0], t_a=t_a, alpha_b=alpha_b,
            do_SPPRESS=do_SPPRESS, reordering=reordering,
        )
        fig.add_trace(go.Scattergl(x=t, y=mz, mode="lines", name=f"{name} (T1={T1} s)"))
        fig.add_trace(go.Scattergl(x=tc, y=mzc, mode="markers", name=f"{name} centre"))
    fig.update_layout(template=TEMPLATE, height=600, xaxis_title="Time (s)",
                      yaxis_title="Mz (a.u.)")
    return fig, msg

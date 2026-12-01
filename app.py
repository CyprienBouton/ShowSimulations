"""ShowSimulations: Dash app to inspect MR sequences (Pulseq .seq / MRzero .pkl).

Usage (from WSL, in the ShowSimulations conda env)::

    python app.py [FOLDER_OR_FILE] [--port 8050]

then open http://localhost:8050 in a browser and click "Browse…" to pick a file with
the system file explorer. Files are read directly from disk (no browser upload);
Windows paths such as ``C:\\Users\\...`` are accepted.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import traceback

import threading

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from showsim import animation, figures, timing  # noqa: E402
from showsim.loaders import (  # noqa: E402
    _LRU,
    _key,
    get_mrzero_sequence,
    get_trajectory,
    list_sequence_files,
    normalize_path,
)
from showsim.filedialog import ask_open_file  # noqa: E402
from showsim.stream import PulseqStream, TrajectoryStream  # noqa: E402

_stream_cache = _LRU(2)


def get_stream(path):
    """Readout-by-readout access to a file: .seq streamed with pypulseq, .pkl from memory."""
    path = normalize_path(path)
    if path.lower().endswith(".seq"):
        return _stream_cache.get(_key(path), lambda: PulseqStream(path))
    return _stream_cache.get(_key(path), lambda: TrajectoryStream(get_trajectory(path)))


# Animation state lives on the server: the app is local and single-user, and this keeps the
# position consistent when timer ticks overlap (a browser-side store could be stale).
ANIM = {"key": None, "animator": None, "cursor": 0, "playing": False, "lock": threading.Lock()}
SPEEDS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]

# --------------------------------------------------------------------------- #
# Layout helpers
# --------------------------------------------------------------------------- #

CARD = {"border": "1px solid #ddd", "borderRadius": "6px", "padding": "10px 14px", "marginBottom": "10px",
        "background": "#fafafa"}
ROW = {"display": "flex", "gap": "18px", "alignItems": "flex-end", "flexWrap": "wrap"}
SIDEBAR = {"width": "290px", "flexShrink": 0}
LABEL = {"fontWeight": 600, "fontSize": "13px", "marginTop": "10px", "display": "block"}
SHOW, HIDE = {"display": "block"}, {"display": "none"}


def labelled(label, component):
    return html.Div([html.Label(label, style=LABEL), component])


def safe(n_outputs_error):
    """Decorator: on exception, log the traceback and return an error message instead of crashing.

    ``n_outputs_error(msg)`` builds the callback's outputs for an error message.
    """
    def deco(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except PreventUpdate:
                raise
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                return n_outputs_error(f"{type(exc).__name__}: {exc}")
        return wrapper
    return deco


def error_box(msg):
    return html.Pre(msg, style={"color": "#a40000", "whiteSpace": "pre-wrap", "margin": 0})


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

def build_app(start_path: str) -> Dash:
    app = Dash(__name__, title="ShowSimulations")

    trajectory_controls = html.Div(id="traj-controls", children=[
        labelled("Plane (2D)", dcc.Dropdown(list(figures.PLANES), "kx-ky", id="plane", clearable=False)),
        labelled("Colour by", dcc.Dropdown(
            [{"label": v or "nothing", "value": k} for k, v in figures.COLOR_BY.items()],
            "time", id="color-by", clearable=False)),
        labelled("Readouts shown", dcc.RangeSlider(
            0, 1, 1, value=[0, 1], id="readout-range", marks=None,
            tooltip={"placement": "bottom", "always_visible": True})),
        labelled("Max points plotted", dcc.Input(id="max-points", type="number", value=200_000,
                                                 min=1000, step=1000, debounce=True, style={"width": "100%"})),
        labelled("Marker size", dcc.Slider(1, 10, 1, value=3, id="marker-size")),
        dcc.Checklist(
            id="traj-options",
            options=[{"label": " overlay gradient trajectory (2D, k(t))", "value": "full"},
                     {"label": " connect consecutive samples", "value": "connect"}],
            value=["full"], style={"marginTop": "10px", "fontSize": "13px"}),
    ])

    waveform_controls = html.Div(id="wave-controls", style=HIDE, children=[
        labelled("Window start (ms)", dcc.Input(id="wave-start", type="number", value=0, debounce=True,
                                                style={"width": "100%"})),
        labelled("Window length (ms)", dcc.Input(id="wave-length", type="number", value=50, min=0.01,
                                                 debounce=True, style={"width": "100%"})),
        html.Div("Pulseq .seq files only.", style={"fontSize": "12px", "color": "gray", "marginTop": "8px"}),
    ])

    lge_controls = html.Div(id="lge-controls", style=HIDE, children=[
        labelled("View", dcc.Dropdown(
            ["Acquisition timeline", "Recovery durations", "Recovery durations histogram",
             "Longitudinal magnetization"], "Acquisition timeline", id="lge-view", clearable=False)),
        html.Div(id="lge-rd-controls", children=[
            dcc.Checklist(id="lge-fix-range", options=[{"label": " fix RD range", "value": "fix"}],
                          value=["fix"], style={"marginTop": "10px", "fontSize": "13px"}),
            labelled("RD range (s)", dcc.RangeSlider(0, 5, 0.1, value=[0.4, 2.0], id="lge-rd-range", marks=None,
                                                     tooltip={"placement": "bottom", "always_visible": True})),
        ]),
        html.Div(id="lge-mz-controls", children=[
            labelled("T1 species (name=T1 in s, ...)", dcc.Input(
                id="mz-species", value="myocardium=1.0, scar=0.4, blood=1.6", debounce=True,
                style={"width": "100%"})),
            labelled("Flip angle (deg, empty = from sequence)", dcc.Input(
                id="mz-fa", type="number", debounce=True, style={"width": "100%"})),
            labelled("Reordering", dcc.Dropdown(["Centric", "Linear"], "Centric", id="mz-reorder",
                                                clearable=False)),
            labelled("Correction", dcc.Dropdown(["None", "Custom pulse", "One optimized pulse"], "None",
                                                id="mz-correction", clearable=False)),
            labelled("Custom t_a (s)", dcc.Input(id="mz-ta", type="number", value=0.1, step=0.001,
                                                 debounce=True, style={"width": "100%"})),
            labelled("Custom alpha_b (deg)", dcc.Input(id="mz-alpha", type="number", value=90, step=1,
                                                       debounce=True, style={"width": "100%"})),
            dcc.Checklist(id="mz-sppress", options=[{"label": " SPPRESS", "value": "on"}], value=["on"],
                          style={"marginTop": "10px", "fontSize": "13px"}),
        ]),
        html.Div("Uses MRzero (slower for .seq: imported with MRzeroCore).",
                 style={"fontSize": "12px", "color": "gray", "marginTop": "8px"}),
    ])

    anim_controls = html.Div(id="anim-controls", style=HIDE, children=[
        labelled("View", dcc.Dropdown(animation.VIEWS, "3D", id="anim-view-select", clearable=False)),
        labelled("Readouts", dcc.RadioItems(
            [{"label": " " + v, "value": k} for k, v in animation.READOUT_MODES.items()], "all",
            id="anim-readouts", style={"fontSize": "13px"})),
        dcc.Checklist(id="anim-first-sample",
                      options=[{"label": " only the first sample of each readout", "value": "first"}],
                      value=[], style={"marginTop": "10px", "fontSize": "13px"}),
        labelled("Speed (points per frame)", dcc.Dropdown(SPEEDS, 50, id="anim-speed", clearable=False)),
        labelled("Frame interval (ms)", dcc.Slider(50, 1000, 50, value=200, id="anim-interval-ms",
                                                   marks={50: "50", 500: "500", 1000: "1000"})),
        labelled("Points kept on screen", dcc.Input(id="anim-history", type="number", value=100_000,
                                                    min=1000, step=1000, debounce=True, style={"width": "100%"})),
        html.Div("Only the points shown are computed: the sequence is read as the animation goes. "
                 "Step buttons move by one frame (= speed points) and work while paused.",
                 style={"fontSize": "12px", "color": "gray", "marginTop": "8px"}),
    ])

    button = {"fontSize": "16px", "minWidth": "44px", "height": "34px"}
    anim_view = html.Div(id="anim-view", style=HIDE, children=[
        html.Div(style={**ROW, "alignItems": "center", "margin": "8px 0"}, children=[
            html.Button("⏮", id="anim-reset", n_clicks=0, title="Back to start", style=button),
            html.Button("◀", id="anim-back", n_clicks=0, title="One frame back", style=button),
            html.Button("▶ Play", id="anim-play", n_clicks=0, title="Play / pause",
                        style={**button, "minWidth": "90px"}),
            html.Button("▶|", id="anim-fwd", n_clicks=0, title="One frame forward", style=button),
            html.Span(id="anim-status", style={"fontSize": "13px", "fontFamily": "monospace"}),
        ]),
        dcc.Graph(id="anim-graph", figure=figures.empty_figure("Load a file, then press Play"),
                  config={"displaylogo": False}),
        dcc.Interval(id="anim-interval", interval=200, disabled=True),
    ])

    app.layout = html.Div(style={"fontFamily": "system-ui, sans-serif", "margin": "12px 18px"}, children=[
        dcc.Store(id="current-file"),
        html.H2("ShowSimulations", style={"margin": "0 0 8px 0"}),
        html.Div(style=CARD, children=[
            html.Div(style={**ROW, "alignItems": "center"}, children=[
                html.Button("📂 Browse…", id="browse-btn", n_clicks=0,
                            title="Open a .seq / .pkl file with the file explorer",
                            style={"fontSize": "15px", "padding": "6px 14px", "fontWeight": 600}),
                html.Div(style={"flex": "1 1 420px"}, children=[
                    dcc.Input(id="folder", value=start_path or "", debounce=True,
                              placeholder="…or paste a file / folder path (C:\\… or /mnt/c/…) and press Enter",
                              style={"width": "100%"}),
                ]),
                html.Button("Scan", id="scan-btn", n_clicks=0, title="List the .seq / .pkl files of this folder"),
            ]),
            html.Div(style={**ROW, "marginTop": "6px"}, children=[
                html.Div(style={"flex": "1 1 420px"}, children=[
                    dcc.Dropdown(id="file-select", placeholder="Files in this folder", optionHeight=30),
                ]),
                html.Button("Load", id="load-btn", n_clicks=0),
            ]),
            dcc.Loading(html.Div(id="status", style={"marginTop": "8px", "fontSize": "13px"})),
        ]),
        html.Div(style={"display": "flex", "gap": "16px"}, children=[
            html.Div(style={**SIDEBAR, **CARD},
                     children=[trajectory_controls, waveform_controls, lge_controls, anim_controls]),
            html.Div(style={"flex": 1, "minWidth": 0}, children=[
                dcc.Tabs(id="tab", value="2d", children=[
                    dcc.Tab(label="k-space 2D", value="2d"),
                    dcc.Tab(label="k-space 3D", value="3d"),
                    dcc.Tab(label="k(t)", value="kt"),
                    dcc.Tab(label="Step by step", value="anim"),
                    dcc.Tab(label="Gradient waveforms", value="wave"),
                    dcc.Tab(label="LGE timing", value="lge"),
                ]),
                html.Div(id="main-view", children=[
                    html.Div(id="plot-msg", style={"fontSize": "13px", "margin": "6px 0"}),
                    dcc.Loading(dcc.Graph(id="graph", figure=figures.empty_figure(),
                                          config={"displaylogo": False,
                                                  "toImageButtonOptions": {"format": "png", "scale": 2}})),
                ]),
                anim_view,
            ]),
        ]),
    ])

    # ---------------------------------------------------------------- files
    @app.callback(
        Output("file-select", "options"), Output("file-select", "value"), Output("status", "children",
                                                                                 allow_duplicate=True),
        Input("scan-btn", "n_clicks"), Input("folder", "value"),
        prevent_initial_call="initial_duplicate",
    )
    @safe(lambda msg: ([], None, error_box(msg)))
    def scan(_, folder):
        if not folder:
            return [], None, "Click 📂 Browse… to open a .seq or .pkl file."
        folder_n = normalize_path(folder)
        if not os.path.exists(folder_n):
            return [], None, error_box(f"Path does not exist: {folder_n}")
        if os.path.isfile(folder_n):
            # a file was chosen: offer the other sequences of the same folder, select this one
            base = os.path.dirname(folder_n)
            files = sorted(os.path.join(base, f) for f in os.listdir(base)
                           if f.lower().endswith((".seq", ".pkl")))
            value = folder_n
        else:
            base = folder_n
            files = list_sequence_files(folder_n)
            value = None
        options = [{"label": os.path.relpath(f, base), "value": f} for f in files]
        return options, value, f"{len(files)} .seq/.pkl file(s) in {base}"

    @app.callback(
        Output("folder", "value"), Output("status", "children", allow_duplicate=True),
        Input("browse-btn", "n_clicks"), State("folder", "value"),
        prevent_initial_call=True,
    )
    @safe(lambda msg: (no_update, error_box("Could not open the file explorer: " + msg)))
    def browse(_, current):
        # The dialog opens on this computer (the server is local), in front of the browser.
        path = ask_open_file(normalize_path(current) if current else None)
        if not path:
            raise PreventUpdate  # cancelled
        return path, no_update

    @app.callback(
        Output("current-file", "data"), Output("status", "children", allow_duplicate=True),
        Output("readout-range", "max"), Output("readout-range", "value"),
        Output("wave-start", "value"),
        Input("load-btn", "n_clicks"), Input("file-select", "value"),
        prevent_initial_call=True,
    )
    @safe(lambda msg: (None, error_box(msg), no_update, no_update, no_update))
    def load(_, path):
        if not path:
            raise PreventUpdate
        stream = get_stream(path)  # cheap index only: k-space is computed when a view needs it
        shots = len(animation.shot_starts(stream.t_readout))
        info = (f"readouts: {stream.n_readouts:,} | shots: {shots:,} | "
                f"ADC samples: {int(stream.n_samples.sum()):,} | duration: {stream.duration:.3f} s")
        last = max(stream.n_readouts - 1, 1)
        kind = "pulseq" if isinstance(stream, PulseqStream) else "mrzero"
        status = html.Span([html.B(f"Loaded {os.path.basename(path)}"), f" ({kind})  —  {info}"])
        wave_start = round(float(stream.t_readout[0]) * 1e3 - 5, 2) if stream.n_readouts else 0
        return path, status, last, [0, last], max(wave_start, 0)

    # ---------------------------------------------------------------- control visibility
    @app.callback(
        Output("traj-controls", "style"), Output("wave-controls", "style"), Output("lge-controls", "style"),
        Output("anim-controls", "style"), Output("main-view", "style"), Output("anim-view", "style"),
        Input("tab", "value"),
    )
    def toggle_controls(tab):
        anim = tab == "anim"
        return (SHOW if tab in ("2d", "3d", "kt") else HIDE, SHOW if tab == "wave" else HIDE,
                SHOW if tab == "lge" else HIDE, SHOW if anim else HIDE, HIDE if anim else SHOW,
                SHOW if anim else HIDE)

    @app.callback(
        Output("lge-rd-controls", "style"), Output("lge-mz-controls", "style"), Input("lge-view", "value"),
    )
    def toggle_lge(view):
        return (SHOW if view.startswith("Recovery") else HIDE, SHOW if view.startswith("Longitudinal") else HIDE)

    # ---------------------------------------------------------------- main plot
    @app.callback(
        Output("graph", "figure"), Output("plot-msg", "children"),
        Input("current-file", "data"), Input("tab", "value"),
        Input("plane", "value"), Input("color-by", "value"), Input("readout-range", "value"),
        Input("max-points", "value"), Input("marker-size", "value"), Input("traj-options", "value"),
        Input("wave-start", "value"), Input("wave-length", "value"),
        Input("lge-view", "value"), Input("lge-fix-range", "value"), Input("lge-rd-range", "value"),
        Input("mz-species", "value"), Input("mz-fa", "value"), Input("mz-reorder", "value"),
        Input("mz-correction", "value"), Input("mz-ta", "value"), Input("mz-alpha", "value"),
        Input("mz-sppress", "value"),
    )
    @safe(lambda msg: (figures.empty_figure("Error, see message above"), error_box(msg)))
    def update_graph(path, tab, plane, color_by, readout_range, max_points, marker_size, traj_opts,
                     wave_start, wave_length, lge_view, lge_fix, rd_range, species, fa, reorder,
                     correction, t_a, alpha_b, sppress):
        if tab == "anim":
            raise PreventUpdate  # handled by the animation callback
        if not path:
            return figures.empty_figure(), ""
        max_points = int(max_points or 200_000)
        traj_opts = traj_opts or []

        if tab in ("2d", "3d", "kt"):
            traj = get_trajectory(path)
            rr = tuple(readout_range) if readout_range else None
            if tab == "2d":
                fig = figures.kspace_2d(traj, plane, color_by, rr, max_points, marker_size,
                                        show_full="full" in traj_opts, connect="connect" in traj_opts)
            elif tab == "3d":
                fig = figures.kspace_3d(traj, color_by, rr, min(max_points, 100_000), marker_size,
                                        connect="connect" in traj_opts)
            else:
                fig = figures.kspace_vs_time(traj, rr, max_points, show_full="full" in traj_opts)
            return fig, ""

        if tab == "wave":
            traj = get_trajectory(path)
            t0 = (wave_start or 0) * 1e-3
            fig = figures.pulseq_waveforms(traj, (t0, t0 + (wave_length or 50) * 1e-3))
            return fig, ""

        # LGE timing
        ta = _timing_analysis(path)
        if lge_view == "Acquisition timeline":
            return timing.acquisition_timeline(ta, marker_size=6), ""
        if lge_view == "Recovery durations":
            crange = [v * 1e3 for v in rd_range] if lge_fix else None
            return timing.recovery_duration_map(ta, marker_size=6, crange_ms=crange), ""
        if lge_view == "Recovery durations histogram":
            return timing.recovery_duration_hist(ta, rd_range if lge_fix else None), ""
        T1s = timing.parse_species(species)
        if not T1s:
            return figures.empty_figure("Enter at least one T1 species"), ""
        if fa is None:
            fa = ta.mz_inputs()[3]
        fig, msg = timing.magnetization_figure(ta, T1s, fa, do_SPPRESS=bool(sppress), reordering=reorder,
                                               correction=correction, t_a=t_a, alpha_b=alpha_b)
        return fig, msg

    # ---------------------------------------------------------------- step-by-step animation
    @app.callback(
        Output("anim-interval", "interval"), Input("anim-interval-ms", "value"),
    )
    def set_interval(ms):
        return int(ms or 200)

    @app.callback(
        Output("anim-graph", "figure"), Output("anim-graph", "extendData"), Output("anim-status", "children"),
        Output("anim-interval", "disabled"), Output("anim-play", "children"),
        Input("anim-interval", "n_intervals"), Input("anim-play", "n_clicks"), Input("anim-fwd", "n_clicks"),
        Input("anim-back", "n_clicks"), Input("anim-reset", "n_clicks"),
        Input("current-file", "data"), Input("tab", "value"), Input("anim-view-select", "value"),
        Input("anim-readouts", "value"), Input("anim-first-sample", "value"),
        State("anim-speed", "value"), State("anim-history", "value"),
    )
    @safe(lambda msg: (no_update, no_update, error_box(msg), True, "▶ Play"))
    def animate(_tick, _play, _fwd, _back, _reset, path, tab, view, readouts, first_sample, speed, history):
        trig = ctx.triggered_id
        if not path:
            raise PreventUpdate
        tick = trig == "anim-interval"
        # timer ticks are skipped while a frame is being computed; user actions wait for it
        if not ANIM["lock"].acquire(blocking=not tick, timeout=-1 if tick else 30):
            raise PreventUpdate
        try:
            def out(fig=no_update, extend=no_update, status=no_update):
                playing = ANIM["playing"]
                return fig, extend, status, not playing, "⏸ Pause" if playing else "▶ Play"

            if tab != "anim":  # leaving the tab pauses the animation
                ANIM["playing"] = False
                return out()
            if tick and not ANIM["playing"]:  # a tick that was already queued when pausing
                return out()

            speed = int(speed or 50)
            history = int(history or 100_000)
            key = (path, readouts, bool(first_sample))
            if ANIM["key"] != key:
                ANIM.update(key=key, cursor=0, playing=False,
                            animator=animation.Animator(get_stream(path), bool(first_sample), readouts))
                trig = "rebuild"
            anim = ANIM["animator"]
            cursor = ANIM["cursor"]

            def redraw(new_cursor):
                ANIM["cursor"] = new_cursor
                k, t, _, _ = anim.points(max(0, new_cursor - history), new_cursor)
                fig = animation.base_figure(view, anim.stream.duration, k, t, anim.trail,
                                            title=os.path.basename(path))
                return out(fig=fig, status=anim.describe(new_cursor))

            if trig in ("rebuild", "current-file", "anim-view-select", "tab"):
                ANIM["playing"] = False
                return redraw(cursor)
            if trig == "anim-reset":
                ANIM["playing"] = False
                return redraw(0)
            if trig == "anim-back":
                ANIM["playing"] = False
                return redraw(max(0, cursor - speed))
            if trig == "anim-play":
                ANIM["playing"] = not ANIM["playing"]
                if ANIM["playing"] and cursor >= anim.total:  # replay from the start
                    return redraw(0)
                return out(status=anim.describe(cursor))

            # one frame forward (timer tick or step button): only the new points are sent
            new_cursor = min(anim.total, cursor + speed)
            if new_cursor == cursor:
                ANIM["playing"] = False
                return out(status=anim.describe(cursor) + "  ·  end")
            k, t, _, _ = anim.points(cursor, new_cursor)
            ANIM["cursor"] = new_cursor
            if new_cursor >= anim.total:
                ANIM["playing"] = False
            return out(extend=animation.extend_data(view, k, t, history, anim.trail),
                       status=anim.describe(new_cursor))
        finally:
            ANIM["lock"].release()

    return app


_timing_cache: dict = {}


def _timing_analysis(path):
    from showsim.loaders import _key

    key = _key(path)
    if key not in _timing_cache:
        _timing_cache.clear()
        _timing_cache[key] = timing.TimingAnalysis(get_mrzero_sequence(path))
    return _timing_cache[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=None,
                        help="optional folder to scan or file to open (otherwise use the Browse button)")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true", help="Dash debug mode (auto-reload on code change)")
    args = parser.parse_args()

    app = build_app(args.path)
    print(f"\n  ShowSimulations running at http://localhost:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

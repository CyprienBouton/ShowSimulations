"""Native "Open file" dialog, opened by the (local) server.

* WSL or Windows: Windows Explorer dialog through ``powershell.exe``; the selected
  ``C:\\...`` path is converted to ``/mnt/c/...`` under WSL.
* Other Linux / macOS: tkinter dialog.

The last folder used is remembered in ``~/.config/showsimulations.json``.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import shutil
import subprocess

CONFIG = os.path.join(os.path.expanduser("~"), ".config", "showsimulations.json")
FILTER = "Sequences (*.seq;*.pkl)|*.seq;*.pkl|Pulseq (*.seq)|*.seq|MRzero pickle (*.pkl)|*.pkl|All files (*.*)|*.*"


def last_folder() -> str | None:
    try:
        with open(CONFIG) as f:
            folder = json.load(f).get("last_folder")
        return folder if folder and os.path.isdir(folder) else None
    except (OSError, ValueError):
        return None


def remember_folder(path: str) -> None:
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    try:
        os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
        with open(CONFIG, "w") as f:
            json.dump({"last_folder": folder}, f)
    except OSError:
        pass


def _is_wsl() -> bool:
    return "microsoft" in platform.release().lower() and shutil.which("powershell.exe") is not None


def _to_windows(path: str) -> str:
    if path and _is_wsl():
        try:
            return subprocess.run(["wslpath", "-w", path], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return path or ""


def _to_local(path: str) -> str:
    if path and _is_wsl():
        return subprocess.run(["wslpath", "-u", path], capture_output=True, text=True, check=True).stdout.strip()
    return path


def _windows_dialog(initial_dir: str) -> str | None:
    initial = initial_dir.replace("'", "''")
    script = f"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form -Property @{{TopMost = $true; ShowInTaskbar = $false}}
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Title = 'ShowSimulations - open a sequence'
$d.Filter = '{FILTER}'
if ('{initial}' -ne '' -and (Test-Path -LiteralPath '{initial}')) {{ $d.InitialDirectory = '{initial}' }}
if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {{ [Console]::Out.Write($d.FileName) }}
$owner.Dispose()
"""
    encoded = base64.b64encode(script.encode("utf-16-le")).decode()
    exe = "powershell.exe" if shutil.which("powershell.exe") else "powershell"
    out = subprocess.run([exe, "-NoProfile", "-STA", "-NonInteractive", "-EncodedCommand", encoded],
                         capture_output=True, timeout=600)
    path = out.stdout.decode("utf-8", errors="replace").strip().lstrip("\ufeff")
    return path or None


def _tk_dialog(initial_dir: str) -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="ShowSimulations - open a sequence", initialdir=initial_dir or None,
        filetypes=[("Sequences", "*.seq *.pkl"), ("All files", "*")])
    root.destroy()
    return path or None


def ask_open_file(initial: str | None = None) -> str | None:
    """Open the native dialog and return the chosen file as a local path (``None`` if cancelled)."""
    folder = initial if initial and os.path.isdir(initial) else (
        os.path.dirname(initial) if initial and os.path.exists(initial) else last_folder())
    if _is_wsl() or os.name == "nt":
        path = _windows_dialog(_to_windows(folder or ""))
        path = _to_local(path) if path else None
    else:
        path = _tk_dialog(folder or "")
    if path:
        remember_folder(path)
    return path

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

from piper_dagger.config import MonitorConfig, MonitorTargetConfig

logger = logging.getLogger("piper_dagger.monitor")

SPARK = "▁▂▃▄▅▆▇█"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def fmt_dur(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "--"
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return f"{d}d {h:02d}h {m:02d}m"
    if h > 0:
        return f"{h:02d}h {m:02d}m"
    return f"{m:02d}m {s:02d}s"


def fmt_age(iso_str: str | None) -> str:
    if not iso_str:
        return "--"
    try:
        dt = datetime.datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        delta = max(0.0, (datetime.datetime.now(datetime.timezone.utc) - dt).total_seconds())
        if delta < 60:
            return f"{int(delta)}s ago"
        if delta < 3600:
            return f"{int(delta // 60)}m ago"
        return f"{delta / 3600:.1f}h ago"
    except Exception:
        return "--"


def fmt_live_uptime(started_at: str | None, fallback_elapsed: float | None) -> str:
    if started_at:
        try:
            dt = datetime.datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            delta = max(0.0, (datetime.datetime.now(datetime.timezone.utc) - dt).total_seconds())
            return fmt_dur(delta)
        except Exception:
            pass
    return fmt_dur(fallback_elapsed)


def query_local_telemetry(status_file: str) -> dict[str, Any]:
    out: dict[str, Any] = {"ts": time.time(), "ok": True}
    try:
        q = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            .strip()
            .splitlines()[0]
        )
        p = [x.strip() for x in q.split(",")]
        out["gpu"] = {
            "name": p[0].replace("NVIDIA ", ""),
            "util": float(p[1]),
            "vram_used": round(float(p[2]) / 1024.0, 1),
            "vram_tot": round(float(p[3]) / 1024.0, 1),
            "temp": float(p[4]),
            "pwr": float(p[5]),
            "pwr_lim": float(p[6]),
        }
    except Exception:
        out["gpu"] = {}

    status_path = Path(status_file)
    try:
        disk_root = status_path.parent if status_path.parent.exists() else Path.cwd()
        out["ssd_free"] = round(shutil.disk_usage(disk_root).free / (1024**3), 0)
    except Exception:
        out["ssd_free"] = 0

    st = None
    if status_path.is_file():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            st = None
    out["status"] = st
    out["pids"] = [int(st["pid"])] if isinstance(st, dict) and st.get("pid") else []
    out["ram_used"], out["ram_tot"] = 0, 0
    return out


class LocalTelemetryPoller:
    def __init__(self, target: MonitorTargetConfig, interval_s: float) -> None:
        self.target = target
        self.interval_s = max(0.25, float(interval_s))
        self.lock = threading.Lock()
        self.latest: dict[str, Any] | None = None
        self.conn_status = "starting..."
        self.frame_count = 0
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self.run_loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def snapshot(self) -> tuple[dict[str, Any] | None, str, int]:
        with self.lock:
            return self.latest, self.conn_status, self.frame_count

    def run_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            data = query_local_telemetry(self.target.status_file)
            with self.lock:
                self.latest = data
                self.conn_status = "live" if data.get("status") else "waiting for status.json"
                self.frame_count += 1
            sleep_s = self.interval_s - (time.monotonic() - t0)
            if sleep_s > 0.02:
                self.stop_event.wait(sleep_s)


def build_colab_stream_code(status_file: str, interval_s: float, max_ticks: int = 0) -> str:
    return (
        "import json, os, shutil, subprocess, time\n"
        f"_interval = {float(interval_s)!r}\n"
        f"_max_ticks = {int(max_ticks)!r}\n"
        f"_local_p = {status_file!r}\n"
        "_i = 0\n"
        "_ram, _ssd, _pids = (0, 0), 0, []\n"
        "while True:\n"
        "    _t0 = time.monotonic()\n"
        "    _i += 1\n"
        "    out = {'ts': time.time(), 'ok': True, 'seq': _i}\n"
        "    try:\n"
        "        q = subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit', '--format=csv,noheader,nounits'], text=True, timeout=3).strip().splitlines()[0]\n"
        "        p = [x.strip() for x in q.split(',')]\n"
        "        out['gpu'] = {'name': p[0].replace('NVIDIA ', ''), 'util': float(p[1]), 'vram_used': round(float(p[2])/1024.0, 1), 'vram_tot': round(float(p[3])/1024.0, 1), 'temp': float(p[4]), 'pwr': float(p[5]), 'pwr_lim': float(p[6])}\n"
        "    except Exception as e:\n"
        "        out['gpu_err'] = str(e)\n"
        "    if _i == 1 or _i % 4 == 0:\n"
        "        try:\n"
        "            mem = subprocess.check_output(['free', '-m'], text=True, timeout=2).splitlines()[1].split()\n"
        "            _ram = (round(float(mem[2])/1024.0, 0), round(float(mem[1])/1024.0, 0))\n"
        "            _ssd = round(shutil.disk_usage(os.path.dirname(_local_p) or '.').free / (1024**3), 0)\n"
        "        except Exception:\n"
        "            pass\n"
        "    out['ram_used'], out['ram_tot'] = _ram\n"
        "    out['ssd_free'] = _ssd\n"
        "    st = None\n"
        "    if os.path.exists(_local_p):\n"
        "        try:\n"
        "            st = json.loads(open(_local_p, 'r', encoding='utf-8').read())\n"
        "        except Exception:\n"
        "            pass\n"
        "    out['pids'] = [int(st['pid'])] if isinstance(st, dict) and st.get('pid') else []\n"
        "    out['status'] = st\n"
        "    print('JSON_PAYLOAD:' + json.dumps(out), flush=True)\n"
        "    if _max_ticks > 0 and _i >= _max_ticks:\n"
        "        break\n"
        "    _sleep = _interval - (time.monotonic() - _t0)\n"
        "    if _sleep > 0.02:\n"
        "        time.sleep(_sleep)\n"
    )


def render_card(
    target: MonitorTargetConfig,
    data: dict[str, Any] | None,
    conn_status: str,
    frame_count: int,
    ui_tick: int,
    interval_s: float,
) -> Any:
    from rich import box
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    def sparkline(values: list[float], width: int = 16) -> Text:
        if not values:
            return Text("--", style="dim")
        vals = values[-width:]
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 1e-9)
        out = Text()
        for v in vals:
            idx = max(0, min(len(SPARK) - 1, int(round((v - lo) / span * (len(SPARK) - 1)))))
            frac = (v - lo) / span
            style = "yellow" if frac > 0.66 else ("bright_cyan" if frac > 0.33 else "bright_green")
            out.append(SPARK[idx], style=style)
        return out

    def hbar(pct: float, width: int, fill_style: str, char_on: str = "━", char_off: str = "━") -> Text:
        pct = max(0.0, min(100.0, pct))
        n = int(round(pct / 100.0 * width))
        t = Text()
        t.append(char_on * n, style=f"bold {fill_style}")
        t.append(char_off * (width - n), style="grey27")
        return t

    accent = target.accent
    now_hms = datetime.datetime.now().strftime("%H:%M:%S")
    tag = target.colab_session or target.backend
    title = f"[bold {accent}]{target.title}[/] [dim]| {tag}[/]"
    subtitle = f"[dim]{target.display_dir} | {interval_s:g}s | #{frame_count} {now_hms}[/]"

    if not data or not data.get("ok"):
        spin = SPINNER[ui_tick % len(SPINNER)]
        msg = (data or {}).get("error") or conn_status
        st_color = "red" if (data and not data.get("ok")) else "yellow"
        return Panel(
            Text(f" {spin} {msg}", style=f"bold {st_color}"),
            title=title,
            subtitle=subtitle,
            border_style=st_color,
            box=box.ROUNDED,
            padding=(1, 1),
        )

    st = data.get("status") or {}
    gpu = data.get("gpu") or {}
    pids = data.get("pids") or []
    running = bool(pids)
    state = str(st.get("state", "idle"))
    step = int(st.get("step", 0))
    warming = step == 0 or state == "initializing"
    spin = SPINNER[ui_tick % len(SPINNER)]

    if state == "completed":
        badge = Text(" OK DONE ", style="bold black on bright_green")
    elif running and state.startswith("saving"):
        badge = Text(f" {spin} {state.upper()} ", style="bold black on bright_yellow")
    elif running:
        badge = Text(f" {spin} TRAINING ", style="bold black on bright_green")
    else:
        badge = Text(" STOPPED ", style="bold white on red")

    top = Text()
    top.append_text(badge)
    top.append(f"  PID {pids[0] if pids else '--'}", style="white")
    top.append("  |  ", style="dim")
    top.append(gpu.get("name", st.get("gpu_name", "GPU")), style=f"bold {accent}")
    top.append("  |  ", style="dim")
    top.append(f"Up {fmt_live_uptime(st.get('started_at'), st.get('elapsed_sec'))}", style="white")
    top.append("  |  ", style="dim")
    top.append(f"Sync {fmt_age(st.get('updated_at'))}", style="bright_white")

    tot_steps = int(st.get("total_steps", target.default_total_steps))
    ep_steps = int(st.get("steps_per_epoch", target.default_steps_per_ep))
    ep_tot = int(st.get("epochs_total", 7))
    ep_f = float(st.get("epoch_float", 0.0))
    cur_ep = min(ep_tot, int(step // max(1, ep_steps)) + (0 if (step > 0 and step % ep_steps == 0) else 1))
    in_ep = ep_steps if (step > 0 and step % ep_steps == 0) else (step % max(1, ep_steps))
    pct_tot = 100.0 * step / max(1, tot_steps)
    pct_ep = 100.0 * in_ep / max(1, ep_steps)

    bar_tot = Text()
    bar_tot.append(f"{'TOTAL':<7}", style="bold white")
    bar_tot.append_text(hbar(pct_tot, 26, target.bar_style))
    bar_tot.append(f" {pct_tot:5.1f}%  {step:,}/{tot_steps:,}", style="white")
    bar_tot.append(f"  Ep {ep_f:.2f}/{ep_tot}", style=f"bold {accent}")

    bar_ep = Text()
    bar_ep.append(f"{f'EP {cur_ep}':<7}", style="bold white")
    bar_ep.append_text(hbar(pct_ep, 26, "bright_green" if pct_ep >= 99.9 else "bright_yellow"))
    bar_ep.append(f" {pct_ep:5.1f}%  {in_ep:,}/{ep_steps:,}", style="white")
    bar_ep.append(f"  ETA {'--' if warming else fmt_dur(st.get('eta_next_epoch_sec'))}", style="bright_yellow")

    mt = Table(box=None, show_header=False, padding=(0, 1), pad_edge=False, expand=True)
    mt.add_column("k1", style="dim", width=8, no_wrap=True)
    mt.add_column("v1", ratio=3, no_wrap=True)
    mt.add_column("k2", style="dim", width=7, no_wrap=True)
    mt.add_column("v2", ratio=2, no_wrap=True)

    lv = None if warming else st.get("loss")
    le = None if warming else st.get("loss_ema")
    lm = None if warming else st.get("loss_min")
    gn = None if warming else st.get("grad_norm")
    lr = None if warming else st.get("lr")
    ed = None if warming else st.get("ema_decay")
    sps = None if warming else st.get("samples_per_sec")
    dts = None if warming else (st.get("step_sec_ema") or st.get("step_sec"))

    loss_cell = (
        Text("warming...", style="yellow")
        if lv is None
        else Text(f"{lv:.5f}  EMA {le:.5f}  Min {lm:.5f}", style="bright_green")
    )
    spd_cell = Text("warming...", style="yellow") if sps is None else Text(f"{sps:.2f} samp/s ({dts:.2f}s)", style="bright_green")
    opt_cell = Text("--", style="dim") if gn is None else Text(f"{gn:.3f}  LR {lr:.2e}  d {ed:.3f}", style="white")
    cov = st.get("coverage") or {}
    cov_txt = (
        f"IV {cov.get('iv_passes', 0):.2f}x | Anc {cov.get('anchor_passes', 0):.2f}x"
        if target.scheme == "B"
        else f"Human {cov.get('human_passes', 0):.2f}x"
    )
    trend_cell = sparkline(st.get("loss_history") or [], width=16) + Text(f"  {cov_txt}", style="bright_white")

    mt.add_row("Loss", loss_cell, "Speed", spd_cell)
    mt.add_row("GradNorm", opt_cell, "ETA", Text("--" if warming else fmt_dur(st.get("eta_total_sec")), style="bright_white"))
    mt.add_row("Trend", trend_cell, "Seen", Text(f"{int(st.get('samples_seen', 0)):,} samp", style="white"))

    sep = Text("─" * 72, style="grey27")
    footer = Text(
        f"> step {step:,}/{tot_steps:,} (ep {ep_f:.2f}/{ep_tot})  [{conn_status}]",
        style="grey70",
    )
    return Panel(
        Group(top, Text(""), bar_tot, bar_ep, sep, mt, sep, footer),
        title=title,
        subtitle=subtitle,
        border_style=accent,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def run_monitor(cfg: MonitorConfig, *, scheme: str = "all", once: bool = False) -> None:
    from rich.columns import Columns
    from rich.console import Console
    from rich.live import Live

    keys = list(cfg.targets.keys()) if scheme == "all" else [scheme]
    missing = [k for k in keys if k not in cfg.targets]
    if missing:
        raise ValueError(f"Unknown monitor scheme(s): {', '.join(missing)}; available: {', '.join(cfg.targets)}")

    console = Console(no_color=os.environ.get("NO_COLOR") is not None)
    if once:
        cards = []
        for k in keys:
            t = cfg.targets[k]
            data = query_local_telemetry(t.status_file)
            cards.append(render_card(t, data, "snapshot", 1, 0, cfg.interval_s))
        console.print(cards[0] if len(cards) == 1 else Columns(cards, equal=True, expand=True))
        return

    pollers = {k: LocalTelemetryPoller(cfg.targets[k], cfg.interval_s) for k in keys}
    for poller in pollers.values():
        poller.start()

    ui_tick = 0
    refresh_dt = max(0.25, min(0.5, cfg.interval_s))
    try:
        with Live(console=console, refresh_per_second=4, screen=False) as live:
            while True:
                ui_tick += 1
                cards = []
                for k in keys:
                    data, conn_st, fcnt = pollers[k].snapshot()
                    cards.append(render_card(cfg.targets[k], data, conn_st, fcnt, ui_tick, cfg.interval_s))
                live.update(cards[0] if len(cards) == 1 else Columns(cards, equal=True, expand=True))
                time.sleep(refresh_dt)
    except KeyboardInterrupt:
        pass
    finally:
        for poller in pollers.values():
            poller.stop()

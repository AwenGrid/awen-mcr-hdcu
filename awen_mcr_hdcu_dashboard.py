"""
awen_mcr_hdcu_dashboard.py
==========================
Awen Grid -- MCR-HDCU 3D Topological Phase Engine real-time dashboard.

Bridges the verified 3D GPU NVRTC Hopfion Phase Engine (`Script/rhc_qte_hopfion_3d.py`
+ `Script/qte_mcr_hdcu_phase_engine_kernel.cu`) directly into the PyQt6 + VisPy +
pyqtgraph live telemetry dashboard:
  - Panel 1: Leech Lattice HUD + Live 3D GPU Hopfion core point cloud, centroid,
             trajectory trail, and 3D Lost-2 asymmetric thrust vector
  - Panel 2: Phase Engine 5-step animator + live 3D topological readout (B_S3, R*, v_drift)
  - Panel 3: Impedance Monitor bound to real-time |Im(psi)|/|psi|, m_eff(t),
             Dedekind Friction Index F_eta, and 31/24 Toggle Torque readouts
  - Panel 4: Difference-7 Toggle Power graph + live 3D centroid drift telemetry
  - Controls: Observer 7.5D slider / 31/24 Toggle / Pea Threshold lights /
              Dynamic eta_tax Throttle (0.96 Hold <-> 1.00 Zero-Inertia) /
              3D Directional Thrust Vector Steering (+Z, +X, +Y, Oblique 3D, OFF) /
              Flight Frequency Mode (7.83 Hz / 434 Hz / 1260 Hz) / Run / Reset / Record

Stack: PyQt6 + VisPy + pyqtgraph + PyTorch/CuPy NVRTC + imageio.

F5 from IDLE 3.11 or `py -3.11 awen_mcr_hdcu_dashboard.py`.

Author: Erydir Ceisiwr + Lumos Aureon  (Awen Grid)
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

# Backend selection BEFORE any vispy import
from vispy import use as vispy_use
vispy_use("pyqt6")

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QGridLayout, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QFrame, QSizePolicy,
)

import pyqtgraph as pg
from vispy import scene
from vispy.scene import visuals

# Pull our local MCR-HDCU libraries
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
import awen_quaternion_core as aqc
import awen_mcr_hdcu as mcr

# Optional: 3D GPU NVRTC Hopfion Phase Engine (Script/rhc_qte_hopfion_3d.py)
QTE3D_OK = False
qte3d = None
for _cand in (
    os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "Script")),
    os.path.abspath(os.path.join(_THIS_DIR, "..", "Script")),
    os.path.abspath(os.path.join(_THIS_DIR, "Script")),
    os.path.abspath(os.path.join(os.getcwd(), "Script")),
):
    if os.path.isfile(os.path.join(_cand, "rhc_qte_hopfion_3d.py")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        try:
            import rhc_qte_hopfion_3d as qte3d
            import torch
            QTE3D_OK = bool(torch.cuda.is_available())
        except Exception as _exc:
            print(f"[dashboard] 3D GPU engine import warning: {_exc}")
            QTE3D_OK = False
        break

# Optional: video recording
IMAGEIO_OK = False
try:
    import imageio
    IMAGEIO_OK = True
except ImportError:
    print("[dashboard] imageio not installed; recording disabled.")


FLIGHT_MODES = [
    ("1260 Hz Transit", 1260.0),
    ("434 Hz Idle", 434.0),
    ("7.83 Hz Telluric", 7.83),
]

THRUST_PRESETS = {
    "OFF": (0.0, 0.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "+X": (1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "3D": (-1.0, -1.0, -1.0),
}


# ============================================================================
#  AWEN GRID PALETTE
# ============================================================================
COLOR_BG_HEX     = "#000004"
COLOR_PANEL_HEX  = "#0a0a14"
COLOR_GOLD_HEX   = "#f7a93b"
COLOR_BLUE_HEX   = "#4d9eff"
COLOR_LION_HEX   = "#ffe694"
COLOR_TEXT_HEX   = "#e0d8c4"
COLOR_GREEN_HEX  = "#5dc26b"
COLOR_AMBER_HEX  = "#e7b94f"
COLOR_RED_HEX    = "#e35b5b"
COLOR_GRID_HEX   = "#1f1f2c"

def hex_rgba(h, a=1.0):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, a)


# ============================================================================
#  LEECH LATTICE  -- 24-cell vertex set (visualization)
# ============================================================================
def leech_24cell_vertices():
    """
    Return the 24 vertices of the regular 24-cell polytope in 4D, each at
    permutations of (+/-1, +/-1, 0, 0).  This is a visualization-grade
    surrogate for Lambda_24 -- it has the right vertex count and high
    symmetry, suitable for a real-time 3D HUD.
    """
    verts = []
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0.0, 0.0, 0.0, 0.0]
                    v[i] = float(si)
                    v[j] = float(sj)
                    verts.append(tuple(v))
    # Deduplicate (each (i,j) and (j,i) generates the same vertex pairs)
    verts = list(set(verts))
    verts.sort()
    return np.array(verts[:24], dtype=np.float64)


def project_4d_to_3d(verts_4d, drop_axis=3):
    """Orthogonal projection: drop one coordinate axis."""
    keep = [a for a in range(4) if a != drop_axis]
    return verts_4d[:, keep]


# ============================================================================
#  SIMULATION STATE  (Single-Quaternion Reference + Live 3D GPU Hopfion Engine)
# ============================================================================
class PhaseEngineSim:
    """
    Holds and advances both the scalar/quaternionic MCR-HDCU state and the
    live 3D GPU-accelerated Hopfion lattice (`MCRHDCUPhaseEngine`).
    """
    HISTORY_SIZE = 600     # 10 seconds of history at 60 fps
    TRAIL_SIZE = 180       # 3D HUD core centroid trajectory trail

    def __init__(self, grid_side=64, steps_per_tick=4, enable_3d=True, device="cuda:0"):
        self.grid_side = int(grid_side)
        self.steps_per_tick = int(steps_per_tick)
        self.device = device
        self.engine_3d = None
        self.backend_3d = "CPU fallback (no CUDA)"
        self.r_core_3d = 16.0 if self.grid_side <= 64 else 20.0

        if enable_3d and QTE3D_OK and qte3d is not None:
            try:
                self.engine_3d = qte3d.MCRHDCUPhaseEngine(
                    D=self.grid_side, H=self.grid_side, W=self.grid_side, device=device
                )
                self.backend_3d = self.engine_3d.backend_name
            except Exception as exc:
                print(f"[dashboard] 3D GPU engine init failed ({exc}); using scalar fallback.")
                self.engine_3d = None

        self.reset()

    def reset(self):
        self.tick = 0
        self.psi = aqc.make_quaternion(1.0, 0.5, 0.3, 0.2)
        self.psi /= aqc.norm(self.psi)
        self.Q_obs = aqc.make_quaternion(0.8, 0.1, 0.4, 0.3)
        self.Q_obs /= aqc.norm(self.Q_obs)
        self.observer_blend = 0.5    # 0 = all past, 1 = all future
        self.toggle_engaged = True
        self.flight_mode_idx = 0     # 1260 Hz Transit

        # Dynamic Sprint 2/3 impedance & 3D asymmetric thrust state
        self.eta_tax = 1.00          # Zero-Inertia Transit default (0.96 = Hold Lock)
        self.thrust_preset = "+Z"
        self.thrust_mag = mcr.LOST_2_FRACTION
        self.thrust_dir = THRUST_PRESETS[self.thrust_preset]

        # Time-series ring buffers
        self.hist_imp = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_meff = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_tog = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_tog_mean = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_zcore = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_idx = 0
        self.toggle_running_sum = 0.0
        self.toggle_running_n = 0

        # Lost-2 direction (3D unit vector)
        self.lost_2_dir = np.array([0.0, 0.0, 1.0, 0.0])

        # Live 3D observables & HUD trail
        c_mid = 0.5 * (self.grid_side - 1)
        self.obs_3d = {
            "b_s3": 0.0,
            "r_star": 0.0,
            "core_peak": 0.0,
            "fold_coh": 0.0,
            "x_core": c_mid,
            "y_core": c_mid,
            "z_core": c_mid,
            "eta_tax": self.eta_tax,
            "m_eff": self.compute_m_eff(),
            "f_eta": self.compute_f_eta(),
        }
        self.prev_centroid = (c_mid, c_mid, c_mid)
        self.cum_disp = [0.0, 0.0, 0.0]
        self.v_drift = 0.0
        self.trail_pts = []

        if self.engine_3d is not None:
            self.engine_3d.init_hopfion(cell_size=self.grid_side, r_core=self.r_core_3d)
            self.engine_3d.set_eta(self.eta_tax)
            self.engine_3d.set_thrust_direction(self.thrust_dir, magnitude=self.thrust_mag)
            self.obs_3d = self.engine_3d.evaluate_observables()
            self.prev_centroid = (
                self.obs_3d["x_core"],
                self.obs_3d["y_core"],
                self.obs_3d["z_core"],
            )
            self.trail_pts = [self._grid_to_hud(self.prev_centroid)]

    def compute_m_eff(self):
        return (1.0 - float(self.eta_tax)) * 0.25

    def compute_f_eta(self):
        frac = max(0.0, min(1.0, (float(self.eta_tax) - 0.96) / 0.04))
        return mcr.FOLD_OP_CALIBRATED + (1.0 - mcr.FOLD_OP_CALIBRATED) * frac

    def set_eta(self, eta_val):
        self.eta_tax = max(0.96, min(1.00, float(eta_val)))
        if self.engine_3d is not None:
            self.engine_3d.set_eta(self.eta_tax)

    def set_thrust_preset(self, preset_key):
        if preset_key not in THRUST_PRESETS:
            return
        self.thrust_preset = preset_key
        self.thrust_dir = THRUST_PRESETS[preset_key]
        mag = 0.0 if preset_key == "OFF" else self.thrust_mag
        if self.engine_3d is not None:
            self.engine_3d.set_thrust_direction(self.thrust_dir, magnitude=mag)

    def _grid_to_hud(self, xyz):
        """Maps 3D lattice coordinates [0, side) into [-0.95, +0.95]^3 inside the 24-cell HUD."""
        scale = 1.9 / float(self.grid_side)
        return [
            (xyz[0] - 0.5 * (self.grid_side - 1)) * scale,
            (xyz[1] - 0.5 * (self.grid_side - 1)) * scale,
            (xyz[2] - 0.5 * (self.grid_side - 1)) * scale,
        ]

    def sample_3d_core_cloud(self, max_points=320):
        """
        Extracts a compact GPU-subsampled 3D point cloud of the live Hopfion core
        (`1 - <Psi, Psi_vac> > 0.45`) mapped into HUD coordinates [-0.95, +0.95]^3.
        """
        if self.engine_3d is None:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

        import torch
        psi = self.engine_3d.current_in
        bg = torch.tensor(self.engine_3d.psi_vac, device=psi.device, dtype=torch.float32)
        dens = 1.0 - (psi * bg).sum(dim=-1)
        idx = torch.nonzero(dens > 0.45, as_tuple=False)
        n_pts = int(idx.shape[0])
        if n_pts == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

        if n_pts > max_points:
            stride = max(1, n_pts // max_points)
            idx = idx[::stride][:max_points]

        vals = dens[idx[:, 0], idx[:, 1], idx[:, 2]].clamp(0.45, 2.0)
        vals_np = vals.detach().cpu().numpy()
        idx_np = idx.detach().cpu().numpy()  # columns: (z, y, x)

        scale = 1.9 / float(self.grid_side)
        half = 0.5 * (self.grid_side - 1)
        pts = np.empty((len(idx_np), 3), dtype=np.float32)
        pts[:, 0] = (idx_np[:, 2] - half) * scale  # x
        pts[:, 1] = (idx_np[:, 1] - half) * scale  # y
        pts[:, 2] = (idx_np[:, 0] - half) * scale  # z

        # Color ramp: deep blue outer shell -> Lion gold core center
        t = np.clip((vals_np - 0.45) / 1.55, 0.0, 1.0).astype(np.float32)
        colors = np.empty((len(idx_np), 4), dtype=np.float32)
        colors[:, 0] = 0.30 + 0.70 * t
        colors[:, 1] = 0.62 + 0.28 * t
        colors[:, 2] = 1.00 - 0.65 * t
        colors[:, 3] = 0.35 + 0.55 * t
        return pts, colors

    def step(self):
        # 1. Advance legacy single-quaternion MCR-HDCU state
        self.psi = mcr.phase_engine_step(self.psi, self.Q_obs)

        if self.toggle_engaged:
            torque = mcr.toggle_31_24(self.tick) * 0.01
            tilt = aqc.make_quaternion(
                math.cos(torque / 2), math.sin(torque / 2), 0.0, 0.0
            )
            self.psi = aqc.quat_mul(tilt, self.psi)
            n = aqc.norm(self.psi)
            if n > 1e-12:
                self.psi /= n

        # 2. Advance live 3D GPU Hopfion Phase Engine
        if self.engine_3d is not None:
            mag = 0.0 if self.thrust_preset == "OFF" else self.thrust_mag
            self.engine_3d.set_eta(self.eta_tax)
            self.engine_3d.set_thrust_direction(self.thrust_dir, magnitude=mag)
            for _ in range(self.steps_per_tick):
                self.engine_3d.step(lambda_c=0.30, kappa_h=250.0)
            self.obs_3d = self.engine_3d.evaluate_observables()

            curr_c = (
                self.obs_3d["x_core"],
                self.obs_3d["y_core"],
                self.obs_3d["z_core"],
            )
            dx, dy, dz = qte3d._unwrap_vec3(
                curr_c, self.prev_centroid, self.grid_side, self.grid_side, self.grid_side
            )
            self.cum_disp[0] += dx
            self.cum_disp[1] += dy
            self.cum_disp[2] += dz
            self.v_drift = math.sqrt(dx * dx + dy * dy + dz * dz) / max(self.steps_per_tick, 1)

            # Reset visual trail segment cleanly if the core wraps across the periodic T^3 boundary
            if (
                abs(curr_c[0] - self.prev_centroid[0]) > 0.4 * self.grid_side
                or abs(curr_c[1] - self.prev_centroid[1]) > 0.4 * self.grid_side
                or abs(curr_c[2] - self.prev_centroid[2]) > 0.4 * self.grid_side
            ):
                self.trail_pts = []
            self.prev_centroid = curr_c
            self.trail_pts.append(self._grid_to_hud(curr_c))
            if len(self.trail_pts) > self.TRAIL_SIZE:
                self.trail_pts.pop(0)
        else:
            self.obs_3d["eta_tax"] = self.eta_tax
            self.obs_3d["m_eff"] = self.compute_m_eff()
            self.obs_3d["f_eta"] = self.compute_f_eta()

        # Lost-2 vector direction for HUD overlay
        if self.thrust_preset != "OFF":
            tx, ty, tz = self.thrust_dir
            tn = math.sqrt(tx * tx + ty * ty + tz * tz)
            self.lost_2_dir = np.array([tx / tn, ty / tn, tz / tn, 0.0])
        else:
            angle = 2 * math.pi * self.observer_blend
            self.lost_2_dir = np.array([math.cos(angle), math.sin(angle), 0.0, 0.0])

        # Compute observables
        psi_norm = aqc.norm(self.psi)
        imag_part = math.sqrt(self.psi[1] ** 2 + self.psi[2] ** 2 + self.psi[3] ** 2)
        impedance = imag_part / max(psi_norm, 1e-12)
        toggle = mcr.toggle_31_24(self.tick)
        m_eff = self.obs_3d["m_eff"]

        # Running mean for toggle
        self.toggle_running_sum += toggle
        self.toggle_running_n += 1
        tog_mean = self.toggle_running_sum / self.toggle_running_n

        # Push to history rings
        self.hist_imp[self.hist_idx] = impedance
        self.hist_meff[self.hist_idx] = m_eff
        self.hist_tog[self.hist_idx] = toggle
        self.hist_tog_mean[self.hist_idx] = tog_mean
        self.hist_zcore[self.hist_idx] = self.cum_disp[2]
        self.hist_idx = (self.hist_idx + 1) % self.HISTORY_SIZE

        self.tick += 1
        return impedance, toggle, psi_norm

    def hist_unrolled(self, hist):
        """Return history in chronological order (oldest first)."""
        if self.tick < self.HISTORY_SIZE:
            return hist[:self.tick]
        return np.concatenate([hist[self.hist_idx:], hist[:self.hist_idx]])

    def toggle_running_mean(self):
        if self.toggle_running_n == 0:
            return 0.0
        return self.toggle_running_sum / self.toggle_running_n

    def pea_status(self):
        """Return one of 'red' / 'amber' / 'green' based on Pea threshold."""
        n = aqc.norm(self.psi)
        if n < mcr.PEA_THRESHOLD:
            return "red"
        if n < 1.66 * mcr.PEA_THRESHOLD:    # Test 6 measured safety margin
            return "amber"
        return "green"


# ============================================================================
#  MAIN DASHBOARD
# ============================================================================
class MCRHDCUDashboard(QMainWindow):
    def __init__(self, grid_side=64, preflight_status="UNCHECKED"):
        super().__init__()
        self.setWindowTitle("Awen Grid -- MCR-HDCU 3D Topological Phase Engine Dashboard")
        self.setStyleSheet(f"background-color: {COLOR_BG_HEX}; color: {COLOR_TEXT_HEX};")
        self.resize(1540, 940)

        # State
        self.preflight_status = preflight_status
        self.sim = PhaseEngineSim(grid_side=grid_side, steps_per_tick=4, enable_3d=True)
        self.running = True
        self.recording = False
        self._video_writer = None
        self._record_path = None
        self._record_count = 0
        self._record_t0 = None

        # FPS tracking
        self._frame_t = time.time()
        self._fps_history = []

        # Build UI
        central = QWidget()
        grid = QGridLayout(central)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(6)

        # Top row: Panel 1 Lattice + 3D Hopfion HUD (left), Panel 2 5-step animator (right)
        self.lattice_canvas = self._build_lattice_hud()
        self.fivestep_canvas = self._build_fivestep_animator()
        grid.addWidget(self.lattice_canvas.native, 0, 0)
        grid.addWidget(self.fivestep_canvas.native, 0, 1)

        # Middle row: Panel 3 Impedance + m_eff + Toggle Torque (left), Panel 4 Toggle Power (right)
        self.impedance_plot = self._build_impedance_plot()
        self.toggle_plot = self._build_toggle_plot()
        grid.addWidget(self.impedance_plot, 1, 0)
        grid.addWidget(self.toggle_plot, 1, 1)

        # Bottom row: control panel spanning both columns
        self.control_panel = self._build_control_panel()
        grid.addWidget(self.control_panel, 2, 0, 1, 2)

        # Set row stretch so visuals dominate
        grid.setRowStretch(0, 4)
        grid.setRowStretch(1, 2)
        grid.setRowStretch(2, 1)

        self.setCentralWidget(central)

        # Single-shot timer prevents Qt event-loop starvation on Windows/IDLE
        # (ensures clicks, sliders, and window close X are ALWAYS responsive)
        self._closing = False
        self._smoke_mode = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self.timer.start(25)

    # -------------------------------------------------- PANEL 1: LATTICE + 3D HOPFION HUD --
    def _build_lattice_hud(self):
        canvas = scene.SceneCanvas(keys=None, bgcolor=COLOR_BG_HEX, show=False)
        view = canvas.central_widget.add_view()
        view.camera = scene.TurntableCamera(fov=45, distance=4.0, azimuth=30, elevation=20)
        self.lattice_view = view

        # 24-cell nodes
        verts4d = leech_24cell_vertices()
        verts3d = project_4d_to_3d(verts4d, drop_axis=3)
        node_marker = visuals.Markers(parent=view.scene)
        node_marker.set_data(
            verts3d.astype(np.float32),
            face_color=hex_rgba(COLOR_LION_HEX, 0.75),
            size=9.0, edge_width=0.0,
        )

        # Edges between nearest-neighbour vertices (same 24-cell shell)
        edges = []
        for i in range(len(verts4d)):
            for j in range(i + 1, len(verts4d)):
                d = np.linalg.norm(verts4d[i] - verts4d[j])
                if abs(d - math.sqrt(2)) < 1e-6:
                    edges.append(verts3d[i]); edges.append(verts3d[j])
        if edges:
            edges = np.array(edges, dtype=np.float32)
            visuals.Line(
                pos=edges, color=hex_rgba(COLOR_BLUE_HEX, 0.22),
                connect="segments", method="gl", parent=view.scene)

        # Live 3D GPU Hopfion core point cloud + centroid + trajectory trail
        self.hopfion_core_markers = visuals.Markers(parent=view.scene)
        self.hopfion_core_markers.set_data(
            np.zeros((1, 3), dtype=np.float32),
            face_color=hex_rgba(COLOR_GOLD_HEX, 0.8), size=5.0, edge_width=0.0
        )
        self.hopfion_centroid_marker = visuals.Markers(parent=view.scene)
        self.hopfion_centroid_marker.set_data(
            np.zeros((1, 3), dtype=np.float32),
            face_color=hex_rgba(COLOR_LION_HEX, 1.0), size=14.0, edge_width=1.0,
            edge_color=hex_rgba(COLOR_GOLD_HEX, 1.0)
        )
        self.hopfion_trail_line = visuals.Line(
            pos=np.array([[0, 0, 0], [0, 0, 0.01]], dtype=np.float32),
            color=hex_rgba(COLOR_GREEN_HEX, 0.85), width=2.5,
            connect="strip", method="gl", parent=view.scene)

        # Lost-2 3D thrust vector arrow (gold line from centroid / origin)
        self.lattice_lost2_line = visuals.Line(
            pos=np.array([[0, 0, 0], [0, 0, 0.9]], dtype=np.float32),
            color=hex_rgba(COLOR_GOLD_HEX, 1.0), width=3.5,
            connect="strip", method="gl", parent=view.scene)

        # Title
        scene.Text(
            f"Leech Lattice HUD + Live {self.sim.grid_side}^3 GPU Hopfion Core & Lost-2 Thrust",
            color=COLOR_LION_HEX, font_size=10, pos=(15, 15),
            anchor_x="left", anchor_y="bottom", parent=canvas.scene)

        return canvas

    # -------------------------------------------------- PANEL 2: 5-STEP ANIMATOR --
    def _build_fivestep_animator(self):
        canvas = scene.SceneCanvas(keys=None, bgcolor=COLOR_BG_HEX, show=False)
        view = canvas.central_widget.add_view()
        view.camera = "panzoom"
        view.camera.aspect = 1
        view.camera.set_range(x=(-1, 6), y=(-2, 2))
        self.fivestep_view = view

        self.fivestep_markers = visuals.Markers(parent=view.scene)
        self.fivestep_lines = visuals.Line(
            color=hex_rgba(COLOR_BLUE_HEX, 0.4),
            connect="strip", method="gl", parent=view.scene)

        step_labels = ["input", "Propel", "Truncate", "Rivet", "Invert", "Crystal"]
        for i, lbl in enumerate(step_labels):
            scene.Text(
                lbl, color=COLOR_TEXT_HEX, font_size=8,
                pos=(i * 1.0, -1.6), anchor_x="center",
                anchor_y="top", parent=view.scene)

        scene.Text(
            "Phase Engine 5-Step Render + 3D Topological Invariant Monitor",
            color=COLOR_LION_HEX, font_size=10, pos=(15, 15),
            anchor_x="left", anchor_y="bottom", parent=canvas.scene)

        self.topo_overlay_text = scene.Text(
            "B_S3: --  |  R*: --  |  v_drift: --",
            color=COLOR_GOLD_HEX, font_size=9, pos=(15, 38),
            anchor_x="left", anchor_y="bottom", parent=canvas.scene)

        return canvas

    def _update_fivestep(self):
        """Re-render the 5-step pipeline for the current psi."""
        cycle = mcr.phase_engine_render(self.sim.psi)
        order = ["input", "1_propel", "2_truncate", "3_rivet", "4_invert", "5_crystallise"]
        positions = []
        sizes = []
        colors = []
        for i, k in enumerate(order):
            q = cycle[k]
            n = aqc.norm(q)
            # Show as point: x = step index, y = signed magnitude of (j,k) plane
            jk = math.sqrt(q[2]**2 + q[3]**2)
            phase = math.atan2(q[3], q[2]) if jk > 1e-12 else 0.0
            y = jk * math.sin(phase)
            positions.append([i * 1.0, y, 0.0])
            sizes.append(8 + n * 25)
            real_dom = abs(q[0]) >= math.sqrt(q[1]**2 + q[2]**2 + q[3]**2)
            colors.append(hex_rgba(COLOR_GOLD_HEX) if real_dom else hex_rgba(COLOR_BLUE_HEX))
        positions = np.array(positions, dtype=np.float32)
        self.fivestep_markers.set_data(
            positions, face_color=np.array(colors, dtype=np.float32),
            size=np.array(sizes, dtype=np.float32), edge_width=0.0)
        self.fivestep_lines.set_data(
            pos=positions, color=hex_rgba(COLOR_BLUE_HEX, 0.4))

    # -------------------------------------------------- PANEL 3: IMPEDANCE + m_eff + TOGGLE TORQUE --
    def _build_impedance_plot(self):
        pg.setConfigOption("background", COLOR_PANEL_HEX)
        pg.setConfigOption("foreground", COLOR_TEXT_HEX)
        plot = pg.PlotWidget(
            title="Impedance Monitor | m_eff=0.0000 | eta=1.0000 | Toggle Torque=+0.0000"
        )
        plot.setYRange(0.0, 1.05)
        plot.setLabel("left", "|Im(psi)|/|psi|", color=COLOR_GOLD_HEX)
        plot.setLabel("right", "m_eff & Toggle Torque", color=COLOR_GREEN_HEX)
        plot.setLabel("bottom", "tick")
        plot.showAxis("right")
        plot.showGrid(x=False, y=True, alpha=0.2)

        # Left-axis primary impedance curve
        plot.curve = plot.plot(pen=pg.mkPen(COLOR_GOLD_HEX, width=2), name="|Im(psi)|/|psi|")

        # Right-axis ViewBox for real-time m_eff (0..0.01) & Toggle Torque (~0.026)
        pi = plot.getPlotItem()
        right_vb = pg.ViewBox()
        right_vb.setYRange(-0.005, 0.045)
        pi.scene().addItem(right_vb)
        pi.getAxis("right").linkToView(right_vb)
        right_vb.setXLink(pi)

        plot.meff_curve = pg.PlotDataItem(
            pen=pg.mkPen(COLOR_GREEN_HEX, width=2.2), name="m_eff(t)"
        )
        plot.torque_mean_curve = pg.PlotDataItem(
            pen=pg.mkPen(COLOR_BLUE_HEX, width=1.8, style=Qt.PenStyle.DashLine),
            name="Toggle Torque",
        )
        right_vb.addItem(plot.meff_curve)
        right_vb.addItem(plot.torque_mean_curve)
        plot.right_vb = right_vb

        def _sync_views():
            right_vb.setGeometry(pi.vb.sceneBoundingRect())
            right_vb.linkedViewChanged(pi.vb, right_vb.XAxis)

        pi.vb.sigResized.connect(_sync_views)
        _sync_views()

        plot.setStyleSheet(f"border: 1px solid {COLOR_GRID_HEX};")
        return plot

    # -------------------------------------------------- PANEL 4: TOGGLE PLOT --
    def _build_toggle_plot(self):
        plot = pg.PlotWidget(title="31/24 Toggle Power (Difference-7) | <z_core>=--")
        plot.setYRange(-1.1, 1.1)
        plot.setLabel("left", "torque")
        plot.setLabel("bottom", "tick")
        plot.showGrid(x=False, y=True, alpha=0.2)
        plot.curve = plot.plot(pen=pg.mkPen(COLOR_BLUE_HEX, width=1))
        plot.mean_line = pg.InfiniteLine(
            pos=0.0262, angle=0,
            pen=pg.mkPen(COLOR_GOLD_HEX, width=2, style=Qt.PenStyle.DashLine))
        plot.addItem(plot.mean_line)
        plot.zero_line = pg.InfiniteLine(
            pos=0.0, angle=0, pen=pg.mkPen("#444444", width=1))
        plot.addItem(plot.zero_line)
        plot.setStyleSheet(f"border: 1px solid {COLOR_GRID_HEX};")
        return plot

    # -------------------------------------------------- CONTROL PANEL --
    def _build_control_panel(self):
        panel = QFrame()
        panel.setFrameShape(QFrame.Shape.StyledPanel)
        panel.setStyleSheet(f"background-color: {COLOR_PANEL_HEX};"
                            f" border: 1px solid {COLOR_GRID_HEX};")
        outer = QHBoxLayout(panel)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(14)
        font = QFont("Consolas", 9)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        # ---- Row 1: Observer 7.5D + Toggle + Pea Lights + Run/Reset/Record ----
        row1 = QHBoxLayout()
        row1.setSpacing(12)

        ob_box = QVBoxLayout()
        lbl = QLabel("Observer 7.5D  (past <-> future)")
        lbl.setFont(font); lbl.setStyleSheet(f"color: {COLOR_LION_HEX};")
        ob_box.addWidget(lbl)
        self.slider_observer = QSlider(Qt.Orientation.Horizontal)
        self.slider_observer.setRange(0, 100); self.slider_observer.setValue(50)
        self.slider_observer.setStyleSheet(f"""
            QSlider::groove:horizontal {{ height:4px; background:#1f1f2c; border-radius:2px; }}
            QSlider::handle:horizontal {{ background:{COLOR_LION_HEX}; width:14px;
                margin:-6px 0; border-radius:7px; border:1px solid white; }}
            QSlider::sub-page:horizontal {{ background:{COLOR_LION_HEX}; border-radius:2px; }}
        """)
        self.slider_observer.valueChanged.connect(self._on_observer_changed)
        ob_box.addWidget(self.slider_observer)
        self.lbl_observer_val = QLabel("0.50")
        self.lbl_observer_val.setFont(font)
        self.lbl_observer_val.setStyleSheet(f"color: {COLOR_LION_HEX};")
        ob_box.addWidget(self.lbl_observer_val)
        row1.addLayout(ob_box, stretch=2)

        self.btn_toggle = self._mk_button("31/24 Toggle: ON", self._on_toggle_clicked)
        row1.addWidget(self.btn_toggle)

        pea_box = QVBoxLayout()
        pea_lbl = QLabel("Pea Threshold")
        pea_lbl.setFont(font); pea_lbl.setStyleSheet(f"color: {COLOR_LION_HEX};")
        pea_box.addWidget(pea_lbl)
        light_row = QHBoxLayout()
        self.pea_red = self._mk_pea_light(COLOR_RED_HEX, "sub")
        self.pea_amber = self._mk_pea_light(COLOR_AMBER_HEX, "near")
        self.pea_green = self._mk_pea_light(COLOR_GREEN_HEX, "manifest")
        for w in (self.pea_red, self.pea_amber, self.pea_green):
            light_row.addWidget(w)
        pea_wrap = QWidget(); pea_wrap.setLayout(light_row)
        pea_box.addWidget(pea_wrap)
        row1.addLayout(pea_box)

        self.btn_runpause = self._mk_button("Pause", self._on_runpause)
        self.btn_reset = self._mk_button("Reset", self._on_reset)
        self.btn_shot = self._mk_button("Shot PNG", self._on_screenshot)
        self.btn_record = self._mk_button("Record", self._on_record_toggle)
        row1.addWidget(self.btn_runpause)
        row1.addWidget(self.btn_reset)
        row1.addWidget(self.btn_shot)
        row1.addWidget(self.btn_record)
        left_col.addLayout(row1)

        # ---- Row 2: Sprint 2/3 Impedance Throttle + 3D Thrust Steering + Flight Mode ----
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        eta_box = QVBoxLayout()
        self.lbl_eta = QLabel("Dedekind eta: 1.0000  |  m_eff: 0.0000 (ZERO-INERTIA)")
        self.lbl_eta.setFont(font)
        self.lbl_eta.setStyleSheet(f"color: {COLOR_GREEN_HEX};")
        eta_box.addWidget(self.lbl_eta)
        self.slider_eta = QSlider(Qt.Orientation.Horizontal)
        self.slider_eta.setRange(960, 1000)
        self.slider_eta.setValue(1000)
        self.slider_eta.setStyleSheet(f"""
            QSlider::groove:horizontal {{ height:4px; background:#1f1f2c; border-radius:2px; }}
            QSlider::handle:horizontal {{ background:{COLOR_GREEN_HEX}; width:14px;
                margin:-6px 0; border-radius:7px; border:1px solid white; }}
            QSlider::sub-page:horizontal {{ background:{COLOR_GREEN_HEX}; border-radius:2px; }}
        """)
        self.slider_eta.valueChanged.connect(self._on_eta_changed)
        eta_box.addWidget(self.slider_eta)
        row2.addLayout(eta_box, stretch=2)

        self.btn_imp_mode = self._mk_button("Mode: ZERO-INERTIA", self._on_imp_mode_toggle)
        row2.addWidget(self.btn_imp_mode)

        steer_lbl = QLabel("3D Thrust (2/7):")
        steer_lbl.setFont(font)
        steer_lbl.setStyleSheet(f"color: {COLOR_GOLD_HEX};")
        row2.addWidget(steer_lbl)

        self.thrust_buttons = {}
        for key in ("OFF", "+Z", "+X", "+Y", "3D"):
            btn = self._mk_button(key, lambda _chk=False, k=key: self._on_thrust_preset(k))
            self.thrust_buttons[key] = btn
            row2.addWidget(btn)
        self._refresh_thrust_button_styles()

        self.btn_flight_mode = self._mk_button(
            f"Freq: {FLIGHT_MODES[0][0]}", self._on_flight_mode_cycle
        )
        row2.addWidget(self.btn_flight_mode)
        left_col.addLayout(row2)

        outer.addLayout(left_col, stretch=4)

        # Stats panel (right side)
        stats_box = QVBoxLayout()
        self.lbl_stats = QLabel("")
        self.lbl_stats.setFont(QFont("Consolas", 8))
        self.lbl_stats.setStyleSheet(f"color: {COLOR_TEXT_HEX};")
        self.lbl_stats.setMinimumWidth(290)
        stats_box.addWidget(self.lbl_stats)
        outer.addLayout(stats_box, stretch=1)

        return panel

    def _mk_button(self, text, slot):
        btn = QPushButton(text)
        btn.setFont(QFont("Consolas", 9))
        btn.setStyleSheet(f"""
            QPushButton {{ background:#1f1f2c; color:{COLOR_TEXT_HEX};
                border:1px solid {COLOR_LION_HEX}; padding:6px 14px;
                font-family:'Consolas'; }}
            QPushButton:hover {{ background:#2d2d40; }}
        """)
        btn.clicked.connect(slot)
        return btn

    def _mk_pea_light(self, color, label):
        wrap = QWidget()
        v = QVBoxLayout(wrap); v.setContentsMargins(2, 0, 2, 0); v.setSpacing(2)
        light = QLabel("●")    # filled circle
        light.setStyleSheet(f"color:#444; font-size:18pt;")
        light.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(light)
        text = QLabel(label)
        text.setFont(QFont("Consolas", 7))
        text.setStyleSheet(f"color:{COLOR_TEXT_HEX};")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(text)
        wrap.light = light
        wrap.color_on = color
        return wrap

    # ------------------------------------------------------- callbacks --
    def _on_observer_changed(self, val):
        self.sim.observer_blend = val / 100.0
        self.lbl_observer_val.setText(f"{self.sim.observer_blend:.2f}")

    def _on_eta_changed(self, val):
        eta = val / 1000.0
        self.sim.set_eta(eta)
        m_eff = self.sim.compute_m_eff()
        tag = "ZERO-INERTIA" if eta >= 0.999 else ("HOLD LOCK" if eta <= 0.961 else "THROTTLED")
        self.lbl_eta.setText(f"Dedekind eta: {eta:.4f}  |  m_eff: {m_eff:.4f} ({tag})")
        self.btn_imp_mode.setText("Mode: ZERO-INERTIA" if eta >= 0.99 else "Mode: HOLD LOCK")

    def _on_imp_mode_toggle(self):
        if self.sim.eta_tax >= 0.99:
            self.slider_eta.setValue(960)
        else:
            self.slider_eta.setValue(1000)

    def _on_thrust_preset(self, key):
        self.sim.set_thrust_preset(key)
        self._refresh_thrust_button_styles()

    def _refresh_thrust_button_styles(self):
        for key, btn in self.thrust_buttons.items():
            active = (key == self.sim.thrust_preset)
            bg = "#2c2410" if active else "#1f1f2c"
            fg = COLOR_LION_HEX if active else COLOR_TEXT_HEX
            bdr = COLOR_GOLD_HEX if active else COLOR_GRID_HEX
            btn.setStyleSheet(
                f"QPushButton {{ background:{bg}; color:{fg}; "
                f"border:1px solid {bdr}; padding:5px 10px; font-family:'Consolas'; }}"
                f"QPushButton:hover {{ background:#342d1a; }}"
            )

    def _on_flight_mode_cycle(self):
        self.sim.flight_mode_idx = (self.sim.flight_mode_idx + 1) % len(FLIGHT_MODES)
        name, _freq = FLIGHT_MODES[self.sim.flight_mode_idx]
        self.btn_flight_mode.setText(f"Freq: {name}")

    def _on_toggle_clicked(self):
        self.sim.toggle_engaged = not self.sim.toggle_engaged
        self.btn_toggle.setText(
            f"31/24 Toggle: {'ON' if self.sim.toggle_engaged else 'OFF'}")

    def _on_runpause(self):
        self.running = not self.running
        self.btn_runpause.setText("Pause" if self.running else "Run")

    def _on_reset(self):
        self.sim.reset()
        self.slider_eta.setValue(int(round(self.sim.eta_tax * 1000)))
        self.btn_toggle.setText(
            f"31/24 Toggle: {'ON' if self.sim.toggle_engaged else 'OFF'}")
        self._refresh_thrust_button_styles()

    def _on_screenshot(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(_THIS_DIR, f"awen_mcr_hdcu_shot_{ts}.png")
        try:
            pix = self.grab()
            pix.save(out_path, "PNG")
            print(f"[dashboard] screenshot saved -> {out_path}")
        except Exception as exc:
            print(f"[dashboard] screenshot failed: {exc}")

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Space:
            self._on_runpause()
        elif key == Qt.Key.Key_Z:
            self._on_thrust_preset("+Z")
        elif key == Qt.Key.Key_X:
            self._on_thrust_preset("+X")
        elif key == Qt.Key.Key_Y:
            self._on_thrust_preset("+Y")
        elif key == Qt.Key.Key_D:
            self._on_thrust_preset("3D")
        elif key == Qt.Key.Key_0 or key == Qt.Key.Key_O:
            self._on_thrust_preset("OFF")
        elif key == Qt.Key.Key_M:
            self._on_imp_mode_toggle()
        elif key == Qt.Key.Key_S:
            self._on_screenshot()
        elif key == Qt.Key.Key_R:
            self._on_reset()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self._closing = True
        self.running = False
        if self.timer.isActive():
            self.timer.stop()
        if self.recording:
            self._stop_recording()
        try:
            if self.sim.engine_3d is not None:
                import torch
                torch.cuda.synchronize(self.sim.engine_3d.device)
                self.sim.engine_3d = None
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            self.lattice_canvas.close()
            self.fivestep_canvas.close()
        except Exception:
            pass
        event.accept()

    def _on_record_toggle(self):
        if not IMAGEIO_OK:
            print("[dashboard] imageio not installed; cannot record.")
            return
        if self.recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.dirname(os.path.abspath(__file__))
        self._record_path = os.path.join(out_dir, f"awen_mcr_hdcu_{ts}.mp4")
        try:
            self._video_writer = imageio.get_writer(
                self._record_path, fps=30, codec="libx264",
                quality=8, macro_block_size=8)
        except Exception as exc:
            print(f"[dashboard] cannot start recording: {exc}")
            self._video_writer = None
            return
        self.recording = True
        self._record_count = 0
        self._record_t0 = time.time()
        self.btn_record.setText("Stop rec")
        print(f"[dashboard] recording -> {self._record_path}")

    def _stop_recording(self):
        if self._video_writer is not None:
            try: self._video_writer.close()
            except Exception: pass
        dt = time.time() - (self._record_t0 or time.time())
        fps = self._record_count / dt if dt > 0 else 0
        print(f"[dashboard] recorded {self._record_count} frames in {dt:.1f}s "
              f"= {fps:.1f} fps -> {self._record_path}")
        self._video_writer = None
        self.recording = False
        self.btn_record.setText("Record")

    # ---------------------------------------------------- main tick --
    def _tick(self):
        if self._closing:
            return
        tick_t0 = time.perf_counter()

        if self.running:
            self.sim.step()

        # Auto-rotate Lattice HUD camera
        cam = self.lattice_view.camera
        cam.azimuth = (cam.azimuth + 0.4) % 360

        # Update live 3D GPU Hopfion core point cloud, centroid & trajectory trail (Panel 1)
        obs3 = self.sim.obs_3d
        c_hud = self.sim._grid_to_hud((obs3["x_core"], obs3["y_core"], obs3["z_core"]))
        self.hopfion_centroid_marker.set_data(
            np.array([c_hud], dtype=np.float32),
            face_color=hex_rgba(COLOR_LION_HEX, 1.0),
            size=14.0, edge_width=1.0, edge_color=hex_rgba(COLOR_GOLD_HEX, 1.0),
        )
        if len(self.sim.trail_pts) >= 2:
            self.hopfion_trail_line.set_data(
                pos=np.array(self.sim.trail_pts, dtype=np.float32),
                color=hex_rgba(COLOR_GREEN_HEX, 0.85), width=2.5,
            )
        else:
            self.hopfion_trail_line.set_data(
                pos=np.array([c_hud, c_hud], dtype=np.float32),
                color=hex_rgba(COLOR_GREEN_HEX, 0.0), width=1.0,
            )
        if self.sim.engine_3d is not None and (self.sim.tick % 3 == 0 or self.sim.tick <= 2):
            pts, cols = self.sim.sample_3d_core_cloud(max_points=320)
            if len(pts) > 0:
                self.hopfion_core_markers.set_data(
                    pts, face_color=cols, size=5.5, edge_width=0.0
                )

        # Update Lost-2 3D thrust vector arrow anchored at the live centroid
        d = self.sim.lost_2_dir
        d3 = np.array([d[0], d[1], d[2]], dtype=np.float32) * (
            0.0 if self.sim.thrust_preset == "OFF" else 0.75
        )
        start = np.array(c_hud, dtype=np.float32)
        self.lattice_lost2_line.set_data(
            pos=np.array([start, start + d3], dtype=np.float32),
            color=hex_rgba(COLOR_GOLD_HEX, 1.0), width=3.5)

        # Update Panel 2: 5-step animator + live 3D topological invariant overlay
        if self.sim.tick % 4 == 0 or self.sim.tick <= 2:
            self._update_fivestep()
        mode_lbl, _ = FLIGHT_MODES[self.sim.flight_mode_idx]
        self.topo_overlay_text.text = (
            f"3D Hopfion | B_S3={obs3['b_s3']:+.4f} | R*={obs3['r_star']:.2f} px | "
            f"v_drift={self.sim.v_drift:.5f} vox/st | {mode_lbl}"
        )

        # Update Panel 3 (Impedance + real-time m_eff + Toggle Torque) & Panel 4 (Toggle + Z drift)
        tog_mean = self.sim.toggle_running_mean()
        self.impedance_plot.setTitle(
            f"Impedance Monitor | m_eff={obs3['m_eff']:.4f} | "
            f"eta={obs3['eta_tax']:.4f} | F_eta={obs3['f_eta']:.4f} | "
            f"Toggle Torque={tog_mean:+.5f}"
        )
        self.toggle_plot.setTitle(
            f"31/24 Toggle Power (Diff-7={tog_mean:+.5f}) | "
            f"z_core={obs3['z_core']:.2f} (dZ={self.sim.cum_disp[2]:+.2f} vox)"
        )
        if self.sim.tick > 1:
            imp = self.sim.hist_unrolled(self.sim.hist_imp)
            meff = self.sim.hist_unrolled(self.sim.hist_meff)
            tog = self.sim.hist_unrolled(self.sim.hist_tog)
            tog_m = self.sim.hist_unrolled(self.sim.hist_tog_mean)
            xs = np.arange(len(imp), dtype=np.float64) + max(0, self.sim.tick - len(imp))
            self.impedance_plot.curve.setData(xs, imp)
            self.impedance_plot.meff_curve.setData(xs, meff)
            self.impedance_plot.torque_mean_curve.setData(xs, tog_m)
            self.toggle_plot.curve.setData(xs, tog)
            self.toggle_plot.mean_line.setPos(tog_mean)

        # Update Pea light
        status = self.sim.pea_status()
        for light, expected in (
            (self.pea_red, "red"),
            (self.pea_amber, "amber"),
            (self.pea_green, "green"),
        ):
            on = (status == expected)
            color = light.color_on if on else "#3a3a4a"
            weight = "bold" if on else "normal"
            size = "22pt" if on else "16pt"
            light.light.setStyleSheet(
                f"color:{color}; font-size:{size}; font-weight:{weight};")

        # FPS / stats
        now = time.time()
        dt = now - self._frame_t
        if dt > 0:
            self._fps_history.append(1.0 / dt)
            if len(self._fps_history) > 60:
                self._fps_history.pop(0)
        self._frame_t = now
        avg_fps = sum(self._fps_history) / len(self._fps_history) if self._fps_history else 0

        self.lbl_stats.setText(
            f"tick:   {self.sim.tick}   FPS: {avg_fps:.1f}\n"
            f"3D:     {self.sim.grid_side}^3 | {self.sim.backend_3d}\n"
            f"B_S3:   {obs3['b_s3']:+.4f} | R*: {obs3['r_star']:.2f} px\n"
            f"m_eff:  {obs3['m_eff']:.4f} | eta: {obs3['eta_tax']:.4f}\n"
            f"Torque: {tog_mean:+.6f} | v: {self.sim.v_drift:.5f}\n"
            f"Core:   ({obs3['x_core']:.1f}, {obs3['y_core']:.1f}, {obs3['z_core']:.1f})\n"
            f"Gate:   TEST-07 {self.preflight_status} | rec: {'ON' if self.recording else 'off'}\n"
            f"Y Llew sy'n Gwylio"
        )

        # Capture frame if recording
        if self.recording and self._video_writer is not None:
            try:
                # Grab the whole window as one frame
                pix = self.grab()
                img = pix.toImage()
                img = img.convertToFormat(img.Format.Format_RGB888)
                w, h = img.width(), img.height()
                # Crop to even dims (ffmpeg macro_block_size requirement)
                w8, h8 = (w // 8) * 8, (h // 8) * 8
                ptr = img.bits()
                ptr.setsize(img.sizeInBytes())
                arr = np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine())
                arr = arr[:h8, : 3 * w8].reshape(h8, w8, 3)
                self._video_writer.append_data(arr)
                self._record_count += 1
            except Exception as exc:
                print(f"[dashboard] frame capture failed: {exc}")

        # Re-arm single-shot timer with guaranteed >= 6 ms GUI breathing gap
        if not self._closing and not self._smoke_mode:
            work_ms = int((time.perf_counter() - tick_t0) * 1000.0)
            next_delay = max(6, 25 - work_ms)
            self.timer.start(next_delay)


# ============================================================================
#  ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Awen Grid -- MCR-HDCU 3D Topological Phase Engine Dashboard"
    )
    parser.add_argument(
        "--grid", type=int, default=64,
        help="3D GPU Hopfion grid side length (default: 64 -> 262,144 voxels at 60 fps).",
    )
    parser.add_argument(
        "--skip-preflight", action="store_true",
        help="Skip automated pre-deployment TEST-07 check on startup.",
    )
    parser.add_argument(
        "--smoke-ticks", type=int, default=0,
        help="Run N ticks headlessly/automatically, print telemetry, and exit (0 = interactive GUI).",
    )
    args = parser.parse_args()

    preflight_status = "SKIPPED"
    if not args.skip_preflight and QTE3D_OK:
        try:
            import mcr_hdcu_validate as val
            pf = val.run_preflight_check(side=64, iterations=200, leg_steps=40)
            preflight_status = "PASS" if pf["passed"] else "FAIL"
            print(
                f"[Preflight TEST-07] 64^3 x 200 | v_drift={pf['v_drift']:+.6f} | "
                f"R^2={pf['r_squared']:.7f} | B_S3={pf['b_s3_end']:+.4f} | "
                f"{pf['elapsed_ms']:.1f} ms | {preflight_status}"
            )
            if not pf["passed"]:
                print("[dashboard] WARNING: Preflight TEST-07 failed!")
        except Exception as exc:
            preflight_status = "ERR"
            print(f"[dashboard] Preflight check error: {exc}")

    print("=" * 74)
    print("  AWEN GRID -- MCR-HDCU 3D Topological Phase Engine Dashboard (Sprint 3)")
    print("=" * 74)
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  GPU      : {aqc.GPU_DEVICE} (avail={aqc.GPU_OK}) | 3D NVRTC: {QTE3D_OK}")
    print(f"  Grid     : {args.grid}^3 ({args.grid**3:,d} nodes) | Preflight TEST-07: {preflight_status}")
    print(f"  imageio  : {'available' if IMAGEIO_OK else 'NOT installed'}")
    print()
    print("  Panels:")
    print("    Panel 1 (Top-Left)  : Leech Lattice HUD + Live 3D GPU Hopfion Core & Thrust")
    print("    Panel 2 (Top-Right) : Phase Engine 5-Step Render + 3D B_S3 / R* / v_drift")
    print("    Panel 3 (Mid-Left)  : Impedance Monitor + Real-Time m_eff(t) & Toggle Torque")
    print("    Panel 4 (Mid-Right) : 31/24 Toggle Power + 3D Centroid Drift <z_core>")
    print("    Bottom Control Deck : Observer 7.5D | eta Throttle (0.96-1.00) | 3D Steering")
    print("=" * 74)

    app = QApplication(sys.argv)
    win = MCRHDCUDashboard(grid_side=args.grid, preflight_status=preflight_status)

    if args.smoke_ticks > 0:
        win._smoke_mode = True
        win.timer.stop()
        t0 = time.time()
        # Drive +Z for first half, execute live 90-deg turn to +X, then pulse Hold Lock
        half = max(1, args.smoke_ticks // 2)
        for k in range(args.smoke_ticks):
            if k == half:
                win._on_thrust_preset("+X")
            if k == args.smoke_ticks - 2:
                win.slider_eta.setValue(960)
                win._on_thrust_preset("OFF")
            win._tick()
            app.processEvents()
        dt = time.time() - t0
        obs = win.sim.obs_3d
        print(
            f"[Smoke Test] {args.smoke_ticks} UI ticks in {dt:.2f}s ({args.smoke_ticks / max(dt, 1e-6):.1f} ticks/s) | "
            f"Panel3 Title: {win.impedance_plot.plotItem.titleLabel.text}"
        )
        print(
            f"[Smoke Test] Final 3D State: B_S3={obs['b_s3']:+.4f} | R*={obs['r_star']:.2f} px | "
            f"m_eff={obs['m_eff']:.4f} | eta={obs['eta_tax']:.4f} | "
            f"CumDisp=({win.sim.cum_disp[0]:+.2f}, {win.sim.cum_disp[1]:+.2f}, {win.sim.cum_disp[2]:+.2f}) vox | "
            f"ToggleMean={win.sim.toggle_running_mean():+.6f}"
        )
        win.close()
        sys.exit(0)

    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

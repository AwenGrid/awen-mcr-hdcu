"""
awen_mcr_hdcu_dashboard.py
==========================
Awen Grid -- MCR-HDCU Phase Engine real-time dashboard.

Step 2 of Phase 2.  Builds on:
  - awen_quaternion_core.py   (W1 core math)
  - awen_mcr_hdcu.py          (Phase 2 Step 1 operators)

Four-panel live dashboard per the blueprint:
  - Leech Lattice HUD             (24-cell 3D projection + Lost-2 vector)
  - Phase Engine 5-step animator  (Propel/Truncate/Rivet/Invert/Crystallise)
  - Impedance Monitor             (live |Im(psi)|/|psi| time-series)
  - Difference-7 Toggle graph     (live torque time-series + cumulative mean)
  - Controls: Observer 7.5D slider / Toggle ON-OFF / Pea threshold indicator
              / Run / Pause / Reset / Record / FPS counter / tick counter

Stack: PyQt6 + VisPy + pyqtgraph + imageio (all already installed).

F5 from IDLE 3.11.

Author: Erydir Ceisiwr + Lumos Aureon  (Awen Grid)
"""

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

# Pull our two libraries
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awen_quaternion_core as aqc
import awen_mcr_hdcu as mcr

# Optional: video recording
IMAGEIO_OK = False
try:
    import imageio
    IMAGEIO_OK = True
except ImportError:
    print("[dashboard] imageio not installed; recording disabled.")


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
#  SIMULATION STATE
# ============================================================================
class PhaseEngineSim:
    """
    Holds and advances the live state of the MCR-HDCU phase engine.
    One tick = one Trinity Refresh quantum.
    """
    HISTORY_SIZE = 600     # 10 seconds of history at 60 fps

    def __init__(self):
        self.reset()

    def reset(self):
        self.tick = 0
        self.psi = aqc.make_quaternion(1.0, 0.5, 0.3, 0.2)
        self.psi /= aqc.norm(self.psi)
        self.Q_obs = aqc.make_quaternion(0.8, 0.1, 0.4, 0.3)
        self.Q_obs /= aqc.norm(self.Q_obs)
        self.observer_blend = 0.5    # 0 = all past, 1 = all future
        self.toggle_engaged = False
        # Time-series buffers
        self.hist_imp = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_tog = np.zeros(self.HISTORY_SIZE, dtype=np.float64)
        self.hist_idx = 0
        self.toggle_running_sum = 0.0
        self.toggle_running_n = 0
        # Lost-2 direction (rotates with observer blend)
        self.lost_2_dir = np.array([1.0, 0.0, 0.0, 0.0])

    def step(self):
        # Advance the Phase Engine one tick
        self.psi = mcr.phase_engine_step(self.psi, self.Q_obs)

        # Optional 31/24 torque influence: tilt psi by toggle * small angle
        if self.toggle_engaged:
            torque = mcr.toggle_31_24(self.tick) * 0.01
            tilt = aqc.make_quaternion(math.cos(torque/2),
                                       math.sin(torque/2), 0.0, 0.0)
            self.psi = aqc.quat_mul(tilt, self.psi)
            n = aqc.norm(self.psi)
            if n > 1e-12:
                self.psi /= n

        # Lost-2 direction rotates slowly with observer blend
        angle = 2 * math.pi * self.observer_blend
        self.lost_2_dir = np.array([
            math.cos(angle), math.sin(angle), 0.0, 0.0
        ])

        # Compute observables
        psi_norm = aqc.norm(self.psi)
        imag_part = math.sqrt(self.psi[1]**2 + self.psi[2]**2 + self.psi[3]**2)
        impedance = imag_part / max(psi_norm, 1e-12)
        toggle = mcr.toggle_31_24(self.tick)

        # Push to history rings
        self.hist_imp[self.hist_idx] = impedance
        self.hist_tog[self.hist_idx] = toggle
        self.hist_idx = (self.hist_idx + 1) % self.HISTORY_SIZE

        # Running mean for toggle
        self.toggle_running_sum += toggle
        self.toggle_running_n += 1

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
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Awen Grid -- MCR-HDCU Phase Engine Dashboard")
        self.setStyleSheet(f"background-color: {COLOR_BG_HEX}; color: {COLOR_TEXT_HEX};")
        self.resize(1500, 900)

        # State
        self.sim = PhaseEngineSim()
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

        # Top row: Lattice HUD (left), 5-step animator (right)
        self.lattice_canvas = self._build_lattice_hud()
        self.fivestep_canvas = self._build_fivestep_animator()
        grid.addWidget(self.lattice_canvas.native, 0, 0)
        grid.addWidget(self.fivestep_canvas.native, 0, 1)

        # Middle row: Impedance Monitor (left), Toggle graph (right)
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

        # Tick timer (60 fps)
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # -------------------------------------------------- LATTICE HUD --
    def _build_lattice_hud(self):
        canvas = scene.SceneCanvas(keys="interactive", bgcolor=COLOR_BG_HEX, show=False)
        view = canvas.central_widget.add_view()
        view.camera = scene.TurntableCamera(fov=45, distance=4.0, azimuth=30, elevation=20)
        # Keep the references on self (VisPy SceneCanvas is frozen against
        # arbitrary attribute attachment, so we don't monkey-patch the canvas).
        self.lattice_view = view

        # 24-cell nodes
        verts4d = leech_24cell_vertices()
        verts3d = project_4d_to_3d(verts4d, drop_axis=3)
        node_marker = visuals.Markers(parent=view.scene)
        node_marker.set_data(
            verts3d.astype(np.float32),
            face_color=hex_rgba(COLOR_LION_HEX),
            size=12.0, edge_width=0.0,
        )

        # Edges between nearest-neighbour vertices (same 24-cell shell)
        edges = []
        for i in range(len(verts4d)):
            for j in range(i + 1, len(verts4d)):
                d = np.linalg.norm(verts4d[i] - verts4d[j])
                if abs(d - math.sqrt(2)) < 1e-6:    # 24-cell edge length
                    edges.append(verts3d[i]); edges.append(verts3d[j])
        if edges:
            edges = np.array(edges, dtype=np.float32)
            edge_line = visuals.Line(
                pos=edges, color=hex_rgba(COLOR_BLUE_HEX, 0.3),
                connect="segments", method="gl", parent=view.scene)
        # Lost-2 vector arrow (gold line from origin)
        self.lattice_lost2_line = visuals.Line(
            pos=np.array([[0, 0, 0], [0.5, 0, 0]], dtype=np.float32),
            color=hex_rgba(COLOR_GOLD_HEX, 1.0), width=3.0,
            connect="strip", method="gl", parent=view.scene)

        # Title
        scene.Text(
            "Leech Lattice HUD  (24-cell projection + Lost-2 vector)",
            color=COLOR_LION_HEX, font_size=10, pos=(15, 15),
            anchor_x="left", anchor_y="bottom", parent=canvas.scene)

        return canvas

    # -------------------------------------------------- 5-STEP ANIMATOR --
    def _build_fivestep_animator(self):
        canvas = scene.SceneCanvas(keys="interactive", bgcolor=COLOR_BG_HEX, show=False)
        view = canvas.central_widget.add_view()
        view.camera = "panzoom"
        view.camera.aspect = 1
        view.camera.set_range(x=(-1, 6), y=(-2, 2))
        self.fivestep_view = view

        # We'll draw 6 small markers in a row, one per step (incl. input)
        self.fivestep_markers = visuals.Markers(parent=view.scene)
        self.fivestep_lines = visuals.Line(
            color=hex_rgba(COLOR_BLUE_HEX, 0.4),
            connect="strip", method="gl", parent=view.scene)

        # Step labels
        step_labels = ["input", "Propel", "Truncate", "Rivet", "Invert", "Crystal"]
        for i, lbl in enumerate(step_labels):
            scene.Text(
                lbl, color=COLOR_TEXT_HEX, font_size=8,
                pos=(i * 1.0, -1.6), anchor_x="center",
                anchor_y="top", parent=view.scene)

        scene.Text(
            "Phase Engine 5-step Render",
            color=COLOR_LION_HEX, font_size=10, pos=(15, 15),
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

    # -------------------------------------------------- IMPEDANCE PLOT --
    def _build_impedance_plot(self):
        pg.setConfigOption("background", COLOR_PANEL_HEX)
        pg.setConfigOption("foreground", COLOR_TEXT_HEX)
        plot = pg.PlotWidget(title="Impedance Monitor   |Im(psi)| / |psi|")
        plot.setYRange(0, 1)
        plot.setLabel("left", "imag fraction")
        plot.setLabel("bottom", "tick")
        plot.showGrid(x=False, y=True, alpha=0.2)
        plot.curve = plot.plot(pen=pg.mkPen(COLOR_GOLD_HEX, width=2))
        plot.setStyleSheet(f"border: 1px solid {COLOR_GRID_HEX};")
        return plot

    # -------------------------------------------------- TOGGLE PLOT --
    def _build_toggle_plot(self):
        plot = pg.PlotWidget(title="31/24 Toggle Power   (Difference-7 torque)")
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
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(14)
        font = QFont("Consolas", 9)

        # Observer 7.5D slider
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
        layout.addLayout(ob_box, stretch=2)

        # Toggle button
        self.btn_toggle = self._mk_button("31/24 Toggle: OFF", self._on_toggle_clicked)
        layout.addWidget(self.btn_toggle)

        # Pea Threshold indicator (3 lights)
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
        layout.addLayout(pea_box)

        # Run / Pause / Reset / Record
        self.btn_runpause = self._mk_button("Pause", self._on_runpause)
        self.btn_reset = self._mk_button("Reset", self._on_reset)
        self.btn_record = self._mk_button("Record", self._on_record_toggle)
        layout.addWidget(self.btn_runpause)
        layout.addWidget(self.btn_reset)
        layout.addWidget(self.btn_record)

        # Stats panel
        stats_box = QVBoxLayout()
        self.lbl_stats = QLabel("")
        self.lbl_stats.setFont(QFont("Consolas", 9))
        self.lbl_stats.setStyleSheet(f"color: {COLOR_TEXT_HEX};")
        self.lbl_stats.setMinimumWidth(220)
        stats_box.addWidget(self.lbl_stats)
        layout.addLayout(stats_box, stretch=1)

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

    def _on_toggle_clicked(self):
        self.sim.toggle_engaged = not self.sim.toggle_engaged
        self.btn_toggle.setText(
            f"31/24 Toggle: {'ON' if self.sim.toggle_engaged else 'OFF'}")

    def _on_runpause(self):
        self.running = not self.running
        self.btn_runpause.setText("Pause" if self.running else "Run")

    def _on_reset(self):
        self.sim.reset()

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
        if self.running:
            self.sim.step()

        # Auto-rotate Lattice HUD camera
        cam = self.lattice_view.camera
        cam.azimuth = (cam.azimuth + 0.4) % 360

        # Update Lost-2 vector overlay
        d = self.sim.lost_2_dir
        d3 = np.array([d[0], d[1], 0.0]) * 1.6
        self.lattice_lost2_line.set_data(
            pos=np.array([[0, 0, 0], d3.tolist()], dtype=np.float32),
            color=hex_rgba(COLOR_GOLD_HEX, 1.0), width=3.0)

        # Update 5-step animator (every few ticks to avoid overdraw)
        if self.sim.tick % 4 == 0:
            self._update_fivestep()

        # Update time-series plots
        if self.sim.tick > 1:
            imp = self.sim.hist_unrolled(self.sim.hist_imp)
            tog = self.sim.hist_unrolled(self.sim.hist_tog)
            xs = np.arange(len(imp), dtype=np.float64) + max(0, self.sim.tick - len(imp))
            self.impedance_plot.curve.setData(xs, imp)
            self.toggle_plot.curve.setData(xs, tog)
            self.toggle_plot.mean_line.setPos(self.sim.toggle_running_mean())

        # Update Pea light
        status = self.sim.pea_status()
        for light, expected in (
            (self.pea_red, "red"),
            (self.pea_amber, "amber"),
            (self.pea_green, "green"),
        ):
            on = (status == expected)
            color = light.color_on if on else "#3a3a4a"
            # Use a larger font and bold weight when on -- Qt stylesheets don't
            # support text-shadow, so we fake the "lit up" look with size+weight.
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
            f"tick:    {self.sim.tick}\n"
            f"FPS:     {avg_fps:.1f}\n"
            f"|psi|:   {aqc.norm(self.sim.psi):.4f}   (Pea: {mcr.PEA_THRESHOLD:.4f})\n"
            f"toggle mean: {self.sim.toggle_running_mean():+.6f}\n"
            f"GPU:     {aqc.GPU_DEVICE}\n"
            f"record:  {'ON  frames=' + str(self._record_count) if self.recording else 'off'}\n"
            f"\n"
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


# ============================================================================
#  ENTRY POINT
# ============================================================================
def main():
    print("=" * 70)
    print("  AWEN GRID -- MCR-HDCU Phase Engine Dashboard  (Step 2 of Phase 2)")
    print("=" * 70)
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  GPU   : {aqc.GPU_DEVICE} (avail={aqc.GPU_OK})")
    print(f"  imageio: {'available' if IMAGEIO_OK else 'NOT installed'}")
    print()
    print("  Panels:")
    print("    Top-left  : Leech Lattice HUD (24-cell + Lost-2 overlay)")
    print("    Top-right : Phase Engine 5-step (Propel/Truncate/Rivet/Invert/Crystallise)")
    print("    Mid-left  : Impedance Monitor (|Im(psi)|/|psi|)")
    print("    Mid-right : 31/24 Toggle Power (Difference-7 torque, dashed line = running mean)")
    print("    Bottom    : Observer 7.5D slider / Toggle ON-OFF / Pea light / Run+Reset+Record")
    print("=" * 70)

    app = QApplication(sys.argv)
    win = MCRHDCUDashboard()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

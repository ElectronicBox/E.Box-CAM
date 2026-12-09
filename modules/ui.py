"""PySide6 UI for E.Box Cam (Live-only build).

Modern Google Store / Material Smooth Dark UI Redesign.
Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
"""

from __future__ import annotations

import json
import os
import platform
import queue
import sys
import threading
import time
import webbrowser
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRectF, QThread, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules import imread_unicode
from modules.face_analyser import (
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_one_face,
    reset_face_analyser,
)
from modules.face_library import load_thumbnail, scan_face_library
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_flip
from modules.paths import CONFIG_DIR, ICON_PATH, SWITCH_STATES_PATH
from modules.processors.frame.core import get_frame_processors_modules
from modules.video_capture import VideoCapturer

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 940
ROOT_WIDTH = 680
ROOT_MIN_HEIGHT = 860

PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

THUMB_SIZE = 50
THUMBS_PER_ROW = 10

LIBRARY_MIN_HEIGHT = 180


# ─── smooth google store / material dark stylesheet (QSS) ────────────────

QSS = """
QMainWindow, QDialog {
    background-color: #111318;
    color: #e2e8f0;
}

QWidget {
    color: #e2e8f0;
    font-family: "Google Sans", "Segoe UI", "Roboto", -apple-system, sans-serif;
    font-size: 9pt;
}

QGroupBox {
    background-color: #181b22;
    border: 1px solid #282c37;
    border-radius: 13px;
    margin-top: 13px;
    padding-top: 10px;
    padding-bottom: 7px;
    padding-left: 11px;
    padding-right: 11px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 16px;
    padding: 2px 9px;
    color: #8ab4f8;
    background-color: #1e222b;
    border: 1px solid #2d3340;
    border-radius: 11px;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.6px;
}

QPushButton {
    background-color: #212530;
    color: #e2e8f0;
    border: 1px solid #303746;
    border-radius: 13px;
    padding: 5px 13px;
    min-height: 26px;
    font-weight: 600;
    font-size: 9.5pt;
}

QPushButton:hover {
    background-color: #292e3c;
    border-color: #8ab4f8;
    color: #8ab4f8;
}

QPushButton:pressed {
    background-color: #1a1e27;
    border-color: #78d9ec;
}

QPushButton:disabled {
    background-color: #16181f;
    border-color: #22252e;
    color: #4b5568;
}

/* Large primary live button - Google Play Pill */
QPushButton#btnPrimaryLarge {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #78d9ec, stop:1 #8ab4f8);
    color: #071324;
    border: none;
    border-radius: 16px;
    padding: 5px 16px;
    font-weight: 800;
    font-size: 10.5pt;
    letter-spacing: 0.4px;
    min-height: 34px;
}

QPushButton#btnPrimaryLarge:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #92e4f5, stop:1 #a8c7fa);
    color: #050d18;
}

QPushButton#btnPrimaryLarge:pressed {
    background: #5ba2e6;
    color: #ffffff;
}

QPushButton#btnPrimaryLarge:disabled {
    background: #1c212c;
    color: #4b5568;
    border: 1px solid #272d3b;
}

/* Large shutdown button - Google Pill */
QPushButton#btnDangerLarge {
    background-color: #261619;
    color: #f87171;
    border: 1px solid #542229;
    border-radius: 16px;
    padding: 5px 14px;
    font-weight: 700;
    font-size: 9.5pt;
    min-height: 34px;
}

QPushButton#btnDangerLarge:hover {
    background-color: #991b1b;
    color: #ffffff;
    border-color: #ef4444;
}

QPushButton#btnDangerLarge:pressed {
    background-color: #7f1d1d;
}

/* Small secondary combo boxes */
QComboBox#cbSmall {
    background-color: #141720;
    color: #cbd5e1;
    border: 1px solid #282e3c;
    border-radius: 8px;
    padding: 2px 6px;
    min-height: 21px;
    font-size: 8.5pt;
}

QComboBox#cbSmall:hover {
    border-color: #8ab4f8;
}

QComboBox#cbSmall::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #282e3c;
}

QComboBox QAbstractItemView {
    background-color: #151821;
    color: #f1f5f9;
    selection-background-color: #8ab4f8;
    selection-color: #071324;
    border: 1px solid #2d3443;
    border-radius: 8px;
    padding: 4px;
}

QScrollArea {
    border: 1px solid #242833;
    border-radius: 10px;
    background-color: #14161d;
}

QScrollBar:vertical {
    background: #111318;
    width: 8px;
    margin: 3px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: #2a303d;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #8ab4f8;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QLabel#sectionTitle {
    color: #94a3b8;
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.3px;
}

QLabel#libraryGroupLabel {
    color: #8ab4f8;
    font-weight: 700;
    font-size: 8.5pt;
    padding: 2px 2px;
    letter-spacing: 0.4px;
}

QLabel#statusLabel {
    color: #94a3b8;
    font-size: 8.5pt;
    font-family: "Google Sans", "Segoe UI", sans-serif;
}

QLabel#pathLabel {
    background-color: #141720;
    border: 1px solid #252b38;
    border-radius: 8px;
    color: #93c5fd;
    font-family: "Consolas", monospace;
    font-size: 8.5pt;
    padding: 3px 8px;
}

QLabel#footerLink {
    color: #8ab4f8;
    font-weight: 700;
    font-size: 9pt;
    letter-spacing: 0.4px;
}

QLabel#footerLink:hover {
    color: #c2e7ff;
    text-decoration: underline;
}

QLabel#footerAuthor {
    color: #c58af9;
    font-weight: 600;
    font-size: 9pt;
    letter-spacing: 0.4px;
}
"""


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None

_RECENT_LIBRARY_DIR: Optional[str] = None
_SAVE_TIMER: Optional[QTimer] = None


def _(text: str) -> str:
    if _LANG is None:
        return text
    return _LANG._(text)


# ─── status indicator colors ─────────────────────────────────────────────
# green  = live / active / running
# gray   = idle / ready
# white  = busy (loading, detecting, processing)
# black  = error / stopped

_STATUS_COLOR_GREEN = "#22c55e"
_STATUS_COLOR_GRAY = "#6b7280"
_STATUS_COLOR_WHITE = "#f8fafc"
_STATUS_COLOR_BLACK = "#0a0c10"

_STATUS_KEYWORDS_ERROR = (
    "error", "failed", "fail", "no optical", "no camera", "unavailable",
    "stopped", "quit", "crash", "invalid", "refused", "cannot",
)
_STATUS_KEYWORDS_ACTIVE = (
    "live", "start", "running", "stream", "active", "resume", "connected",
    "swapping", "identity", "selected",
)
_STATUS_KEYWORDS_BUSY = (
    "loading", "initializ", "detect", "processing", "scan", "wait",
    "working", "analyz", "download", "compil", "warm",
)


def _status_color(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in _STATUS_KEYWORDS_ERROR):
        return _STATUS_COLOR_BLACK
    if any(k in t for k in _STATUS_KEYWORDS_ACTIVE):
        return _STATUS_COLOR_GREEN
    if any(k in t for k in _STATUS_KEYWORDS_BUSY):
        return _STATUS_COLOR_WHITE
    return _STATUS_COLOR_GRAY


# ─── persistence ─────────────────────────────────────────────────────────

def save_switch_states():
    """Debounced — coalesces rapid toggles into one write."""
    global _SAVE_TIMER
    if _APP is None:
        _write_switch_states()
        return
    if _SAVE_TIMER is None:
        _SAVE_TIMER = QTimer()
        _SAVE_TIMER.setSingleShot(True)
        _SAVE_TIMER.timeout.connect(_write_switch_states)
    _SAVE_TIMER.start(500)


def _write_switch_states():
    state = {
        "many_faces": modules.globals.many_faces,
        "color_correction": modules.globals.color_correction,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "show_fps": modules.globals.show_fps,
        "mouth_mask": modules.globals.mouth_mask,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "capture_resolution": list(modules.globals.capture_resolution)
            if modules.globals.capture_resolution else None,
        "det_size": modules.globals.det_size,
        "face_library_root": modules.globals.face_library_root,
        "sharpness": modules.globals.sharpness,
        "alpha_preset": modules.globals.alpha_preset,
    }
    tmp = SWITCH_STATES_PATH + ".tmp"
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, SWITCH_STATES_PATH)
    except OSError:
        pass


def load_switch_states():
    try:
        with open(SWITCH_STATES_PATH, "r") as f:
            state = json.load(f)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.live_resizable = state.get("live_resizable", False)
        modules.globals.show_fps = state.get("show_fps", False)
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        res = state.get("capture_resolution", "missing")
        if res is None:
            modules.globals.capture_resolution = None
        elif isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        root = state.get("face_library_root")
        if isinstance(root, str) and os.path.isdir(root):
            modules.globals.face_library_root = root
        sv = state.get("sharpness")
        if isinstance(sv, (int, float)) and 0.0 <= sv <= 5.0:
            modules.globals.sharpness = float(sv)
        ap = state.get("alpha_preset")
        if ap in ("standard", "bald"):
            modules.globals.alpha_preset = ap
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────

class _UIBridge(QObject):
    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


def update_status(text: str) -> None:
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        _APP.processEvents()


# ─── camera enumeration ──────────────────────────────────────────────────

def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No optical devices detected"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No optical devices detected"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    indices: List[int] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No optical devices detected"])


# ─── helpers ─────────────────────────────────────────────────────────────

def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def fit_image_to_size(image, width: int, height: int):
    if image is None or image.size == 0:
        return image
    if width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image
    ratio = min(width / w, height / h)
    new_w = max(1, int(w * ratio))
    new_h = max(1, int(h * ratio))
    if (new_w, new_h) == (w, h):
        return image
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


# ─── custom widget: scrubbable number box ────────────────────────────────

class ScrubbableNumberBox(QWidget):
    """Smooth Google Material scrubbable number box.

    Features:
    - Drag horizontally left/right to scrub numeric values smoothly
    - Double-click to open inline text edit for exact numeric typing
    - Clamped min/max range with formatted decimal precision
    - Visual fill gauge with smooth Google blue gradient
    """

    valueChanged = Signal(float)

    def __init__(
        self,
        min_val: float,
        max_val: float,
        default: float,
        step: float = 0.05,
        decimals: int = 2,
        suffix: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._val = float(default)
        self._step = float(step)
        self._decimals = decimals
        self._suffix = suffix
        self._dragging = False
        self._drag_start_x = 0.0
        self._drag_start_val = 0.0
        self._drag_start_time = 0.0
        self._accel = 1.0
        self._hover = False

        self.setFixedHeight(27)
        self.setMinimumWidth(92)
        self.setCursor(Qt.CursorShape.SizeHorCursor)

        self._editor = QLineEdit(self)
        self._editor.setFrame(False)
        self._editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._editor.setStyleSheet(
            "background: #11141c; color: #8ab4f8; border: 1.5px solid #8ab4f8; "
            "border-radius: 8px; font-weight: 700; font-size: 10pt;"
        )
        self._editor.hide()
        self._editor.returnPressed.connect(self._commit_edit)
        self._editor.editingFinished.connect(self._commit_edit)
        self.setToolTip(_("Drag horizontally to scrub (slow = precise), mouse wheel for fine steps, double-click to type."))

    def value(self) -> float:
        return self._val

    def setValue(self, val: float, emit: bool = True) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        if self._step > 0:
            clamped = round(clamped / self._step) * self._step
        if abs(clamped - self._val) > 1e-6:
            self._val = clamped
            if emit:
                self.valueChanged.emit(self._val)
            self.update()

    def _commit_edit(self) -> None:
        if not self._editor.isVisible():
            return
        raw = self._editor.text().replace(self._suffix, "").strip()
        try:
            val = float(raw)
            self.setValue(val)
        except ValueError:
            pass
        self._editor.hide()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._editor.setGeometry(self.rect().adjusted(2, 2, -2, -2))
            self._editor.setText(f"{self._val:.{self._decimals}f}")
            self._editor.selectAll()
            self._editor.show()
            self._editor.setFocus()
            event.accept()

    def mousePressEvent(self, event) -> None:
        if self._editor.isVisible():
            self._commit_edit()
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_start_x = event.position().x()
            self._drag_start_val = self._val
            self._drag_start_time = time.perf_counter()
            self._accel = 1.0
            self.update()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            dx = event.position().x() - self._drag_start_x
            span = max(1e-5, self._max - self._min)

            # Precise drag: the full range sweeps over ~3x the widget width,
            # so slow careful moves stay accurate. Only after the pointer is
            # held and dragged for a while does a gentle speed-up kick in.
            held = time.perf_counter() - self._drag_start_time
            accel = min(2.5, 1.0 + max(0.0, held - 0.8) * 1.5)

            base = max(160.0, self.width() * 3.0)
            delta = (dx / base) * span * accel
            new_val = self._drag_start_val + delta

            # Snap to the step grid so scrubbing lands on exact values
            if self._step > 0:
                new_val = round(new_val / self._step) * self._step
            self.setValue(new_val)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            event.accept()

    def wheelEvent(self, event) -> None:
        """Fine precision tuning: wheel = 1 step, Shift+wheel = 5 steps."""
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            return
        direction = 1 if delta_y > 0 else -1
        steps = 5 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        self.setValue(self._val + direction * self._step * steps)
        event.accept()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        w, h = rect.width(), rect.height()

        # Smooth dark track
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#13161f"))
        painter.drawRoundedRect(0, 0, w, h, 8, 8)

        # Gauge fill
        span = max(1e-5, self._max - self._min)
        pct = max(0.0, min(1.0, (self._val - self._min) / span))
        if pct > 0:
            track_rect = QRectF(1, 1, w - 2, h - 2)
            track_path = QPainterPath()
            track_path.addRoundedRect(track_rect, 7, 7)
            fill_w = max(4.0, track_rect.width() * pct)
            grad = QLinearGradient(track_rect.left(), 0, track_rect.left() + fill_w, 0)
            grad.setColorAt(0.0, QColor(138, 180, 248, 40))
            grad.setColorAt(1.0, QColor(120, 217, 236, 120))
            painter.setBrush(grad)
            painter.save()
            painter.setClipPath(track_path)
            painter.drawRoundedRect(
                QRectF(track_rect.left(), track_rect.top(), fill_w, track_rect.height()),
                7,
                7,
            )

            # Scrub line indicator
            painter.setPen(QPen(QColor("#78d9ec"), 2))
            line_x = min(track_rect.right() - 3, track_rect.left() + fill_w - 2)
            painter.drawLine(int(line_x), 2, int(line_x), h - 2)
            painter.restore()

        # Outer border
        if self._dragging:
            border_pen = QPen(QColor("#8ab4f8"), 1.8)
        elif self._hover:
            border_pen = QPen(QColor("#78d9ec"), 1.3)
        else:
            border_pen = QPen(QColor("#292f3d"), 1.0)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(0.5, 0.5, w - 1, h - 1, 8, 8)

        # Arrows
        painter.setPen(QColor("#4b5568"))
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.drawText(8, h // 2 + 3, "◀")
        painter.drawText(w - 16, h // 2 + 3, "▶")

        # Value text display
        text = f"{self._val:.{self._decimals}f}{self._suffix}"
        painter.setPen(QColor("#8ab4f8" if self._dragging else ("#f1f5f9" if self._hover else "#e2e8f0")))
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.end()


# ─── custom widget: animated material switch ─────────────────────────────

class CyberSwitch(QWidget):
    """Google Material M3-style animated pill toggle switch."""

    toggled = Signal(bool)

    def __init__(self, text: str, initial: bool = False, tooltip: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._checked = bool(initial)
        self._knob_pos = 1.0 if self._checked else 0.0  # 0 = off, 1 = on (animated)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(24)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)

        self._track_widget = QWidget(self)
        self._track_widget.setFixedSize(34, 18)
        self._track_widget.paintEvent = self._paint_track

        # Smooth knob-slide animation (~150ms ease-out)
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate_knob)
        self._anim_timer.start(16)

        self._label = QLabel(text, self)
        self._label.setStyleSheet("color: #e2e8f0; font-size: 8.5pt; font-weight: 500;")

        layout.addWidget(self._track_widget)
        layout.addWidget(self._label)
        layout.addStretch(1)

        if tooltip:
            self.setToolTip(tooltip)
            self._label.setToolTip(tooltip)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, value: bool) -> None:
        if self._checked != value:
            self._checked = value
            self.toggled.emit(self._checked)
            self._track_widget.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked)
            event.accept()

    def _animate_knob(self) -> None:
        target = 1.0 if self._checked else 0.0
        diff = target - self._knob_pos
        if abs(diff) < 0.02:
            if self._knob_pos != target:
                self._knob_pos = target
                self._track_widget.update()
            return
        # Ease-out interpolation for a smooth slide
        self._knob_pos += diff * 0.30
        self._track_widget.update()

    def _paint_track(self, event) -> None:
        painter = QPainter(self._track_widget)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tw = self._track_widget.width()
        th = self._track_widget.height()
        r = (th - 2) / 2.0

        if self._checked:
            grad = QLinearGradient(0, 0, tw, 0)
            grad.setColorAt(0.0, QColor("#78d9ec"))
            grad.setColorAt(1.0, QColor("#8ab4f8"))
            painter.setBrush(grad)
            painter.setPen(QPen(QColor("#78d9ec"), 1.0))
        else:
            painter.setBrush(QColor("#232833"))
            painter.setPen(QPen(QColor("#353d4e"), 1.0))

        painter.drawRoundedRect(QRectF(1, 1, tw - 2, th - 2), r, r)

        # Sliding knob (position interpolated by the animation timer)
        knob_size = th - 6
        travel = tw - knob_size - 6
        kx = 3.0 + travel * max(0.0, min(1.0, self._knob_pos))
        ky = 3
        painter.setPen(Qt.PenStyle.NoPen)
        if self._knob_pos > 0.5:
            painter.setBrush(QColor("#071324"))
        else:
            painter.setBrush(QColor("#94a3b8"))
        painter.drawEllipse(QRectF(kx, ky, knob_size, knob_size))
        painter.end()


# ─── custom widget: gpu backend status indicator panel ───────────────────

class GpuBackendPanel(QWidget):
    """Real-time hardware acceleration status indicator.

    Queries ONNX Runtime graph-assignment APIs via session.record_ep_graph_assignment_info
    to display live status chips and node distribution for TensorRT, CUDA, and CPU.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        # Chips row
        chips_row = QHBoxLayout()
        chips_row.setSpacing(7)

        self._badge_trt = self._create_status_badge("Tensor:", "#10b981")
        self._badge_cuda = self._create_status_badge("CUDA:", "#10b981")
        self._badge_cpu = self._create_status_badge("CPU:", "#f59e0b")

        chips_row.addWidget(self._badge_trt["container"], 1)
        chips_row.addWidget(self._badge_cuda["container"], 1)
        chips_row.addWidget(self._badge_cpu["container"], 1)

        layout.addLayout(chips_row)

        # Details readout bar
        self._readout_label = QLabel(_("NEURAL ENGINE: Initializing acceleration graph..."))
        self._readout_label.setStyleSheet(
            "color: #94a3b8; font-family: 'Consolas', monospace; font-size: 8.5pt;"
        )
        self._readout_label.setWordWrap(True)
        self._readout_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self._readout_label)

        # Timer to poll backend status
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh_status)
        self._timer.start(1200)

        self.refresh_status()

    def _create_status_badge(self, name: str, active_color: str) -> dict:
        # Flat circle + label — no bordered chip (removes the box-in-box look)
        container = QWidget()
        hbox = QHBoxLayout(container)
        hbox.setContentsMargins(2, 1, 2, 1)
        hbox.setSpacing(5)

        dot = QLabel("●")
        dot.setStyleSheet(f"color: {_STATUS_COLOR_GRAY}; font-size: 11pt;")
        dot.setFixedWidth(16)
        dot.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl = QLabel(name)
        lbl.setStyleSheet("color: #cbd5e1; font-weight: 700; font-size: 8.5pt;")
        lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)

        state_lbl = QLabel("IDLE")
        state_lbl.setStyleSheet(
            f"color: {_STATUS_COLOR_GRAY}; font-size: 8pt; font-weight: 600;"
        )
        state_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        hbox.addWidget(dot)
        hbox.addWidget(lbl)
        hbox.addWidget(state_lbl)

        return {
            "container": container,
            "dot": dot,
            "label": lbl,
            "state": state_lbl,
            "active_color": active_color,
        }

    @staticmethod
    def _set_badge(badge: dict, color: str, text: str, bold: bool = False) -> None:
        badge["dot"].setStyleSheet(f"color: {color}; font-size: 11pt;")
        badge["state"].setText(text)
        weight = "700" if bold else "600"
        badge["state"].setStyleSheet(
            f"color: {color}; font-size: 8pt; font-weight: {weight};"
        )

    def refresh_status(self) -> None:
        try:
            from modules.processors.frame.face_swapper import get_backend_status
            status = get_backend_status()
        except Exception:
            status = {
                "model_loaded": False,
                "trt": {"active": False, "nodes": 0, "status": "Standby"},
                "cuda": {"active": False, "nodes": 0, "status": "Standby"},
                "cpu": {"active": False, "nodes": 0, "status": "Standby"},
                "provider": "Standby",
            }

        # Update TensorRT — green = active, white = ready, gray = idle
        trt_info = status.get("trt", {})
        if trt_info.get("active", False):
            nodes = trt_info.get("nodes", 0)
            self._set_badge(
                self._badge_trt, _STATUS_COLOR_GREEN,
                f"ACTIVE ({nodes}n)" if nodes else "ACTIVE", bold=True,
            )
        elif trt_info.get("status") == "Ready":
            self._set_badge(self._badge_trt, _STATUS_COLOR_WHITE, "READY")
        else:
            self._set_badge(self._badge_trt, _STATUS_COLOR_GRAY, "IDLE")

        # Update CUDA — green = active, white = ready, gray = idle
        cuda_info = status.get("cuda", {})
        if cuda_info.get("active", False):
            nodes = cuda_info.get("nodes", 0)
            self._set_badge(
                self._badge_cuda, _STATUS_COLOR_GREEN,
                f"ACTIVE ({nodes}n)" if nodes else "ACTIVE", bold=True,
            )
        elif cuda_info.get("status") == "Ready":
            self._set_badge(self._badge_cuda, _STATUS_COLOR_WHITE, "READY")
        else:
            self._set_badge(self._badge_cuda, _STATUS_COLOR_GRAY, "IDLE")

        # Update CPU — amber = fallback in use, gray = idle
        cpu_info = status.get("cpu", {})
        if cpu_info.get("active", False):
            nodes = cpu_info.get("nodes", 0)
            self._set_badge(
                self._badge_cpu, "#f59e0b",
                f"FALLBACK ({nodes}n)" if nodes else "ACTIVE", bold=True,
            )
        else:
            self._set_badge(self._badge_cpu, _STATUS_COLOR_GRAY, "IDLE")

        # Update summary readout
        if status.get("model_loaded", False):
            active_ep = status.get("provider", "Active")
            trt_n = trt_info.get("nodes", 0)
            cuda_n = cuda_info.get("nodes", 0)
            cpu_n = cpu_info.get("nodes", 0)
            total = trt_n + cuda_n + cpu_n
            msg = f"LIVE BACKEND: {active_ep} | GRAPH DISTRIBUTION: "
            parts = []
            if trt_n:
                parts.append(f"TRT={trt_n}")
            if cuda_n:
                parts.append(f"CUDA={cuda_n}")
            if cpu_n:
                parts.append(f"CPU={cpu_n}")
            msg += (", ".join(parts) if parts else "Accelerated")
            if total > 0:
                accel_pct = int(((trt_n + cuda_n) / total) * 100)
                msg += f" ({accel_pct}% GPU)"
            self._readout_label.setText(msg)
            self._readout_label.setStyleSheet("color: #8ab4f8; font-family: 'Consolas', monospace; font-size: 8.5pt;")
        else:
            self._readout_label.setText(_("Ready — click Start to initialize the engine."))
            self._readout_label.setStyleSheet("color: #94a3b8; font-family: 'Consolas', monospace; font-size: 8.5pt;")


# ─── source-face thumbnail widget ────────────────────────────────────────

class FaceThumbnail(QLabel):
    """Clickable square thumbnail with smooth rounded outline."""

    clicked = Signal(str)

    def __init__(self, image_path: str, size: int = THUMB_SIZE):
        super().__init__()
        self._path = image_path
        self.setFixedSize(size, size)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._selected = False
        self._apply_style()

        thumb = load_thumbnail(image_path, size)
        self.setPixmap(_bgr_to_qpixmap(thumb))
        self.setScaledContents(True)
        self.setToolTip(os.path.basename(image_path))

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._apply_style()

    def _apply_style(self) -> None:
        if self._selected:
            self.setStyleSheet(
                "border: 2.5px solid #8ab4f8; border-radius: 8px; background-color: #8ab4f825;"
            )
        else:
            self.setStyleSheet(
                "border: 1px solid #282f3d; border-radius: 8px; background-color: #141720;"
            )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._path)
        super().mousePressEvent(event)


# ─── main window ─────────────────────────────────────────────────────────

# ─── first-run / model-loading busy indicator ────────────────────────────

def _first_run_engine_build() -> bool:
    """True when TensorRT is active but no engine is cached yet.

    That combination means the next face-swapper load compiles a GPU engine
    (the slow, one-time "first run" step), so the busy dialog can say so
    instead of a generic "loading".
    """
    try:
        import glob

        providers = getattr(modules.globals, "execution_providers", []) or []
        trt_active = any(
            (p if isinstance(p, str) else p[0]) == "TensorrtExecutionProvider"
            for p in providers
        )
        if not trt_active:
            return False
        cache_dir = os.path.join(CONFIG_DIR, "trt_cache")
        return len(glob.glob(os.path.join(cache_dir, "*.engine"))) == 0
    except Exception:
        return False


class _BusyDialog(QDialog):
    """Modal "please wait" dialog with a live spinner and elapsed timer.

    Shown while one-time heavy work (model download / first-run TensorRT
    engine compile) runs on a background thread, so the user can see the app
    is busy and how long it has been working — instead of a frozen window.
    """

    _SPINNER_FRAMES = ("◐", "◓", "◑", "◒")

    def __init__(self, parent: Optional[QWidget], message: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("Working"))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self.setFixedSize(480, 210)
        self.setStyleSheet("QDialog { background-color: #0d0f14; }")
        if parent is not None:
            pg = parent.frameGeometry()
            self.move(
                pg.center().x() - self.width() // 2,
                pg.center().y() - self.height() // 2,
            )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 18)
        outer.setSpacing(14)

        row = QHBoxLayout()
        row.setSpacing(14)

        self._spinner = QLabel(self._SPINNER_FRAMES[0])
        self._spinner.setStyleSheet("color: #22c55e; font-size: 28pt;")
        self._spinner.setFixedWidth(40)
        self._spinner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self._spinner, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setSpacing(5)
        self._message = QLabel(message)
        self._message.setWordWrap(True)
        self._message.setStyleSheet(
            "color: #e5e7eb; font-size: 11pt; font-weight: 600;"
        )
        col.addWidget(self._message)

        self._hint = QLabel(
            _("The app is not frozen — it is preparing and will start automatically.")
        )
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: #9ca3af; font-size: 9pt;")
        col.addWidget(self._hint)
        row.addLayout(col, 1)

        outer.addLayout(row)

        self._elapsed = QLabel("Elapsed 00:00")
        self._elapsed.setStyleSheet("color: #6b7280; font-size: 9pt;")
        self._elapsed.setAlignment(Qt.AlignmentFlag.AlignRight)
        outer.addWidget(self._elapsed)

        self._frame_i = 0
        self._start_time = time.time()
        self._spin_timer = QTimer(self)
        self._spin_timer.timeout.connect(self._advance_spinner)
        self._spin_timer.start(90)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._update_elapsed)
        self._elapsed_timer.start(500)

    def _advance_spinner(self) -> None:
        self._frame_i = (self._frame_i + 1) % len(self._SPINNER_FRAMES)
        self._spinner.setText(self._SPINNER_FRAMES[self._frame_i])

    def _update_elapsed(self) -> None:
        secs = int(time.time() - self._start_time)
        mins, s = divmod(secs, 60)
        self._elapsed.setText(f"Elapsed {mins:02d}:{s:02d}")

    def set_message(self, message: str) -> None:
        self._message.setText(message)

    def closeEvent(self, event) -> None:
        self._spin_timer.stop()
        self._elapsed_timer.stop()
        super().closeEvent(event)


class _ModelInitWorker(QThread):
    """Loads the face analyser + swapper models on a background thread.

    The first run may download models and compile a TensorRT engine for the
    GPU (1-5 min). Doing that off the UI thread keeps the busy dialog
    animated and the window responsive instead of frozen.
    """

    progress = Signal(str)
    finished_ok = Signal()
    failed = Signal(str)

    def run(self) -> None:
        try:
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper

            self.progress.emit(_("Loading face-detection model…"))
            get_face_analyser()

            if _first_run_engine_build():
                self.progress.emit(
                    _("Building the GPU engine for the face swapper — "
                      "first run only, this can take 1-5 minutes.")
                )
            else:
                self.progress.emit(_("Loading face-swapper model…"))
            get_face_swapper()

            self.finished_ok.emit()
        except Exception as exc:  # surface any load failure to the user
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        load_switch_states()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb

        self._thumbnails: List[FaceThumbnail] = []
        self._selected_thumb: Optional[FaceThumbnail] = None
        self._crossfade_timer: Optional[QTimer] = None
        self._pending_library_root: Optional[str] = None

        # Busy state for first-run model loading / TensorRT engine build.
        self._init_worker: Optional[_ModelInitWorker] = None
        self._busy_dialog: Optional[_BusyDialog] = None
        self._busy_timer: Optional[QTimer] = None
        self._load_message: str = ""

        self.setWindowTitle(
            f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
        )
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))
        self.setMinimumSize(ROOT_WIDTH, ROOT_MIN_HEIGHT)
        self.resize(ROOT_WIDTH, ROOT_HEIGHT)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 9, 12, 8)
        layout.setSpacing(7)

        # Card 1: Source image library
        layout.addWidget(self._build_library_card(), 1)

        # Card 2: Neural Engine Acceleration (Live GPU Backend Status)
        layout.addWidget(self._build_backend_card())

        # Card 3: Inference & Compositing Options
        layout.addWidget(self._build_options_card())

        # Card 4: Refinement & Blend Parameters
        layout.addWidget(self._build_refinement_card())

        # Card 5: Optical Sensor & Stream Pipeline (Large Device Input, Small Format/Scale)
        layout.addWidget(self._build_camera_card())

        # Bottom Footer Bar
        layout.addLayout(self._build_footer_bar())

        if modules.globals.face_library_root:
            self._pending_library_root = modules.globals.face_library_root
            QTimer.singleShot(0, self._deferred_load_library)
        else:
            self._update_live_button_state()

    def _deferred_load_library(self) -> None:
        if self._pending_library_root:
            self._populate_library(self._pending_library_root)
            self._pending_library_root = None
        self._update_live_button_state()

    # ── 1. source face repository card ───────────────────────────────────

    def _build_library_card(self) -> QGroupBox:
        card = QGroupBox(_("SOURCE IMAGE LIBRARY"))
        outer = QVBoxLayout(card)
        outer.setSpacing(6)

        # Top row: Browse button and mounted path
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.btn_load_folder = QPushButton(_("📁 BROWSE"))
        self.btn_load_folder.setMinimumSize(104, 30)
        self.btn_load_folder.setToolTip(
            _("Select directory containing source face images. "
              "Subfolders will be indexed into categorized groups.")
        )
        self.btn_load_folder.clicked.connect(self._on_load_folder)
        top_row.addWidget(self.btn_load_folder)

        self._library_path_label = QLabel(_("No folder selected"))
        self._library_path_label.setObjectName("pathLabel")
        self._library_path_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._library_path_label.setWordWrap(False)
        top_row.addWidget(self._library_path_label, 1)
        outer.addLayout(top_row)

        # Picture list scroll area
        self._library_scroll = QScrollArea()
        self._library_scroll.setWidgetResizable(True)
        self._library_scroll.setMinimumHeight(LIBRARY_MIN_HEIGHT)
        self._library_scroll.setStyleSheet(
            "QScrollArea { background-color: #14161d; border: 1px solid #242833; border-radius: 12px; }"
        )
        self._library_scroll.viewport().setStyleSheet("background-color: #14161d; border: none;")
        self._library_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._library_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        outer.addWidget(self._library_scroll, 1)

        self._library_body = QWidget()
        self._library_body.setStyleSheet("background-color: #14161d; border: none;")
        self._library_body_layout = QVBoxLayout(self._library_body)
        self._library_body_layout.setContentsMargins(6, 6, 6, 8)
        self._library_body_layout.setSpacing(6)
        self._library_scroll.setWidget(self._library_body)

        # Initial placeholder
        self._show_library_placeholder(_("No images yet\nChoose Browse to select a folder."))

        return card

    def _show_library_placeholder(self, message: str) -> None:
        placeholder = QFrame()
        placeholder.setStyleSheet(
            "QFrame { background-color: #13161e; border: 1.5px dashed #282f3d; "
            "border-radius: 10px; margin: 10px; }"
        )
        p_layout = QVBoxLayout(placeholder)
        p_layout.setContentsMargins(12, 12, 12, 12)
        p_layout.setSpacing(4)

        icon_lbl = QLabel("👤")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("font-size: 20pt; color: #475569;")
        p_layout.addWidget(icon_lbl)

        msg_lbl = QLabel(message)
        msg_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        msg_lbl.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-weight: 500;")
        p_layout.addWidget(msg_lbl)

        self._library_body_layout.addWidget(placeholder)

    def _on_load_folder(self) -> None:
        global _RECENT_LIBRARY_DIR
        folder = QFileDialog.getExistingDirectory(
            self,
            _("Select Face Repository Directory"),
            _RECENT_LIBRARY_DIR or "",
        )
        if not folder:
            return
        _RECENT_LIBRARY_DIR = folder
        modules.globals.face_library_root = folder
        save_switch_states()
        self._populate_library(folder)

    def _populate_library(self, root: str) -> None:
        self._thumbnails.clear()
        self._selected_thumb = None
        while self._library_body_layout.count():
            item = self._library_body_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        self._library_path_label.setText(root)

        groups = scan_face_library(root)
        modules.globals.face_library_groups = groups

        if not groups:
            self._show_library_placeholder(_("NO VALID IMAGES FOUND\nThe selected directory does not contain supported image formats (.jpg, .png, etc.)."))
            return

        for group in groups:
            section = QFrame()
            section.setStyleSheet("background: transparent; border: none;")
            sec_layout = QVBoxLayout(section)
            sec_layout.setContentsMargins(1, 1, 1, 3)
            sec_layout.setSpacing(3)

            label = QLabel(group["label"].upper())
            label.setObjectName("libraryGroupLabel")
            sec_layout.addWidget(label)

            grid_host = QWidget()
            grid_host.setStyleSheet("background: transparent; border: none;")
            grid = QGridLayout(grid_host)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(6)

            for idx, img_path in enumerate(group["images"]):
                thumb = FaceThumbnail(img_path, size=THUMB_SIZE)
                thumb.clicked.connect(self._on_face_chosen)
                if img_path == modules.globals.source_path:
                    thumb.set_selected(True)
                    self._selected_thumb = thumb
                self._thumbnails.append(thumb)
                grid.addWidget(thumb, idx // THUMBS_PER_ROW, idx % THUMBS_PER_ROW)

            # Accurately size category box according to space required
            n_images = len(group["images"])
            n_rows = max(1, (n_images + THUMBS_PER_ROW - 1) // THUMBS_PER_ROW)
            grid_height = n_rows * THUMB_SIZE + max(0, n_rows - 1) * 6
            grid_host.setFixedHeight(grid_height)
            grid_host.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            sec_layout.addWidget(grid_host)
            section.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._library_body_layout.addWidget(section)

        # Generous bottom padding to prevent bottom thumbnails from being clipped under the scroll view
        self._library_body_layout.addSpacing(4)

    def _on_face_chosen(self, path: str) -> None:
        for t in self._thumbnails:
            t.set_selected(False)
        for t in self._thumbnails:
            if t._path == path:
                t.set_selected(True)
                self._selected_thumb = t
                break

        prev = modules.globals.source_path
        modules.globals.source_prev_path = prev
        modules.globals.source_curr_path = path
        modules.globals.source_path = path

        fname = os.path.basename(path)
        self._update_live_button_state()

        if prev and prev != path:
            modules.globals.source_crossfade_alpha = 0.0
            self._start_crossfade_timer()
        else:
            modules.globals.source_crossfade_alpha = 1.0

        update_status(f"Selected identity: {fname}")

    def _update_live_button_state(self) -> None:
        has_source = bool(modules.globals.source_path)
        can_start = has_source and getattr(self, "_camera_available", False)
        self.btn_live.setEnabled(can_start)
        if not has_source:
            self.btn_live.setToolTip(_("Pick an image first."))
        elif not getattr(self, "_camera_available", False):
            self.btn_live.setToolTip(_("No camera device is available."))
        else:
            self.btn_live.setToolTip(_("Start the camera stream."))

    def _start_crossfade_timer(self) -> None:
        duration = modules.globals.CROSSFADE_MS
        start = time.perf_counter()

        if self._crossfade_timer is not None:
            self._crossfade_timer.stop()

        self._crossfade_timer = QTimer(self)

        def tick():
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            a = min(1.0, elapsed_ms / duration)
            modules.globals.source_crossfade_alpha = a
            if a >= 1.0:
                self._crossfade_timer.stop()
                self._crossfade_timer = None
                modules.globals.source_prev_path = None

        self._crossfade_timer.timeout.connect(tick)
        self._crossfade_timer.start(16)

    # ── 2. gpu backend status indicator panel ────────────────────────────

    def _build_backend_card(self) -> QGroupBox:
        card = QGroupBox(_("PROCESSING BACKEND"))
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(8, 9, 8, 6)
        self._backend_panel = GpuBackendPanel(card)
        vbox.addWidget(self._backend_panel)
        return card

    # ── 3. inference & compositing options card ──────────────────────────

    def _build_options_card(self) -> QGroupBox:
        card = QGroupBox(_("STREAM OPTIONS"))
        grid = QGridLayout(card)
        grid.setContentsMargins(8, 8, 8, 5)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)

        def make(field, label, tip):
            sw = CyberSwitch(_(label), getattr(modules.globals, field), _(tip))
            sw.toggled.connect(
                lambda v, f=field: (setattr(modules.globals, f, v), save_switch_states())
            )
            return sw

        self.sw_many_faces = make(
            "many_faces",
            "Track Multiple Faces",
            "Swap every detected subject in frame simultaneously rather than solely the primary subject"
        )
        self.sw_color_fix = make(
            "color_correction",
            "Color Correction",
            "Neutralize cool or bluish sensor tint on certain webcam models"
        )
        self.sw_show_fps = make(
            "show_fps",
            "Show FPS",
            "Display live performance telemetry and frames-per-second on output preview"
        )
        self.sw_live_mirror = make(
            "live_mirror",
            "Mirror Preview",
            "Flip live webcam feed horizontally for natural mirror-like viewing"
        )
        self.sw_bald_mode = CyberSwitch(
            _("Forehead Edge"),
            modules.globals.alpha_preset == "bald",
            _("Tighten upper paste boundary to prevent source hair from blending onto bald or receding subjects (requires engine restart)."),
        )
        self.sw_bald_mode.toggled.connect(self._on_bald_mode_change)

        items = [
            self.sw_many_faces, self.sw_color_fix,
            self.sw_show_fps, self.sw_live_mirror,
            self.sw_bald_mode,
        ]
        for i, w in enumerate(items):
            grid.addWidget(w, i // 2, i % 2)

        return card

    # ── 4. refinement & blend parameters (scrubbable number boxes) ───────

    def _build_refinement_card(self) -> QGroupBox:
        card = QGroupBox(_("IMAGE ADJUSTMENTS"))
        grid = QGridLayout(card)
        grid.setContentsMargins(8, 8, 8, 5)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)

        # Blend Opacity
        lbl_opacity = QLabel(_("Blend"))
        lbl_opacity.setObjectName("sectionTitle")
        lbl_opacity.setToolTip(_("Interpolation intensity between swapped face and original frame (0.00 = Passthrough, 1.00 = Full Swap)"))
        grid.addWidget(lbl_opacity, 0, 0)

        self.box_transparency = ScrubbableNumberBox(
            0.0, 1.0, getattr(modules.globals, "opacity", 1.0),
            step=0.01, decimals=2, suffix=""
        )
        self.box_transparency.valueChanged.connect(self._on_transparency_change)
        grid.addWidget(self.box_transparency, 0, 1)

        # Edge Sharpness
        lbl_sharpness = QLabel(_("Sharpness"))
        lbl_sharpness.setObjectName("sectionTitle")
        lbl_sharpness.setToolTip(_("High-pass detail filter applied to swapped identity (0.0 = Natural Soft, 5.0 = Ultra Crisp)"))
        grid.addWidget(lbl_sharpness, 1, 0)

        self.box_sharpness = ScrubbableNumberBox(
            0.0, 5.0, getattr(modules.globals, "sharpness", 0.0),
            step=0.1, decimals=1, suffix=""
        )
        self.box_sharpness.valueChanged.connect(self._on_sharpness_change)
        grid.addWidget(self.box_sharpness, 1, 1)

        # Mouth Region Mask
        lbl_mouth = QLabel(_("Mouth Mask"))
        lbl_mouth.setObjectName("sectionTitle")
        lbl_mouth.setToolTip(_("Preserve original mouth and speech articulators (0% = Full Swap, 100% = Preserve Natural Mouth)"))
        grid.addWidget(lbl_mouth, 2, 0)

        self.box_mouth = ScrubbableNumberBox(
            0.0, 100.0, getattr(modules.globals, "mouth_mask_size", 0.0),
            step=1.0, decimals=0, suffix="%"
        )
        self.box_mouth.valueChanged.connect(self._on_mouth_mask_change)
        grid.addWidget(self.box_mouth, 2, 1)

        grid.setColumnStretch(1, 1)
        return card

    # ── 5. optical sensor & stream pipeline card ─────────────────────────

    def _build_camera_card(self) -> QGroupBox:
        card = QGroupBox(_("CAMERA & STREAM"))
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(8, 9, 8, 6)
        vbox.setSpacing(6)

        # ── Primary row: camera selection and stream controls ──
        device_row = QHBoxLayout()
        device_row.setSpacing(7)

        self._camera_indices, self._camera_names = get_available_cameras()
        self._camera_available = bool(
            self._camera_names
            and self._camera_names[0] != "No optical devices detected"
        )
        device_label = QLabel(_("Device:"))
        device_label.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-weight: 500;")
        device_row.addWidget(device_label)

        self.cb_camera = QComboBox()
        self.cb_camera.setObjectName("cbSmall")
        self.cb_camera.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cb_camera.setMinimumContentsLength(10)
        self.cb_camera.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        if not self._camera_available:
            self.cb_camera.addItem("No optical devices detected")
            self.cb_camera.setEnabled(False)
        else:
            self.cb_camera.addItems(self._camera_names)
        device_row.addWidget(self.cb_camera, 1)

        self.btn_live = QPushButton(_("⚡ START"))
        self.btn_live.setObjectName("btnPrimaryLarge")
        self.btn_live.setMinimumSize(120, 36)
        self.btn_live.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.btn_live.clicked.connect(self._on_live)
        device_row.addWidget(self.btn_live, 1)

        self.btn_destroy = QPushButton(_("QUIT"))
        self.btn_destroy.setObjectName("btnDangerLarge")
        self.btn_destroy.setMinimumSize(72, 36)
        self.btn_destroy.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.btn_destroy.clicked.connect(lambda: self._destroy_cb())
        device_row.addWidget(self.btn_destroy)

        vbox.addLayout(device_row)
        self._update_live_button_state()

        # ── Secondary Row: Small Capture Format & Small Detector Scale ──
        settings_row = QHBoxLayout()
        settings_row.setSpacing(10)

        # Small format sub-group
        format_layout = QHBoxLayout()
        format_layout.setSpacing(8)
        lbl_res = QLabel(_("Resolution"))
        lbl_res.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-weight: 500;")
        format_layout.addWidget(lbl_res)

        self.cb_resolution = QComboBox()
        self.cb_resolution.setObjectName("cbSmall")
        self.cb_resolution.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cb_resolution.setMinimumContentsLength(10)
        self.cb_resolution.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self._resolution_options = [
            ("Native Auto", None),
            ("640 x 480 (VGA)", (640, 480)),
            ("480 x 640 (VGA Portrait)", (480, 640)),
            ("960 x 540 (qHD)", (960, 540)),
            ("540 x 960 (qHD Portrait)", (540, 960)),
            ("1280 x 720 (HD 720p)", (1280, 720)),
            ("720 x 1280 (HD Portrait)", (720, 1280)),
            ("1920 x 1080 (FHD 1080p)", (1920, 1080)),
            ("1080 x 1920 (FHD Portrait)", (1080, 1920)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)

        cur = modules.globals.capture_resolution
        idx = 0
        if cur is not None:
            want = tuple(cur)
            for i, (_label, wh) in enumerate(self._resolution_options):
                if wh == want:
                    idx = i
                    break
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_("Hardware sensor capture resolution."))
        format_layout.addWidget(self.cb_resolution, 1)
        settings_row.addLayout(format_layout, 1)

        # Small detector scale sub-group
        det_layout = QHBoxLayout()
        det_layout.setSpacing(8)
        lbl_det = QLabel(_("Detection"))
        lbl_det.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-weight: 500;")
        det_layout.addWidget(lbl_det)

        self.cb_det_size = QComboBox()
        self.cb_det_size.setObjectName("cbSmall")
        self.cb_det_size.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cb_det_size.setMinimumContentsLength(8)
        self.cb_det_size.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v} px")
        cur_det = int(getattr(modules.globals, "det_size", modules.globals.DEFAULT_DET_SIZE))
        if cur_det not in self._det_size_options:
            cur_det = modules.globals.DEFAULT_DET_SIZE
        self.cb_det_size.setCurrentIndex(self._det_size_options.index(cur_det))
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_("Face detection input scale."))
        det_layout.addWidget(self.cb_det_size, 1)
        settings_row.addLayout(det_layout, 1)

        vbox.addLayout(settings_row)
        return card

    # ── 6. bottom footer bar ─────────────────────────────────────────────

    def _build_footer_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.setSpacing(12)

        # Bottom-Left: GitHub hyperlink
        footer_link = QLabel("GitHub")
        footer_link.setObjectName("footerLink")
        footer_link.setCursor(Qt.CursorShape.PointingHandCursor)
        footer_link.setToolTip("Open the E.Box CAM repository on GitHub")
        footer_link.mousePressEvent = lambda _e: webbrowser.open("https://github.com/ElectronicBox")
        bar.addWidget(footer_link)

        # Center: Live status indicator & message ticker
        center_host = QWidget()
        ch_layout = QHBoxLayout(center_host)
        ch_layout.setContentsMargins(0, 0, 0, 0)
        ch_layout.setSpacing(6)

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet(
            f"color: {_STATUS_COLOR_GRAY}; font-size: 9pt;"
        )
        ch_layout.addWidget(self._status_dot)

        self._status_label = QLabel(_("Engine Ready"))
        self._status_label.setObjectName("statusLabel")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ch_layout.addWidget(self._status_label)

        bar.addWidget(center_host, 1)

        # Bottom-Right: Developer By SAM ❤ (red heart)
        footer_author = QLabel(
            'Developer By SAM&nbsp;<span style="color:#ef2b45; font-size:11pt;">❤</span>'
        )
        footer_author.setObjectName("footerAuthor")
        footer_author.setTextFormat(Qt.TextFormat.RichText)
        bar.addWidget(footer_author)

        return bar

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)
        self._status_dot.setStyleSheet(
            f"color: {_status_color(text)}; font-size: 9pt;"
        )

    def _on_resolution_change(self, idx: int) -> None:
        if not (0 <= idx < len(self._resolution_options)):
            return
        _label, wh = self._resolution_options[idx]
        modules.globals.capture_resolution = wh
        save_switch_states()
        if wh is None:
            update_status("Resolution: Native Auto")
        else:
            update_status(f"Resolution set: {wh[0]}x{wh[1]}")

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(f"Detection size: {v}x{v}")

    def _on_bald_mode_change(self, value: bool) -> None:
        modules.globals.alpha_preset = "bald" if value else "standard"
        save_switch_states()
        update_status("Forehead contour trim configured (restart required for new alpha mask).")

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        save_switch_states()

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0

    def _on_live(self) -> None:
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No optical camera device available")
            return
        if modules.globals.source_path is None:
            update_status("Please select a source identity from the repository first")
            return
        # Ignore extra clicks while the models are already loading.
        if self._init_worker is not None and self._init_worker.isRunning():
            return

        camera_index = self._camera_indices[idx]
        self._load_message = _("Loading models — please wait…")

        self.btn_live.setEnabled(False)
        self.btn_live.setText(_("⏳ WAIT…"))
        update_status(self._load_message)

        self._init_worker = _ModelInitWorker(self)
        self._init_worker.camera_index = camera_index
        self._init_worker.progress.connect(self._on_load_progress)
        self._init_worker.finished_ok.connect(self._on_model_ready)
        self._init_worker.failed.connect(self._on_model_failed)

        # Only pop the modal dialog if loading is still running after a short
        # grace period, so already-cached (fast) loads don't flicker it.
        self._busy_timer = QTimer(self)
        self._busy_timer.setSingleShot(True)
        self._busy_timer.setInterval(400)
        self._busy_timer.timeout.connect(self._show_busy_dialog)
        self._busy_timer.start()

        self._init_worker.start()

    def _on_load_progress(self, message: str) -> None:
        self._load_message = message
        update_status(message)
        if self._busy_dialog is not None:
            self._busy_dialog.set_message(message)

    def _show_busy_dialog(self) -> None:
        if self._init_worker is None or not self._init_worker.isRunning():
            return
        if self._busy_dialog is not None:
            return
        self._busy_dialog = _BusyDialog(
            self, self._load_message or _("Preparing the neural engine…")
        )
        self._busy_dialog.show()

    def _on_model_ready(self) -> None:
        camera_index = getattr(self._init_worker, "camera_index", None)
        self._finish_busy()
        if hasattr(self, "_backend_panel"):
            self._backend_panel.refresh_status()
        if camera_index is not None:
            _open_webcam_preview(camera_index)

    def _on_model_failed(self, message: str) -> None:
        self._finish_busy()
        update_status(f"Error loading models: {message}")

    def _finish_busy(self) -> None:
        if self._busy_timer is not None:
            self._busy_timer.stop()
            self._busy_timer = None
        if self._busy_dialog is not None:
            self._busy_dialog.close()
            self._busy_dialog.deleteLater()
            self._busy_dialog = None
        self.btn_live.setText(_("⚡ START"))
        self._update_live_button_state()

    def closeEvent(self, event):
        self._destroy_cb()
        event.accept()


# ─── webcam preview window ───────────────────────────────────────────────

class _CaptureWorker(QThread):
    def __init__(self, cap, capture_queue: queue.Queue,
                 stop_event: threading.Event, wake_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event
        self._wake = wake_event

    def run(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                self._stop.set()
                break
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass
            self._wake.set()


class _ProcessingWorker(QThread):
    """Reads raw frames, runs detect + swap, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event,
                 camera_fps: float, wake_event: threading.Event):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps
        self._wake = wake_event

    def _load_source_face(self, path: Optional[str]):
        if not path:
            return None
        img = imread_unicode(path)
        if img is None:
            return None
        return get_one_face(img)

    def run(self) -> None:
        cv2.setNumThreads(1)

        face_cache: Dict[str, object] = {}

        def get_face_for(path: Optional[str]):
            if not path:
                return None
            if path not in face_cache:
                face_cache[path] = self._load_source_face(path)
                if len(face_cache) > 4:
                    face_cache.pop(next(iter(face_cache)))
            return face_cache.get(path)

        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        det_interval = max(1, round(self._fps * 0.08))

        while not self._stop.is_set():
            self._wake.wait(timeout=0.1)
            self._wake.clear()

            frame = None
            try:
                frame = self._cq.get_nowait()
            except queue.Empty:
                pass
            if frame is None:
                continue

            temp_frame = frame
            if modules.globals.live_mirror:
                temp_frame = gpu_flip(temp_frame, 1)

            frame_processors = get_frame_processors_modules(
                modules.globals.frame_processors
            )
            swapper = next(
                (fp for fp in frame_processors if fp.NAME == "EBOX.FACE-SWAPPER"),
                None,
            )

            det_count += 1
            if det_count % det_interval == 0:
                if modules.globals.many_faces:
                    cached_target_face = None
                    cached_many_faces = detect_many_faces_fast(temp_frame)
                else:
                    cached_target_face = detect_one_face_fast(temp_frame)
                    cached_many_faces = None

            cached_faces = None
            if cached_many_faces:
                cached_faces = cached_many_faces
            elif cached_target_face is not None:
                cached_faces = [cached_target_face]

            if modules.globals.mouth_mask and cached_faces:
                ensure_landmarks(temp_frame, cached_faces)

            alpha = modules.globals.source_crossfade_alpha
            curr_path = modules.globals.source_curr_path or modules.globals.source_path
            prev_path = modules.globals.source_prev_path

            curr_face = get_face_for(curr_path)
            prev_face = get_face_for(prev_path) if (prev_path and alpha < 1.0) else None

            if swapper is not None and curr_face is not None:
                blended_face = curr_face
                if prev_face is not None and 0.0 < alpha < 1.0:
                    try:
                        emb = (prev_face.normed_embedding * (1.0 - alpha) +
                               curr_face.normed_embedding * alpha)
                        emb = emb / max(np.linalg.norm(emb), 1e-6)
                        blended_face = curr_face.copy()
                        blended_face.normed_embedding = emb.astype(np.float32)
                    except Exception:
                        blended_face = curr_face

                if cached_many_faces:
                    result = temp_frame.copy()
                    swapped_bboxes = []
                    for t_face in cached_many_faces:
                        result = swapper.swap_face(blended_face, t_face, result)
                        if hasattr(t_face, "bbox") and t_face.bbox is not None:
                            swapped_bboxes.append(t_face.bbox.astype(int))
                    temp_frame = swapper.apply_post_processing(result, swapped_bboxes)
                elif cached_target_face is not None:
                    temp_frame = swapper.swap_face(
                        blended_face, cached_target_face, temp_frame
                    )
                    bboxes = []
                    if cached_target_face.bbox is not None:
                        bboxes.append(cached_target_face.bbox.astype(int))
                    temp_frame = swapper.apply_post_processing(temp_frame, bboxes)

            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                frame_count = 0
                prev_time = current_time

            if modules.globals.show_fps:
                cv2.putText(
                    temp_frame, f"FPS: {fps:.1f}", (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 217, 236), 2,
                )

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass


class WebcamPreviewWindow(QWidget):
    def __init__(self, camera_index: int):
        super().__init__()
        self.setWindowTitle(f"{modules.metadata.name} — Live Stream Preview")
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))
        self.setStyleSheet("background-color: #0d0f14;")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._image_label.setScaledContents(False)
        self._image_label.setMinimumSize(1, 1)
        layout.addWidget(self._image_label, 1)

        self._cap = VideoCapturer(camera_index)
        req = modules.globals.capture_resolution
        if req is None:
            req_w, req_h = 0, 0
        else:
            req_w, req_h = req
        if not self._cap.start(req_w, req_h, 60):
            update_status("Failed to start optical camera stream")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Optical stream running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        cw = max(1, self._cap.actual_width)
        ch = max(1, self._cap.actual_height)
        max_dim = 640
        if cw >= ch:
            win_w = max_dim
            win_h = int(max_dim * ch / cw)
        else:
            win_h = max_dim
            win_w = int(max_dim * cw / ch)
        self.resize(win_w, win_h)

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event, self._wake_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event,
            camera_fps, self._wake_event
        )
        self._capture_worker.start()
        self._processing_worker.start()

        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        lw = self._image_label.width()
        lh = self._image_label.height()
        bgr_frame = fit_image_to_size(bgr_frame, lw, lh)
        self._image_label.setPixmap(_bgr_to_qpixmap(bgr_frame))

    def closeEvent(self, event) -> None:
        stop = getattr(self, "_stop_event", None)
        if stop is not None:
            stop.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        for attr in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, attr, None)
            if worker is not None:
                try:
                    worker.wait(2000)
                except Exception:
                    pass
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
        event.accept()


def _open_webcam_preview(camera_index: int) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    _WEBCAM_PREVIEW.show()


# ─── entry point ─────────────────────────────────────────────────────────

class _Window:
    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _LANG, _BRIDGE

    if platform.system() == "Windows":
        import ctypes
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ebox.cam.app.1.0")
        except Exception:
            pass

    _LANG = LanguageManager(lang)
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _APP.setStyleSheet(QSS)
    if os.path.exists(ICON_PATH):
        _APP.setWindowIcon(QIcon(ICON_PATH))

    _BRIDGE = _UIBridge()
    _MAIN = MainWindow(start, destroy)

    _BRIDGE.statusChanged.connect(_MAIN.set_status)

    return _Window(_APP, _MAIN)
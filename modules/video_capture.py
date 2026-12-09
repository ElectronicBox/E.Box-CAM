import cv2
import numpy as np
import time
from typing import Optional, Tuple, Callable
import platform
import threading

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph


class VideoCapturer:
    def __init__(self, device_index: int):
        self.device_index = device_index
        self.frame_callback = None
        self._current_frame = None
        self._frame_ready = threading.Event()
        self.is_running = False
        self.cap = None
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0

        if platform.system() == "Windows":
            self.graph = FilterGraph()
            devices = self.graph.get_input_devices()
            if self.device_index >= len(devices):
                raise ValueError(
                    f"Invalid device index {device_index}. Available devices: {len(devices)}"
                )

    def start(self, width: int = 0, height: int = 0, fps: int = 60) -> bool:
        try:
            self.cap = None
            if platform.system() == "Windows":
                for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                    try:
                        self.cap = cv2.VideoCapture(self.device_index, backend)
                    except Exception:
                        self.cap = None
                        continue
                    if self.cap is not None and self.cap.isOpened():
                        break
                    if self.cap is not None:
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                    self.cap = None
            elif platform.system() == "Linux":
                self.cap = cv2.VideoCapture(f"/dev/video{self.device_index}")
            else:
                self.cap = cv2.VideoCapture(self.device_index)

            if not self.cap or not self.cap.isOpened():
                raise RuntimeError(
                    f"Failed to open camera index {self.device_index}"
                )

            try:
                self.cap.set(cv2.CAP_PROP_FOURCC,
                             cv2.VideoWriter_fourcc(*'MJPG'))
            except Exception:
                pass
            if width > 0 and height > 0:
                try:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                except Exception:
                    pass
            try:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
            except Exception:
                pass

            probe_w = probe_h = 0
            for _ in range(10):
                ok, probe = self.cap.read()
                if ok and probe is not None and probe.size > 0:
                    probe_h, probe_w = probe.shape[:2]
                    break

            if probe_w == 0 or probe_h == 0:
                probe_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                probe_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            self.actual_width = probe_w
            self.actual_height = probe_h

            reported_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.actual_fps = self._measure_fps(
                warmup=5, fallback=reported_fps or fps
            )

            print(
                f"[VideoCapturer] {self.actual_width}x{self.actual_height} "
                f"@ {self.actual_fps:.1f}fps (reported={reported_fps:.0f})",
                flush=True,
            )

            self.is_running = True
            return True

        except Exception as e:
            print(f"Failed to start capture: {str(e)}")
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
            self.cap = None
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_running or self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        if ret and frame is not None:
            self._current_frame = frame
            if self.frame_callback:
                self.frame_callback(frame)
            return True, frame
        return False, None

    def release(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.is_running = False

    def _measure_fps(self, warmup: int = 5,
                     fallback: float = 30.0) -> float:
        try:
            for _ in range(warmup):
                self.cap.read()
            t0 = time.perf_counter()
            count = 0
            while True:
                ret, _ = self.cap.read()
                if not ret:
                    return fallback
                count += 1
                if time.perf_counter() - t0 >= 0.5:
                    break
            elapsed = time.perf_counter() - t0
            if elapsed <= 0 or count == 0:
                return fallback
            return count / elapsed
        except Exception:
            return fallback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self.frame_callback = callback
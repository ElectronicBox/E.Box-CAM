"""Shared path constants for the E.Box Cam project."""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
CONFIG_DIR = os.path.join(ROOT_DIR, "config")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
ICON_PATH = os.path.join(ASSETS_DIR, "E.Box CAM.ico")
SWITCH_STATES_PATH = os.path.join(CONFIG_DIR, "switch_states.json")

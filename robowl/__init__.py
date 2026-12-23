"""Robowl: a simulated human-sized robot that bowls a cricket ball with a five-finger hand."""
import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")          # draw without a screen; must be set before MuJoCo loads

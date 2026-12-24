"""Explicit, on-demand desktop screenshot capture."""

from mss import tools
import mss


def capture_screen() -> bytes:
    """Capture the primary display as PNG; call only for an explicit screen request."""
    with mss.mss() as capture:
        if not capture.monitors:
            raise RuntimeError("No display is available for screenshot capture")
        screenshot = capture.grab(capture.monitors[1])
        return tools.to_png(screenshot.rgb, screenshot.size)

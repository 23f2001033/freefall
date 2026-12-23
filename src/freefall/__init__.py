"""Freefall: a sub-second, voice-driven computer-use agent."""

import os as _os

# OpenCV's thread pool busy-waits after every parallel call by default. The
# observer calls OpenCV on every changed frame, so with a ticking clock on screen
# the pool never sleeps: about 30-40% of a core spent spinning while idle.
# Blocking workers cost microseconds per call and nothing at idle.
# Read once when cv2 loads, so this must run before anything imports cv2.
for _k in ("OPENCV_THREAD_POOL_ACTIVE_WAIT_WORKER", "OPENCV_THREAD_POOL_ACTIVE_WAIT_MAIN"):
    _os.environ.setdefault(_k, "0")

__version__ = "0.1.0"

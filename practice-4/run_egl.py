"""Run a practice script with Mesa's surfaceless EGL platform."""
import os
from pathlib import Path
import runpy
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ["EGL_PLATFORM"] = "surfaceless"

from mujoco import egl
from OpenGL import GL

def create_display():
    display = egl.EGL.eglGetDisplay(egl.EGL.EGL_DEFAULT_DISPLAY)
    egl.EGL.eglInitialize(display, None, None)
    return display

egl.create_initialized_egl_device_display = create_display
make_current = egl.GLContext.make_current
renderer_logged = False

def log_renderer(context):
    global renderer_logged
    make_current(context)
    if not renderer_logged:
        print(f"EGL renderer: {GL.glGetString(GL.GL_RENDERER).decode()}", flush=True)
        renderer_logged = True

egl.GLContext.make_current = log_renderer
script = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")

"""
Neon Cyber Runner — Main Entry Point (Pure PyOpenGL + FreeGLUT)
===============================================================
Run:
    python main.py

Smoke-test (verifies OpenGL 3.3 Core context, shaders, VAOs, and rendering):
    python main.py --smoke-test
"""

import sys
import time
from OpenGL.GL import (
    GL_NO_ERROR,
    GL_RENDERER,
    GL_SHADING_LANGUAGE_VERSION,
    GL_VENDOR,
    GL_VERSION,
    glGetError,
    glGetString,
)
from OpenGL.GLUT import (
    GLUT_CORE_PROFILE,
    GLUT_DEPTH,
    GLUT_DOUBLE,
    GLUT_KEY_DOWN,
    GLUT_KEY_LEFT,
    GLUT_KEY_RIGHT,
    GLUT_KEY_UP,
    GLUT_MULTISAMPLE,
    GLUT_RGBA,
    glutCreateWindow,
    glutDestroyWindow,
    glutDisplayFunc,
    glutInit,
    glutInitContextProfile,
    glutInitContextVersion,
    glutInitDisplayMode,
    glutInitWindowPosition,
    glutInitWindowSize,
    glutKeyboardFunc,
    glutLeaveMainLoop,
    glutMainLoop,
    glutMainLoopEvent,
    glutPostRedisplay,
    glutReshapeFunc,
    glutSpecialFunc,
    glutSwapBuffers,
    glutTimerFunc,
)

from game import NeonCyberRunnerGame


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
TARGET_FPS_MS = 16  # ~60 FPS


class RunnerApp:
    def __init__(self, smoke_test: bool = False):
        self.smoke_test = smoke_test
        self.game: NeonCyberRunnerGame | None = None
        self.last_time = time.perf_counter()
        self.window_id = 0

    def init_window(self) -> None:
        glutInit(sys.argv)

        # Request Modern OpenGL 3.3 Core Profile (FreeGLUT)
        if bool(glutInitContextVersion):
            glutInitContextVersion(3, 3)
        if bool(glutInitContextProfile):
            glutInitContextProfile(GLUT_CORE_PROFILE)

        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_MULTISAMPLE)
        glutInitWindowSize(WINDOW_WIDTH, WINDOW_HEIGHT)
        glutInitWindowPosition(100, 60)
        self.window_id = glutCreateWindow(b"Neon Cyber Runner")

        self.game = NeonCyberRunnerGame(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.last_time = time.perf_counter()

        glutDisplayFunc(self._on_display)
        glutReshapeFunc(self._on_reshape)
        glutKeyboardFunc(self._on_keyboard)
        glutSpecialFunc(self._on_special_key)

    def _on_display(self) -> None:
        if self.game is None:
            return
        self.game.render()
        glutSwapBuffers()

    def _on_reshape(self, width: int, height: int) -> None:
        if self.game is not None:
            self.game.resize(width, height)

    def _on_timer(self, _value: int) -> None:
        now = time.perf_counter()
        dt = min(now - self.last_time, 0.05)
        self.last_time = now

        if self.game is not None:
            self.game.update(dt)

        glutPostRedisplay()
        glutTimerFunc(TARGET_FPS_MS, self._on_timer, 0)

    def _on_keyboard(self, key: bytes, _x: int, _y: int) -> None:
        if self.game is None:
            return
        ch = key.decode("utf-8", errors="ignore").lower()
        if ch == "\x1b":  # ESC
            self._quit()
        elif ch == "a":
            self.game.move_left()
        elif ch == "d":
            self.game.move_right()
        elif ch in (" ", "w"):
            self.game.trigger_jump()
        elif ch == "s":
            self.game.trigger_slide()
        elif ch == "p":
            self.game.toggle_pause()
        elif ch == "r":
            self.game.reset_run(start_immediately=True)

    def _on_special_key(self, key: int, _x: int, _y: int) -> None:
        if self.game is None:
            return
        if key == GLUT_KEY_LEFT:
            self.game.move_left()
        elif key == GLUT_KEY_RIGHT:
            self.game.move_right()
        elif key == GLUT_KEY_UP:
            self.game.trigger_jump()
        elif key == GLUT_KEY_DOWN:
            self.game.trigger_slide()

    def _quit(self) -> None:
        if self.game is not None:
            self.game.cleanup()
            self.game = None
        if bool(glutLeaveMainLoop):
            glutLeaveMainLoop()
        else:
            sys.exit(0)

    def run(self) -> None:
        self.init_window()

        if self.smoke_test:
            assert self.game is not None
            vendor = glGetString(GL_VENDOR)
            renderer = glGetString(GL_RENDERER)
            version = glGetString(GL_VERSION)
            glsl = glGetString(GL_SHADING_LANGUAGE_VERSION)
            print("OpenGL Vendor:  ", vendor.decode() if vendor else "Unknown")
            print("OpenGL Renderer:", renderer.decode() if renderer else "Unknown")
            print("OpenGL Version: ", version.decode() if version else "Unknown")
            print("GLSL Version:   ", glsl.decode() if glsl else "Unknown")

            # Exercise title -> gameplay -> lane switch & jump
            self.game.reset_run(start_immediately=True)
            self.game.move_left()
            self.game.trigger_jump()
            for _ in range(10):
                self.game.update(0.016)
                self._on_display()
                if bool(glutMainLoopEvent):
                    glutMainLoopEvent()

            err = glGetError()
            self.game.cleanup()
            if self.window_id:
                glutDestroyWindow(self.window_id)
            if err != GL_NO_ERROR:
                raise RuntimeError(f"OpenGL error detected during smoke test: {hex(err)}")
            print("SMOKE TEST PASSED (0 OpenGL errors)")
            return

        glutTimerFunc(TARGET_FPS_MS, self._on_timer, 0)
        glutMainLoop()


if __name__ == "__main__":
    is_smoke = "--smoke-test" in sys.argv
    app = RunnerApp(smoke_test=is_smoke)
    app.run()

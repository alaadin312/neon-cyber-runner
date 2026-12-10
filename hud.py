"""
Pure Modern OpenGL 3.3 Core 2D HUD & Retro Pixel Font Renderer
==============================================================
Draws translucent cyber panels, progress bars, and crisp 5x7 bitmap text
using an orthographic projection matrix and a single dynamic VBO.
Zero external font or image libraries required (100% PyOpenGL + NumPy).
"""

import ctypes
import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_DEPTH_TEST,
    GL_DYNAMIC_DRAW,
    GL_FALSE,
    GL_FLOAT,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    glBindBuffer,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDisable,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glVertexAttribPointer,
)

from math3d import mat4_ortho
from shaders import HUD_FRAGMENT_SHADER, HUD_VERTEX_SHADER, ShaderProgram


# 5x7 crisp bitmap font (5 columns x 7 rows per glyph)
FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


class HUDRenderer:
    """Batches 2D rectangles and bitmap text into a single Modern OpenGL draw call."""

    def __init__(self):
        self.shader = ShaderProgram(HUD_VERTEX_SHADER, HUD_FRAGMENT_SHADER)
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        # Interleaved: [x, y, r, g, b, a] (6 float32 = 24 bytes)
        stride = 6 * 4
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(2 * 4))
        glBindVertexArray(0)

        self._verts: list[float] = []

    def begin(self) -> None:
        self._verts.clear()

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[float, float, float, float],
    ) -> None:
        r, g, b, a = color
        x2 = x + w
        y2 = y + h
        self._verts.extend([
            x,  y,  r, g, b, a,
            x2, y,  r, g, b, a,
            x2, y2, r, g, b, a,
            x,  y,  r, g, b, a,
            x2, y2, r, g, b, a,
            x,  y2, r, g, b, a,
        ])

    def add_panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill=(0.04, 0.02, 0.12, 0.78),
        border=(0.0, 0.90, 1.0, 0.90),
        thickness: float = 2.0,
    ) -> None:
        self.add_rect(x, y, w, h, fill)
        t = thickness
        self.add_rect(x, y, w, t, border)
        self.add_rect(x, y + h - t, w, t, border)
        self.add_rect(x, y, t, h, border)
        self.add_rect(x + w - t, y, t, h, border)

    def measure_text(self, text: str, scale: float = 3.0) -> tuple[float, float]:
        if not text:
            return (0.0, 7.0 * scale)
        return ((len(text) * 6 - 1) * scale, 7.0 * scale)

    def add_text(
        self,
        text: str,
        x: float,
        y: float,
        scale: float = 3.0,
        color: tuple[float, float, float, float] = (0.0, 0.95, 1.0, 1.0),
        align: str = "left",
    ) -> None:
        text_upper = text.upper()
        total_w, _ = self.measure_text(text_upper, scale)
        if align == "center":
            x -= total_w * 0.5
        elif align == "right":
            x -= total_w

        cursor_x = x
        for ch in text_upper:
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for row_idx, row in enumerate(glyph):
                for col_idx, bit in enumerate(row):
                    if bit == "1":
                        self.add_rect(
                            cursor_x + col_idx * scale,
                            y + row_idx * scale,
                            scale,
                            scale,
                            color,
                        )
            cursor_x += 6.0 * scale

    def flush(self, width: int, height: int) -> None:
        if not self._verts:
            return

        data = np.array(self._verts, dtype=np.float32)
        vertex_count = len(self._verts) // 6

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self.shader.use()
        ortho = mat4_ortho(0.0, float(width), float(height), 0.0)
        self.shader.set_mat4("uProjection", ortho)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
        glDrawArrays(GL_TRIANGLES, 0, vertex_count)
        glBindVertexArray(0)

        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)

    def delete(self) -> None:
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0
        self.shader.delete()

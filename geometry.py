"""
Procedural 3D Geometry Builders (Modern OpenGL 3.3 VAOs / VBOs / EBOs)
======================================================================
Every mesh uses the interleaved vertex layout:
    [px, py, pz, nx, ny, nz, u, v]  (8 float32 values = 32 bytes per vertex)
matching vertex shader locations:
    location 0 -> vec3 aPos
    location 1 -> vec3 aNormal
    location 2 -> vec2 aUV
"""

import ctypes
import math
import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FALSE,
    GL_FLOAT,
    GL_STATIC_DRAW,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDrawArrays,
    glDrawElements,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glVertexAttribPointer,
)


class Mesh:
    """Encapsulates an OpenGL VAO, VBO, and optional EBO for indexed or non-indexed drawing."""

    def __init__(self, vertices: np.ndarray, indices: np.ndarray | None = None):
        verts = np.asarray(vertices, dtype=np.float32).ravel()
        self.vertex_count = len(verts) // 8
        self.index_count = 0

        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = 0

        glBindVertexArray(self.vao)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)

        if indices is not None:
            idx = np.asarray(indices, dtype=np.uint32).ravel()
            self.index_count = len(idx)
            self.ebo = glGenBuffers(1)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)

        stride = 8 * 4  # 8 floats * 4 bytes
        # aPos (location = 0)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        # aNormal (location = 1)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        # aUV (location = 2)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4))

        glBindVertexArray(0)

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        if self.index_count > 0:
            glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        else:
            glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
        glBindVertexArray(0)

    def delete(self) -> None:
        if self.ebo:
            glDeleteBuffers(1, [self.ebo])
            self.ebo = 0
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0


def _flat_triangle_verts(p0, p1, p2) -> list[float]:
    """Emit 3 vertices with automatically computed outward flat face normal."""
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    c = np.array(p2, dtype=np.float32)
    n = np.cross(b - a, c - a)
    length = float(np.linalg.norm(n))
    if length > 1e-8:
        n /= length
    else:
        n = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    return [
        p0[0], p0[1], p0[2], nx, ny, nz, 0.0, 0.0,
        p1[0], p1[1], p1[2], nx, ny, nz, 1.0, 0.0,
        p2[0], p2[1], p2[2], nx, ny, nz, 0.5, 1.0,
    ]


def create_cube_mesh() -> Mesh:
    """Unit cube centered at origin [-0.5, +0.5]^3 with sharp per-face normals."""
    faces = [
        # Front (+Z)
        ((-0.5, -0.5,  0.5), ( 0.5, -0.5,  0.5), ( 0.5,  0.5,  0.5), (-0.5,  0.5,  0.5), (0, 0, 1)),
        # Back (-Z)
        (( 0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5,  0.5, -0.5), ( 0.5,  0.5, -0.5), (0, 0, -1)),
        # Left (-X)
        ((-0.5, -0.5, -0.5), (-0.5, -0.5,  0.5), (-0.5,  0.5,  0.5), (-0.5,  0.5, -0.5), (-1, 0, 0)),
        # Right (+X)
        (( 0.5, -0.5,  0.5), ( 0.5, -0.5, -0.5), ( 0.5,  0.5, -0.5), ( 0.5,  0.5,  0.5), (1, 0, 0)),
        # Top (+Y)
        ((-0.5,  0.5,  0.5), ( 0.5,  0.5,  0.5), ( 0.5,  0.5, -0.5), (-0.5,  0.5, -0.5), (0, 1, 0)),
        # Bottom (-Y)
        ((-0.5, -0.5, -0.5), ( 0.5, -0.5, -0.5), ( 0.5, -0.5,  0.5), (-0.5, -0.5,  0.5), (0, -1, 0)),
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    vertices: list[float] = []
    indices: list[int] = []
    base = 0
    for p0, p1, p2, p3, (nx, ny, nz) in faces:
        for pos, (u, v) in zip((p0, p1, p2, p3), uvs):
            vertices.extend([pos[0], pos[1], pos[2], nx, ny, nz, u, v])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    return Mesh(np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32))


def create_plane_mesh() -> Mesh:
    """Horizontal XZ unit plane [-0.5, +0.5] at y = 0 facing +Y."""
    vertices = np.array([
        -0.5, 0.0,  0.5,  0.0, 1.0, 0.0,  0.0, 0.0,
         0.5, 0.0,  0.5,  0.0, 1.0, 0.0,  1.0, 0.0,
         0.5, 0.0, -0.5,  0.0, 1.0, 0.0,  1.0, 1.0,
        -0.5, 0.0, -0.5,  0.0, 1.0, 0.0,  0.0, 1.0,
    ], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return Mesh(vertices, indices)


def create_octahedron_mesh() -> Mesh:
    """Faceted diamond/crystal octahedron for spinning Data Coins."""
    top = (0.0, 0.62, 0.0)
    bot = (0.0, -0.62, 0.0)
    ring = [
        ( 0.45, 0.0,  0.0),
        ( 0.0,  0.0, -0.45),
        (-0.45, 0.0,  0.0),
        ( 0.0,  0.0,  0.45),
    ]
    verts: list[float] = []
    for i in range(4):
        a = ring[i]
        b = ring[(i + 1) % 4]
        verts.extend(_flat_triangle_verts(a, b, top))
        verts.extend(_flat_triangle_verts(b, a, bot))
    return Mesh(np.array(verts, dtype=np.float32))


def create_disc_mesh(segments: int = 48) -> Mesh:
    """Vertical XY circular disc (radius 1.0) with UV.y in [0, 1] for the Synthwave Sun."""
    vertices: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5]
    indices: list[int] = []
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        x = math.cos(angle)
        y = math.sin(angle)
        u = 0.5 + 0.5 * x
        v = 0.5 + 0.5 * y
        vertices.extend([x, y, 0.0, 0.0, 0.0, 1.0, u, v])
    for i in range(1, segments + 1):
        indices.extend([0, i, i + 1])
    return Mesh(np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32))


def create_player_ship_mesh() -> Mesh:
    """
    Low-poly futuristic Cyber Hover-Racer pointing toward -Z (forward).
    Built from sharp faceted triangles so Blinn-Phong specular highlights gleam
    across the nose cone, canopy, and swept wings.
    """
    nose       = ( 0.0,   0.02, -0.95)
    canopy_top = ( 0.0,   0.38, -0.05)
    tail_top   = ( 0.0,   0.22,  0.75)
    tail_bot   = ( 0.0,  -0.14,  0.70)
    belly_mid  = ( 0.0,  -0.18, -0.15)

    left_hull  = (-0.36,  0.04,  0.55)
    right_hull = ( 0.36,  0.04,  0.55)
    left_wing  = (-0.88, -0.06,  0.72)
    right_wing = ( 0.88, -0.06,  0.72)
    left_front = (-0.28,  0.02, -0.25)
    right_front = (0.28,  0.02, -0.25)

    tris = [
        # Upper nose & cockpit canopy
        (nose, right_front, canopy_top),
        (nose, canopy_top, left_front),
        (canopy_top, right_front, right_hull),
        (canopy_top, left_hull, left_front),
        (canopy_top, right_hull, tail_top),
        (canopy_top, tail_top, left_hull),

        # Swept delta wings (top)
        (right_front, right_wing, right_hull),
        (left_front, left_hull, left_wing),
        # Swept delta wings (bottom)
        (right_front, right_hull, right_wing),
        (left_front, left_wing, left_hull),

        # Lower hull / belly
        (nose, belly_mid, right_front),
        (nose, left_front, belly_mid),
        (belly_mid, tail_bot, right_hull),
        (belly_mid, right_hull, right_front),
        (belly_mid, left_hull, tail_bot),
        (belly_mid, left_front, left_hull),

        # Rear thruster bulkhead
        (tail_top, right_hull, tail_bot),
        (tail_top, tail_bot, left_hull),
    ]

    verts: list[float] = []
    for p0, p1, p2 in tris:
        verts.extend(_flat_triangle_verts(p0, p1, p2))
    return Mesh(np.array(verts, dtype=np.float32))

"""
Neon Cyber Runner — Core 3D Endless Runner Engine & Gameplay
============================================================
Modern OpenGL 3.3 Core game showcasing:
- Blinn-Phong lighting (Directional + 2 Dynamic Point Lights)
- Smooth lane switching with banking roll, jump physics with buffering,
  duck/slide mechanic for overhead laser gates, collectibles, and 3D particles
"""

from dataclasses import dataclass
import math
import random
import numpy as np
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_MULTISAMPLE,
    glClear,
    glClearColor,
    glEnable,
    glViewport,
)

from geometry import (
    create_cube_mesh,
    create_disc_mesh,
    create_octahedron_mesh,
    create_plane_mesh,
    create_player_ship_mesh,
)
from hud import HUDRenderer
from math3d import mat4_look_at, mat4_perspective, mat4_trs, vec3
from shaders import SCENE_FRAGMENT_SHADER, SCENE_VERTEX_SHADER, ShaderProgram


LANE_X = (-2.4, 0.0, 2.4)
PLAYER_Z = 0.0
BASE_Y = 0.55
GRAVITY = 38.0
JUMP_VELOCITY = 14.5
SLIDE_DURATION = 0.65

FOG_COLOR = (0.055, 0.018, 0.135)


@dataclass
class Obstacle:
    lane: int
    z: float
    kind: str  # "low_barrier", "high_gate", "pillar"
    passed: bool = False


@dataclass
class Coin:
    lane: int
    y: float
    z: float
    collected: bool = False
    phase: float = 0.0


@dataclass
class Particle:
    pos: list[float]
    vel: list[float]
    color: tuple[float, float, float]
    life: float
    max_life: float
    size: float


@dataclass
class SideBuilding:
    x: float
    z: float
    width: float
    height: float
    depth: float
    accent_color: tuple[float, float, float]


class NeonCyberRunnerGame:
    """Owns all OpenGL resources, game state, physics, spawning, and rendering."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height

        # OpenGL state setup
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_MULTISAMPLE)
        glClearColor(*FOG_COLOR, 1.0)

        # Shaders & HUD
        self.shader = ShaderProgram(SCENE_VERTEX_SHADER, SCENE_FRAGMENT_SHADER)
        self.hud = HUDRenderer()

        # Procedural 3D meshes
        self.mesh_cube = create_cube_mesh()
        self.mesh_plane = create_plane_mesh()
        self.mesh_coin = create_octahedron_mesh()
        self.mesh_ship = create_player_ship_mesh()
        self.mesh_sun = create_disc_mesh(64)

        # Persistent session stats
        self.high_score = 0
        self.time_elapsed = 0.0

        # Environment props
        self.arch_positions: list[float] = []
        self.buildings: list[SideBuilding] = []

        # Game state: "title", "playing", "paused", "gameover"
        self.state = "title"
        self.reset_run(start_immediately=False)

    def reset_run(self, start_immediately: bool = True) -> None:
        self.state = "playing" if start_immediately else "title"
        self.score = 0.0
        self.coins_collected = 0
        self.speed = 24.0
        self.max_speed = 58.0
        self.scroll_offset = 0.0

        # Player kinematics
        self.target_lane = 1
        self.player_x = LANE_X[1]
        self.player_vx = 0.0
        self.player_y = BASE_Y
        self.player_vy = 0.0
        self.on_ground = True
        self.jump_buffer = 0.0
        self.slide_timer = 0.0
        self.roll_angle = 0.0
        self.pitch_angle = 0.0
        self.shake_timer = 0.0

        # Entities
        self.obstacles: list[Obstacle] = []
        self.coins: list[Coin] = []
        self.particles: list[Particle] = []
        self.spawn_timer = 0.8
        self.thruster_timer = 0.0

        # Initialize cyber arches along the road
        self.arch_positions = [-15.0 - i * 24.0 for i in range(7)]

        # Initialize flanking neon monolith skyline
        self.buildings.clear()
        for i in range(26):
            z = -135.0 + i * 6.0
            for side in (-1, 1):
                self.buildings.append(self._make_building(side, z))

    @staticmethod
    def _make_building(side: int, z: float) -> SideBuilding:
        x = side * random.uniform(7.5, 22.0)
        width = random.uniform(2.0, 4.8)
        height = random.uniform(4.0, 20.0)
        depth = random.uniform(2.2, 4.5)
        palette = [
            (0.0, 0.85, 1.0),
            (1.0, 0.12, 0.72),
            (0.55, 0.15, 1.0),
            (0.0, 1.0, 0.65),
        ]
        return SideBuilding(x, z, width, height, depth, random.choice(palette))

    def resize(self, width: int, height: int) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        glViewport(0, 0, self.width, self.height)

    # ------------------------------------------------------------------
    # Input Handling
    # ------------------------------------------------------------------
    def move_left(self) -> None:
        if self.state == "playing" and self.target_lane > 0:
            self.target_lane -= 1

    def move_right(self) -> None:
        if self.state == "playing" and self.target_lane < 2:
            self.target_lane += 1

    def trigger_jump(self) -> None:
        if self.state == "title":
            self.reset_run(start_immediately=True)
            return
        if self.state == "gameover":
            self.reset_run(start_immediately=True)
            return
        if self.state != "playing":
            return
        self.jump_buffer = 0.14
        if self.on_ground:
            self._execute_jump()

    def _execute_jump(self) -> None:
        self.player_vy = JUMP_VELOCITY
        self.on_ground = False
        self.slide_timer = 0.0
        self.jump_buffer = 0.0
        self._emit_burst(
            (self.player_x, self.player_y - 0.25, PLAYER_Z + 0.4),
            (0.0, 0.95, 1.0),
            count=10,
            speed_scale=4.0,
        )

    def trigger_slide(self) -> None:
        if self.state != "playing":
            return
        if self.on_ground:
            self.slide_timer = SLIDE_DURATION
        else:
            # Fast-fall slam into slide
            self.player_vy = min(self.player_vy, -18.0)
            self.slide_timer = SLIDE_DURATION * 0.85

    def toggle_pause(self) -> None:
        if self.state == "playing":
            self.state = "paused"
        elif self.state == "paused":
            self.state = "playing"

    # ------------------------------------------------------------------
    # Spawning & Particles
    # ------------------------------------------------------------------
    def _spawn_wave(self) -> None:
        spawn_z = -118.0
        pattern = random.random()

        if pattern < 0.28:
            # Single obstacle + coin line in a safe lane
            obs_lane = random.randint(0, 2)
            kind = random.choice(["low_barrier", "high_gate", "pillar"])
            self.obstacles.append(Obstacle(obs_lane, spawn_z, kind))

            coin_lane = random.choice([l for l in (0, 1, 2) if l != obs_lane])
            for i in range(4):
                self.coins.append(Coin(coin_lane, 0.85, spawn_z - i * 3.2, phase=i * 0.5))

        elif pattern < 0.62:
            # Two obstacles with at least 1 guaranteed open lane
            open_lane = random.randint(0, 2)
            for lane in (0, 1, 2):
                if lane == open_lane:
                    continue
                kind = random.choice(["low_barrier", "high_gate", "pillar"])
                self.obstacles.append(Obstacle(lane, spawn_z, kind))

            for i in range(3):
                self.coins.append(Coin(open_lane, 0.85, spawn_z - 3.0 + i * 3.0, phase=i * 0.6))

        elif pattern < 0.84:
            # Triple low barrier / high gate wave — jump or duck to clear!
            kind = random.choice(["low_barrier", "high_gate"])
            for lane in (0, 1, 2):
                self.obstacles.append(Obstacle(lane, spawn_z, kind))

            coin_lane = random.randint(0, 2)
            if kind == "low_barrier":
                # Arc of coins guiding the player to jump over
                arc_heights = (1.1, 2.05, 2.35, 2.05, 1.1)
                for idx, h in enumerate(arc_heights):
                    z_off = (idx - 2) * 2.2
                    self.coins.append(Coin(coin_lane, h, spawn_z + z_off, phase=idx * 0.4))
            else:
                # Low coins guiding the player to duck underneath
                for i in range(3):
                    self.coins.append(Coin(coin_lane, 0.45, spawn_z - 2.5 + i * 2.5, phase=i * 0.5))

        else:
            # Staggered slalom pillars
            lanes = [0, 1, 2]
            random.shuffle(lanes)
            self.obstacles.append(Obstacle(lanes[0], spawn_z, "pillar"))
            self.obstacles.append(Obstacle(lanes[1], spawn_z - 12.0, "pillar"))
            for i in range(3):
                self.coins.append(Coin(lanes[2], 0.85, spawn_z - 6.0 + i * 3.0, phase=i * 0.5))

    def _emit_burst(
        self,
        origin: tuple[float, float, float],
        color: tuple[float, float, float],
        count: int = 16,
        speed_scale: float = 6.5,
    ) -> None:
        for _ in range(count):
            vx = random.uniform(-1.0, 1.0) * speed_scale
            vy = random.uniform(0.2, 1.3) * speed_scale
            vz = random.uniform(-1.0, 1.0) * speed_scale
            life = random.uniform(0.25, 0.65)
            self.particles.append(
                Particle(
                    pos=[origin[0], origin[1], origin[2]],
                    vel=[vx, vy, vz],
                    color=color,
                    life=life,
                    max_life=life,
                    size=random.uniform(0.08, 0.20),
                )
            )

    # ------------------------------------------------------------------
    # Fixed-Step Update Loop
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        self.time_elapsed += dt

        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)

        # Always animate particles (including explosion after crash)
        self._update_particles(dt)

        if self.state == "title":
            # Gentle attract-mode scrolling on the title screen
            idle_speed = 16.0
            self.scroll_offset += idle_speed * dt
            self.player_x = math.sin(self.time_elapsed * 0.8) * 1.4
            self.roll_angle = -math.cos(self.time_elapsed * 0.8) * 0.16
            self.player_y = BASE_Y + math.sin(self.time_elapsed * 3.5) * 0.08
            self._scroll_environment(idle_speed, dt)
            return

        if self.state != "playing":
            return

        # Smoothly accelerate difficulty
        self.speed = min(self.max_speed, self.speed + 0.65 * dt)
        self.scroll_offset += self.speed * dt
        self.score += self.speed * dt * 0.85

        # Smooth horizontal lane switching + realistic banking roll
        target_x = LANE_X[self.target_lane]
        prev_x = self.player_x
        lerp_factor = 1.0 - math.exp(-15.0 * dt)
        self.player_x += (target_x - self.player_x) * lerp_factor
        self.player_vx = (self.player_x - prev_x) / max(dt, 1e-4)
        desired_roll = max(-0.42, min(0.42, -self.player_vx * 0.045))
        self.roll_angle += (desired_roll - self.roll_angle) * (1.0 - math.exp(-14.0 * dt))

        # Jump buffer & slide timers
        if self.jump_buffer > 0.0:
            self.jump_buffer = max(0.0, self.jump_buffer - dt)
        if self.slide_timer > 0.0:
            self.slide_timer = max(0.0, self.slide_timer - dt)

        # Vertical jump kinematics
        if not self.on_ground:
            self.player_vy -= GRAVITY * dt
            self.player_y += self.player_vy * dt
            if self.player_y <= BASE_Y:
                self.player_y = BASE_Y
                self.player_vy = 0.0
                self.on_ground = True
                if self.jump_buffer > 0.0:
                    self._execute_jump()
        else:
            self.player_y = BASE_Y

        desired_pitch = max(-0.28, min(0.32, self.player_vy * 0.022))
        if self.slide_timer > 0.0 and self.on_ground:
            desired_pitch = -0.14
        self.pitch_angle += (desired_pitch - self.pitch_angle) * (1.0 - math.exp(-14.0 * dt))

        # Thruster trail particles
        self.thruster_timer -= dt
        if self.thruster_timer <= 0.0:
            self.thruster_timer = 0.028
            render_y = self._player_visual_y()
            self.particles.append(
                Particle(
                    pos=[
                        self.player_x + random.uniform(-0.16, 0.16),
                        render_y - 0.06,
                        PLAYER_Z + 0.78,
                    ],
                    vel=[
                        random.uniform(-0.6, 0.6),
                        random.uniform(-0.3, 0.5),
                        self.speed * 0.35,
                    ],
                    color=(0.0, 0.95, 1.0) if self.slide_timer <= 0.0 else (1.0, 0.15, 0.85),
                    life=0.22,
                    max_life=0.22,
                    size=0.11,
                )
            )

        # Scroll scenery
        self._scroll_environment(self.speed, dt)

        # Spawn waves dynamically scaled to current speed
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0:
            self._spawn_wave()
            # Keep spacing readable even at high speeds
            base_interval = max(0.58, 28.0 / self.speed)
            self.spawn_timer = base_interval * random.uniform(0.92, 1.22)

        # Update obstacles & AABB collision detection
        self._update_obstacles(dt)
        self._update_coins(dt)

    def _scroll_environment(self, speed: float, dt: float) -> None:
        for i in range(len(self.arch_positions)):
            self.arch_positions[i] += speed * dt
            if self.arch_positions[i] > 18.0:
                self.arch_positions[i] -= 24.0 * len(self.arch_positions)

        for b in self.buildings:
            b.z += speed * dt
            if b.z > 20.0:
                side = 1 if b.x >= 0 else -1
                nb = self._make_building(side, b.z - 156.0)
                b.x, b.z, b.width, b.height, b.depth, b.accent_color = (
                    nb.x, nb.z, nb.width, nb.height, nb.depth, nb.accent_color
                )

    def _update_particles(self, dt: float) -> None:
        alive: list[Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0.0:
                continue
            p.pos[0] += p.vel[0] * dt
            p.pos[1] += p.vel[1] * dt
            p.pos[2] += p.vel[2] * dt
            p.vel[1] -= 9.5 * dt
            alive.append(p)
        self.particles = alive

    def _player_visual_y(self) -> float:
        if self.on_ground:
            if self.slide_timer > 0.0:
                return 0.28
            return self.player_y + math.sin(self.time_elapsed * 6.5) * 0.06
        return self.player_y

    def _player_aabb(self) -> tuple[float, float, float, float, float, float]:
        """Return (min_x, max_x, min_y, max_y, min_z, max_z) for the player ship."""
        is_sliding = self.slide_timer > 0.0 and self.on_ground
        half_w = 0.56
        half_d = 0.65
        if is_sliding:
            min_y = 0.12
            max_y = 0.58
        else:
            min_y = self.player_y - 0.30
            max_y = self.player_y + 0.45
        return (
            self.player_x - half_w,
            self.player_x + half_w,
            min_y,
            max_y,
            PLAYER_Z - half_d,
            PLAYER_Z + half_d,
        )

    @staticmethod
    def _aabb_overlap(a, b) -> bool:
        return (
            a[0] <= b[1] and a[1] >= b[0]
            and a[2] <= b[3] and a[3] >= b[2]
            and a[4] <= b[5] and a[5] >= b[4]
        )

    def _obstacle_aabb(self, obs: Obstacle) -> tuple[float, float, float, float, float, float]:
        cx = LANE_X[obs.lane]
        if obs.kind == "low_barrier":
            return (cx - 0.92, cx + 0.92, 0.0, 1.02, obs.z - 0.45, obs.z + 0.45)
        if obs.kind == "high_gate":
            # Overhead laser beam — safe to slide underneath (min_y = 0.82)!
            return (cx - 0.95, cx + 0.95, 0.82, 2.25, obs.z - 0.35, obs.z + 0.35)
        # Tall cyber pillar
        return (cx - 0.72, cx + 0.72, 0.0, 3.4, obs.z - 0.68, obs.z + 0.68)

    def _update_obstacles(self, dt: float) -> None:
        player_box = self._player_aabb()
        kept: list[Obstacle] = []
        crashed = False

        for obs in self.obstacles:
            obs.z += self.speed * dt
            if not obs.passed and obs.z > PLAYER_Z + 1.0:
                obs.passed = True
                self.score += 10.0

            if not crashed and abs(obs.z - PLAYER_Z) < 2.0:
                if self._aabb_overlap(player_box, self._obstacle_aabb(obs)):
                    crashed = True

            if obs.z < 14.0:
                kept.append(obs)

        self.obstacles = kept

        if crashed:
            self._trigger_game_over()

    def _update_coins(self, dt: float) -> None:
        player_box = self._player_aabb()
        kept: list[Coin] = []
        for coin in self.coins:
            coin.z += self.speed * dt
            if not coin.collected and abs(coin.z - PLAYER_Z) < 1.8:
                cx = LANE_X[coin.lane]
                coin_box = (cx - 0.55, cx + 0.55, coin.y - 0.55, coin.y + 0.55, coin.z - 0.55, coin.z + 0.55)
                if self._aabb_overlap(player_box, coin_box):
                    coin.collected = True
                    self.coins_collected += 1
                    self.score += 50.0
                    self._emit_burst((cx, coin.y, coin.z), (1.0, 0.85, 0.15), count=14, speed_scale=5.5)
                    continue
            if coin.z < 12.0 and not coin.collected:
                kept.append(coin)
        self.coins = kept

    def _trigger_game_over(self) -> None:
        self.state = "gameover"
        self.high_score = max(self.high_score, int(self.score))
        self.shake_timer = 0.45
        self._emit_burst(
            (self.player_x, self._player_visual_y(), PLAYER_Z),
            (1.0, 0.25, 0.15),
            count=38,
            speed_scale=11.0,
        )
        self._emit_burst(
            (self.player_x, self._player_visual_y(), PLAYER_Z),
            (1.0, 0.10, 0.80),
            count=24,
            speed_scale=8.0,
        )

    # ------------------------------------------------------------------
    # Rendering Pipeline (Modern OpenGL 3.3 Core)
    # ------------------------------------------------------------------
    def _compute_camera(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute default 3rd-person chase camera (eye, target, fov_deg)."""
        speed_ratio = (self.speed - 24.0) / max(self.max_speed - 24.0, 1.0)
        py = self._player_visual_y()

        eye = vec3(self.player_x * 0.55, 3.25 + (py - BASE_Y) * 0.35, 6.8)
        target = vec3(self.player_x * 0.35, 1.15 + (py - BASE_Y) * 0.25, -14.0)
        fov = 60.0 + speed_ratio * 10.0

        if self.shake_timer > 0.0:
            mag = self.shake_timer * 0.65
            eye = eye + vec3(
                random.uniform(-mag, mag),
                random.uniform(-mag, mag),
                0.0,
            )

        return eye, target, fov

    def _draw_mesh(
        self,
        mesh,
        model: np.ndarray,
        base_color: tuple[float, float, float],
        emissive: tuple[float, float, float] = (0.0, 0.0, 0.0),
        shininess: float = 48.0,
        spec_strength: float = 0.85,
        material_mode: int = 0,
    ) -> None:
        self.shader.set_mat4("uModel", model)
        self.shader.set_vec3("uBaseColor", *base_color)
        self.shader.set_vec3("uEmissiveColor", *emissive)
        self.shader.set_float("uShininess", shininess)
        self.shader.set_float("uSpecularStrength", spec_strength)
        self.shader.set_int("uMaterialMode", material_mode)
        mesh.draw()

    def render(self) -> None:
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        eye, target, fov = self._compute_camera()
        view = mat4_look_at(eye, target, vec3(0.0, 1.0, 0.0))
        proj = mat4_perspective(fov, self.width / max(self.height, 1), 0.1, 220.0)

        self.shader.use()
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", proj)
        self.shader.set_vec3_array("uViewPos", eye)
        self.shader.set_vec3("uFogColor", *FOG_COLOR)
        self.shader.set_float("uFogDensity", 0.0088)
        self.shader.set_float("uTime", self.time_elapsed)
        self.shader.set_float("uScrollOffset", self.scroll_offset)

        # Directional Synthwave Horizon Light
        self.shader.set_vec3("uDirLightDir", -0.35, -0.78, 0.52)
        self.shader.set_vec3("uDirLightColor", 0.82, 0.78, 1.0)

        # Dynamic Point Light 0: Follows player hovercraft
        py = self._player_visual_y()
        self.shader.set_vec3("uPointLightPos0", self.player_x, py + 0.5, PLAYER_Z + 0.8)
        self.shader.set_vec3("uPointLightColor0", 0.15, 1.15, 1.45)

        # Dynamic Point Light 1: Highlights nearest approaching obstacle or sweeps ahead
        accent_pos = (0.0, 2.2, -16.0)
        accent_col = (1.35, 0.18, 0.95)
        upcoming = [o for o in self.obstacles if o.z < 1.0]
        if upcoming:
            nearest = max(upcoming, key=lambda o: o.z)
            accent_pos = (LANE_X[nearest.lane], 1.8, nearest.z + 1.2)
            if nearest.kind == "low_barrier":
                accent_col = (1.45, 0.45, 0.15)
            elif nearest.kind == "high_gate":
                accent_col = (1.45, 0.12, 0.95)
            else:
                accent_col = (1.25, 0.15, 0.45)
        self.shader.set_vec3("uPointLightPos1", *accent_pos)
        self.shader.set_vec3("uPointLightColor1", *accent_col)

        # 1. Synthwave Striped Sun on the distant horizon
        sun_model = mat4_trs(pos=(0.0, 22.0, -142.0), scale=(26.0, 26.0, 1.0))
        self._draw_mesh(
            self.mesh_sun,
            sun_model,
            base_color=(1.0, 0.5, 0.2),
            material_mode=2,
        )

        # 2. Outer Synthwave Horizon Grid Ground (underneath & flanking the track)
        ground_model = mat4_trs(pos=(0.0, -0.12, -55.0), scale=(150.0, 1.0, 175.0))
        self._draw_mesh(
            self.mesh_plane,
            ground_model,
            base_color=(0.04, 0.02, 0.10),
            shininess=32.0,
            spec_strength=0.45,
            material_mode=3,
        )

        # 3. Main 3-Lane Glossy Neon Cyber Track
        track_model = mat4_trs(pos=(0.0, 0.0, -55.0), scale=(7.8, 1.0, 175.0))
        self._draw_mesh(
            self.mesh_plane,
            track_model,
            base_color=(0.08, 0.07, 0.16),
            shininess=96.0,
            spec_strength=1.15,
            material_mode=1,
        )

        # 4. Glowing Cyber Track Arches
        for az in self.arch_positions:
            self._draw_cyber_arch(az)

        # 5. Roadside Neon Monolith Skyline
        for b in self.buildings:
            b_model = mat4_trs(pos=(b.x, b.height * 0.5 - 0.12, b.z), scale=(b.width, b.height, b.depth))
            self._draw_mesh(
                self.mesh_cube,
                b_model,
                base_color=(0.08, 0.06, 0.18),
                emissive=(b.accent_color[0] * 0.08, b.accent_color[1] * 0.08, b.accent_color[2] * 0.08),
                shininess=64.0,
                spec_strength=0.75,
            )
            # Glowing neon roof trim
            cap_model = mat4_trs(pos=(b.x, b.height - 0.12, b.z), scale=(b.width * 1.04, 0.22, b.depth * 1.04))
            self._draw_mesh(
                self.mesh_cube,
                cap_model,
                base_color=b.accent_color,
                emissive=(b.accent_color[0] * 0.75, b.accent_color[1] * 0.75, b.accent_color[2] * 0.75),
                shininess=96.0,
            )

        # 6. Obstacles
        for obs in self.obstacles:
            self._draw_obstacle(obs)

        # 7. Collectible Spinning Data Coins
        for coin in self.coins:
            cx = LANE_X[coin.lane]
            bob = math.sin(self.time_elapsed * 4.5 + coin.phase) * 0.14
            rot_y = self.time_elapsed * 3.4 + coin.phase
            coin_model = mat4_trs(pos=(cx, coin.y + bob, coin.z), rot_xyz=(0.25, rot_y, 0.0), scale=(0.82, 0.82, 0.82))
            self._draw_mesh(
                self.mesh_coin,
                coin_model,
                base_color=(1.0, 0.82, 0.15),
                emissive=(0.45, 0.30, 0.02),
                shininess=128.0,
                spec_strength=1.5,
            )

        # 8. Player Cyber Hover-Racer (hide after crash)
        if self.state != "gameover":
            self._draw_player(py)

        # 9. 3D Particle System
        for p in self.particles:
            ratio = max(0.0, p.life / p.max_life)
            s = p.size * (0.4 + 0.8 * ratio)
            p_model = mat4_trs(pos=tuple(p.pos), rot_xyz=(ratio * 4.0, ratio * 3.0, 0.0), scale=(s, s, s))
            self._draw_mesh(
                self.mesh_cube,
                p_model,
                base_color=p.color,
                emissive=(p.color[0] * ratio, p.color[1] * ratio, p.color[2] * ratio),
                shininess=32.0,
                spec_strength=0.4,
            )

        # 10. 2D Orthographic HUD Overlay
        self._render_hud()

    def _draw_cyber_arch(self, z: float) -> None:
        pulse = 0.55 + 0.35 * math.sin(self.time_elapsed * 2.5 + z * 0.1)
        # Left & right arch pillars
        for side in (-4.25, 4.25):
            post_model = mat4_trs(pos=(side, 2.7, z), scale=(0.35, 5.4, 0.35))
            self._draw_mesh(
                self.mesh_cube,
                post_model,
                base_color=(0.14, 0.12, 0.28),
                emissive=(0.0, 0.35 * pulse, 0.55 * pulse),
                shininess=64.0,
            )
        # Top glowing neon crossbar
        top_model = mat4_trs(pos=(0.0, 5.4, z), scale=(8.85, 0.28, 0.35))
        self._draw_mesh(
            self.mesh_cube,
            top_model,
            base_color=(0.95, 0.18, 0.78),
            emissive=(0.75 * pulse, 0.08 * pulse, 0.55 * pulse),
            shininess=96.0,
        )

    def _draw_obstacle(self, obs: Obstacle) -> None:
        cx = LANE_X[obs.lane]
        pulse = 0.65 + 0.35 * math.sin(self.time_elapsed * 6.0 + obs.z * 0.2)

        if obs.kind == "low_barrier":
            # Dark metallic base + fiery orange-red glowing top strip (JUMP OVER)
            body = mat4_trs(pos=(cx, 0.48, obs.z), scale=(1.85, 0.96, 0.78))
            self._draw_mesh(
                self.mesh_cube,
                body,
                base_color=(0.75, 0.18, 0.10),
                emissive=(0.38 * pulse, 0.08 * pulse, 0.02),
                shininess=72.0,
                spec_strength=1.1,
            )
            trim = mat4_trs(pos=(cx, 0.96, obs.z), scale=(1.92, 0.14, 0.84))
            self._draw_mesh(
                self.mesh_cube,
                trim,
                base_color=(1.0, 0.45, 0.10),
                emissive=(0.95 * pulse, 0.35 * pulse, 0.05),
                shininess=128.0,
            )

        elif obs.kind == "high_gate":
            # Thin side stanchions + overhead magenta laser barrier (SLIDE UNDER)
            for side in (-0.98, 0.98):
                post = mat4_trs(pos=(cx + side, 1.15, obs.z), scale=(0.16, 2.3, 0.24))
                self._draw_mesh(
                    self.mesh_cube,
                    post,
                    base_color=(0.22, 0.14, 0.36),
                    emissive=(0.25, 0.05, 0.35),
                    shininess=64.0,
                )
            beam = mat4_trs(pos=(cx, 1.58, obs.z), scale=(1.96, 1.28, 0.52))
            self._draw_mesh(
                self.mesh_cube,
                beam,
                base_color=(0.88, 0.08, 0.65),
                emissive=(0.55 * pulse, 0.04, 0.42 * pulse),
                shininess=96.0,
                spec_strength=1.25,
            )
            laser = mat4_trs(pos=(cx, 0.94, obs.z), scale=(1.92, 0.12, 0.58))
            self._draw_mesh(
                self.mesh_cube,
                laser,
                base_color=(1.0, 0.25, 0.90),
                emissive=(1.0 * pulse, 0.15, 0.85 * pulse),
                shininess=128.0,
            )

        else:
            # Tall Cyber Pillar (DODGE LEFT/RIGHT)
            pillar = mat4_trs(pos=(cx, 1.72, obs.z), scale=(1.38, 3.44, 1.28))
            self._draw_mesh(
                self.mesh_cube,
                pillar,
                base_color=(0.45, 0.08, 0.32),
                emissive=(0.22 * pulse, 0.02, 0.18 * pulse),
                shininess=84.0,
                spec_strength=1.2,
            )
            ring = mat4_trs(pos=(cx, 1.72, obs.z), scale=(1.46, 0.26, 1.36))
            self._draw_mesh(
                self.mesh_cube,
                ring,
                base_color=(1.0, 0.10, 0.42),
                emissive=(0.95 * pulse, 0.08, 0.35 * pulse),
                shininess=128.0,
            )

    def _draw_player(self, py: float) -> None:
        is_sliding = self.slide_timer > 0.0 and self.on_ground
        sx = 1.12 if is_sliding else 1.0
        sy = 0.48 if is_sliding else 1.0
        sz = 1.08 if is_sliding else 1.0

        ship_model = mat4_trs(
            pos=(self.player_x, py, PLAYER_Z),
            rot_xyz=(self.pitch_angle, 0.0, self.roll_angle),
            scale=(sx, sy, sz),
        )
        # Sleek metallic silver-cyan hull that gleams under Blinn-Phong specular lighting
        hull_emissive = (0.02, 0.18, 0.26) if not is_sliding else (0.28, 0.04, 0.26)
        self._draw_mesh(
            self.mesh_ship,
            ship_model,
            base_color=(0.68, 0.88, 1.0),
            emissive=hull_emissive,
            shininess=112.0,
            spec_strength=1.55,
        )

        # Glowing rear thruster core
        thruster_model = mat4_trs(
            pos=(self.player_x, py - 0.02, PLAYER_Z + 0.72),
            rot_xyz=(self.pitch_angle, 0.0, self.roll_angle),
            scale=(0.36 * sx, 0.18 * sy, 0.22),
        )
        thruster_col = (0.0, 0.95, 1.0) if not is_sliding else (1.0, 0.15, 0.85)
        self._draw_mesh(
            self.mesh_cube,
            thruster_model,
            base_color=thruster_col,
            emissive=thruster_col,
            shininess=64.0,
        )

    def _render_hud(self) -> None:
        w, h = float(self.width), float(self.height)
        self.hud.begin()

        cyan = (0.0, 0.95, 1.0, 1.0)
        magenta = (1.0, 0.22, 0.80, 1.0)
        gold = (1.0, 0.86, 0.22, 1.0)
        white = (0.94, 0.96, 1.0, 1.0)
        dim = (0.72, 0.78, 0.92, 0.88)

        # Top-Left: Score & Coins Panel
        self.hud.add_panel(20, 18, 290, 108, border=(0.0, 0.90, 1.0, 0.90))
        self.hud.add_text(f"SCORE: {int(self.score):06d}", 36, 30, scale=3.0, color=cyan)
        self.hud.add_text(f"COINS: {self.coins_collected:03d}", 36, 62, scale=3.0, color=gold)
        best = max(self.high_score, int(self.score))
        self.hud.add_text(f"BEST:  {best:06d}", 36, 94, scale=2.0, color=white)

        # Top-Right: Speedometer Panel
        panel_w = 316
        rx = w - panel_w - 20
        self.hud.add_panel(rx, 18, panel_w, 78, border=(1.0, 0.18, 0.76, 0.90))
        kmh = int(self.speed * 5.2)
        self.hud.add_text(f"SPEED: {kmh:03d} KM/H", rx + 18, 30, scale=3.0, color=magenta)

        # Speed bar
        bar_x, bar_y, bar_w, bar_h = rx + 18, 66, panel_w - 36, 14
        self.hud.add_rect(bar_x, bar_y, bar_w, bar_h, (0.14, 0.08, 0.26, 0.95))
        fill_ratio = max(0.05, min(1.0, (self.speed - 20.0) / (self.max_speed - 20.0)))
        self.hud.add_rect(bar_x, bar_y, bar_w * fill_ratio, bar_h, (0.0, 0.95, 1.0, 0.95))

        # Bottom Controls Bar (shown clearly during gameplay)
        if self.state != "title":
            controls_str = "MOVE: A/D   JUMP: SPACE   SLIDE: S   PAUSE: P   RESTART: R"
            self.hud.add_rect(0, h - 40, w, 40, (0.03, 0.01, 0.09, 0.84))
            self.hud.add_text(controls_str, w * 0.5, h - 27, scale=2.0, color=white, align="center")

        # Center State Overlays
        if self.state == "title":
            pw, ph = 660, 290
            px, py = (w - pw) * 0.5, (h - ph) * 0.44
            self.hud.add_panel(px, py, pw, ph, fill=(0.04, 0.015, 0.12, 0.90), border=cyan, thickness=3.0)
            self.hud.add_text("NEON CYBER RUNNER", w * 0.5, py + 32, scale=5.0, color=cyan, align="center")

            col_x = w * 0.5 - 195
            self.hud.add_text("A / D  OR ARROWS : MOVE", col_x, py + 102, scale=2.5, color=white)
            self.hud.add_text("SPACE / W / UP   : JUMP", col_x, py + 136, scale=2.5, color=white)
            self.hud.add_text("S / DOWN         : SLIDE", col_x, py + 170, scale=2.5, color=white)

            blink = (math.sin(self.time_elapsed * 5.0) > -0.25)
            if blink:
                self.hud.add_text("PRESS SPACE TO PLAY", w * 0.5, py + 226, scale=3.0, color=gold, align="center")

        elif self.state == "paused":
            pw, ph = 460, 140
            px, py = (w - pw) * 0.5, (h - ph) * 0.45
            self.hud.add_panel(px, py, pw, ph, fill=(0.04, 0.015, 0.12, 0.92), border=gold, thickness=3.0)
            self.hud.add_text("PAUSED", w * 0.5, py + 28, scale=5.0, color=gold, align="center")
            self.hud.add_text("PRESS P TO RESUME", w * 0.5, py + 90, scale=3.0, color=white, align="center")

        elif self.state == "gameover":
            pw, ph = 580, 240
            px, py = (w - pw) * 0.5, (h - ph) * 0.45
            self.hud.add_panel(px, py, pw, ph, fill=(0.08, 0.01, 0.10, 0.92), border=magenta, thickness=3.0)
            self.hud.add_text("GAME OVER", w * 0.5, py + 28, scale=5.0, color=magenta, align="center")
            self.hud.add_text(f"SCORE: {int(self.score):06d}", w * 0.5, py + 94, scale=3.0, color=cyan, align="center")
            self.hud.add_text(
                f"COINS: {self.coins_collected}   BEST: {self.high_score:06d}",
                w * 0.5,
                py + 134,
                scale=2.5,
                color=gold,
                align="center",
            )
            self.hud.add_text("PRESS SPACE OR R TO PLAY AGAIN", w * 0.5, py + 186, scale=2.5, color=white, align="center")

        self.hud.flush(self.width, self.height)

    def cleanup(self) -> None:
        self.mesh_cube.delete()
        self.mesh_plane.delete()
        self.mesh_coin.delete()
        self.mesh_ship.delete()
        self.mesh_sun.delete()
        self.hud.delete()
        self.shader.delete()

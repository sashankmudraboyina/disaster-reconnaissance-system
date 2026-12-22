#!/usr/bin/env python3
"""
Gazebo Harmonic 2D Top-Down Simulation Renderer.

Directly parses `gazebo/worlds/disaster_zone.sdf` (100m x 100m world geometry,
yaw-rotated rubble boxes, RGB materials, directional sun shadow vector,
quadrotor model anatomy, and 360-degree 120-ray gpu_lidar parameters) and
renders a high-resolution animated 2D top-down Gazebo environment GIF driven
by the exact same Voronoi + Momentum + APF + Wall-Sliding swarm math as
`src/environment.rs`, `src/planner.rs`, and `src/drone.rs`.
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# SDF Parsing
# ---------------------------------------------------------------------------

@dataclass
class BoxObstacle:
    name: str
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    yaw: float
    diffuse_rgb: Tuple[int, int, int]
    is_boundary: bool = False
    is_rubble: bool = False


@dataclass
class DroneSpec:
    model_name: str
    drone_id: int
    x: float
    y: float
    z: float
    color_rgb: Tuple[int, int, int]
    lidar_samples: int = 120
    lidar_min: float = 0.4
    lidar_max: float = 8.0


@dataclass
class GazeboWorld:
    width: float = 100.0
    height: float = 100.0
    sun_dir: Tuple[float, float, float] = (-0.3, 0.2, -0.9)
    ground_rgb: Tuple[int, int, int] = (36, 43, 56)
    obstacles: List[BoxObstacle] = field(default_factory=list)
    drones: List[DroneSpec] = field(default_factory=list)


def _parse_floats(text: Optional[str], default: Tuple[float, ...]) -> Tuple[float, ...]:
    if not text:
        return default
    parts = text.strip().split()
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        return default


def _rgb255(rgba_str: Optional[str], default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    vals = _parse_floats(rgba_str, ())
    if len(vals) >= 3:
        return tuple(max(0, min(255, int(round(c * 255)))) for c in vals[:3])  # type: ignore
    return default


def parse_sdf_world(sdf_path: str) -> GazeboWorld:
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    world_el = root.find("world")
    if world_el is None:
        raise ValueError(f"No <world> element found in {sdf_path}")

    gw = GazeboWorld()

    # Directional light (sun) for shadow projection
    for light in world_el.findall("light"):
        if light.attrib.get("type") == "directional":
            dir_el = light.find("direction")
            if dir_el is not None:
                d = _parse_floats(dir_el.text, gw.sun_dir)
                if len(d) == 3:
                    gw.sun_dir = (d[0], d[1], d[2])
            break

    for model in world_el.findall("model"):
        mname = model.attrib.get("name", "")
        mpose = _parse_floats(model.findtext("pose"), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        if mname == "disaster_ground":
            size_el = model.find(".//visual/geometry/box/size")
            if size_el is not None:
                sz = _parse_floats(size_el.text, (100.0, 100.0, 0.2))
                gw.width, gw.height = sz[0], sz[1]
            diff_el = model.find(".//visual/material/diffuse")
            if diff_el is not None:
                gw.ground_rgb = _rgb255(diff_el.text, gw.ground_rgb)
            continue

        if mname == "boundary_walls":
            link = model.find("link")
            if link is not None:
                for vis in link.findall("visual"):
                    vpose = _parse_floats(vis.findtext("pose"), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    sz = _parse_floats(vis.findtext("geometry/box/size"), (1.0, 1.0, 4.0))
                    diff = _rgb255(vis.findtext("material/diffuse"), (191, 77, 71))
                    gw.obstacles.append(
                        BoxObstacle(
                            name=vis.attrib.get("name", "boundary"),
                            cx=mpose[0] + vpose[0],
                            cy=mpose[1] + vpose[1],
                            cz=mpose[2] + vpose[2],
                            sx=sz[0],
                            sy=sz[1],
                            sz=sz[2],
                            yaw=mpose[5] + vpose[5],
                            diffuse_rgb=diff,
                            is_boundary=True,
                        )
                    )
            continue

        if mname.startswith("wall_") or mname.startswith("rubble_"):
            vis = model.find(".//visual")
            if vis is None:
                continue
            sz = _parse_floats(vis.findtext("geometry/box/size"), (1.0, 1.0, 2.5))
            diff = _rgb255(
                vis.findtext("material/diffuse"),
                (133, 117, 102) if mname.startswith("rubble_") else (209, 82, 77),
            )
            gw.obstacles.append(
                BoxObstacle(
                    name=mname,
                    cx=mpose[0],
                    cy=mpose[1],
                    cz=mpose[2],
                    sx=sz[0],
                    sy=sz[1],
                    sz=sz[2],
                    yaw=mpose[5],
                    diffuse_rgb=diff,
                    is_rubble=mname.startswith("rubble_"),
                )
            )
            continue

        if mname.startswith("drone_"):
            try:
                did = int(mname.split("_", 1)[1])
            except ValueError:
                did = len(gw.drones) + 1
            beacon_diff = model.findtext(".//visual[@name='beacon_vis']/material/diffuse")
            color_rgb = _rgb255(beacon_diff, (0, 255, 255))
            lidar = model.find(".//sensor[@name='lidar_2d']/lidar")
            samples, rmin, rmax = 120, 0.4, 8.0
            if lidar is not None:
                s_txt = lidar.findtext("scan/horizontal/samples")
                if s_txt:
                    samples = int(float(s_txt))
                mn_txt = lidar.findtext("range/min")
                mx_txt = lidar.findtext("range/max")
                if mn_txt:
                    rmin = float(mn_txt)
                if mx_txt:
                    rmax = float(mx_txt)
            gw.drones.append(
                DroneSpec(
                    model_name=mname,
                    drone_id=did,
                    x=mpose[0],
                    y=mpose[1],
                    z=mpose[2],
                    color_rgb=color_rgb,
                    lidar_samples=samples,
                    lidar_min=rmin,
                    lidar_max=rmax,
                )
            )

    gw.drones.sort(key=lambda d: d.drone_id)
    return gw


# ---------------------------------------------------------------------------
# Exact Swarm Simulation (matches src/environment.rs, planner.rs, drone.rs)
# ---------------------------------------------------------------------------

def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact Felzenszwalb-Huttenlocher 1D squared EDT."""
    n = len(f)
    v = [0] * n
    z = [0.0] * (n + 1)
    k = 0
    v[0] = 0
    z[0] = -1e30
    z[1] = 1e30
    for q in range(1, n):
        while True:
            vk = v[k]
            s = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                if k == 0:
                    break
                k -= 1
            else:
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = 1e30
                break
        if k == 0 and v[0] != q:
            vk = v[0]
            s = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
            if s <= z[0]:
                v[0] = q
                z[0] = -1e30
                z[1] = 1e30
    out = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dx = q - v[k]
        out[q] = dx * dx + f[v[k]]
    return out


class SwarmSimMirror:
    """Faithful Python mirror of Rust `SwarmSimulation` for rendering."""

    def __init__(self, gw: GazeboWorld, sensor_radius: float = 6.0, dt: float = 0.5):
        self.w = int(round(gw.width))
        self.h = int(round(gw.height))
        self.dt = dt
        self.sensor_radius = sensor_radius
        # 0 = Explored, 1 = Unexplored, 2 = Wall
        self.grid = np.ones((self.h, self.w), dtype=np.uint8)
        self._add_disaster_zone_layout()
        self._update_wall_cache()

        self.drones = []
        for spec in gw.drones:
            self.drones.append({
                "id": spec.drone_id,
                "name": spec.model_name,
                "pos": np.array([spec.x, spec.y], dtype=np.float64),
                "z": spec.z,
                "vel": np.array([0.0, 0.0], dtype=np.float64),
                "color": spec.color_rgb,
                "active": True,
                "history": [(spec.x, spec.y)],
                "centroid": np.array([spec.x, spec.y], dtype=np.float64),
                "lidar_samples": spec.lidar_samples,
                "lidar_min": spec.lidar_min,
                "lidar_max": spec.lidar_max,
                "claimed": 0,
                "collisions": 0,
                "fail_step": None,
            })

        self.step_count = 0
        self.coverage_history: List[float] = []
        self.update_sensors()
        self.coverage_history.append(self.get_coverage_ratio())

    def _add_rect(self, x: int, y: int, w: int, h: int):
        self.grid[y:min(y + h, self.h), x:min(x + w, self.w)] = 2

    def _add_disaster_zone_layout(self):
        t = 2
        self.grid[:t, :] = 2
        self.grid[-t:, :] = 2
        self.grid[:, :t] = 2
        self.grid[:, -t:] = 2
        walls = [
            (15, 25, 45, 3), (70, 25, 25, 3), (5, 55, 35, 3), (50, 55, 45, 3),
            (35, 5, 3, 20), (65, 28, 3, 27), (35, 58, 3, 25), (70, 70, 3, 25),
        ]
        for x, y, w, h in walls:
            self._add_rect(x, y, w, h)
        rubble = [
            (18, 10, 6, 6), (75, 12, 8, 5), (20, 70, 8, 8), (48, 38, 7, 7),
            (82, 40, 6, 8), (52, 78, 6, 6), (80, 80, 6, 6),
        ]
        for x, y, w, h in rubble:
            self._add_rect(x, y, w, h)

    def _update_wall_cache(self):
        d = np.where(self.grid == 2, 0.0, 1e20)
        for x in range(self.w):
            d[:, x] = _edt_1d(d[:, x])
        for y in range(self.h):
            d[y, :] = _edt_1d(d[y, :])
        self.dist = np.sqrt(np.maximum(d, 0.0))
        # Match Rust central / forward / backward differences
        self.gy, self.gx = np.gradient(self.dist)

    def get_dist_grad(self, pos: np.ndarray) -> Tuple[float, float, float]:
        ix = int(np.clip(round(pos[0]), 0, self.w - 1))
        iy = int(np.clip(round(pos[1]), 0, self.h - 1))
        return float(self.dist[iy, ix]), float(self.gx[iy, ix]), float(self.gy[iy, ix])

    def update_sensors(self):
        r = int(math.ceil(self.sensor_radius))
        r_sq = self.sensor_radius ** 2
        for d in self.drones:
            if not d["active"]:
                continue
            px, py = d["pos"]
            x0 = max(0, int(math.floor(px)) - r)
            x1 = min(self.w, int(math.floor(px)) + r + 1)
            y0 = max(0, int(math.floor(py)) - r)
            y1 = min(self.h, int(math.floor(py)) + r + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = ((xx - px) ** 2 + (yy - py) ** 2 <= r_sq) & (self.grid[y0:y1, x0:x1] == 1)
            self.grid[y0:y1, x0:x1][mask] = 0

    def get_coverage_ratio(self) -> float:
        exp = int(np.sum(self.grid == 0))
        unexp = int(np.sum(self.grid == 1))
        tot = exp + unexp
        return 1.0 if tot == 0 else exp / tot

    def inject_failure(self, drone_id: int):
        for d in self.drones:
            if d["id"] == drone_id and d["active"]:
                d["active"] = False
                d["vel"] = np.array([0.0, 0.0], dtype=np.float64)
                d["fail_step"] = self.step_count

    def compute_voronoi_targets(self):
        active = [d for d in self.drones if d["active"]]
        if not active:
            return
        ys, xs = np.where(self.grid == 1)
        if len(xs) == 0:
            for d in active:
                d["centroid"] = d["pos"].copy()
                d["claimed"] = 0
            return
        n_unexp = len(xs)
        stride = (n_unexp // 5000 + 1) if n_unexp > 5000 else 1
        coords = np.column_stack((xs[::stride].astype(np.float64), ys[::stride].astype(np.float64)))
        pos_mat = np.array([d["pos"] for d in active])  # (K, 2)
        diff = coords[:, None, :] - pos_mat[None, :, :]  # (N, K, 2)
        dists = np.linalg.norm(diff, axis=2)  # (N, K)
        owners = np.argmin(dists, axis=1)  # (N,)

        for k, d in enumerate(active):
            mask = owners == k
            d["claimed"] = int(np.sum(mask))
            if not np.any(mask):
                nearest_idx = int(np.argmin(dists[:, k]))
                d["centroid"] = coords[nearest_idx].copy()
                continue
            claimed = coords[mask]
            d_to_c = diff[mask, k, :]
            dc = dists[mask, k]
            prox_w = 1.0 / (dc + 6.0)
            speed = float(np.linalg.norm(d["vel"]))
            if speed > 0.2:
                vu = d["vel"] / speed
                cos_t = (d_to_c @ vu) / (dc + 1e-6)
                mom_w = np.exp(1.2 * cos_t)
            else:
                mom_w = 1.0
            w = prox_w * mom_w
            w_sum = float(np.sum(w))
            if w_sum > 0.0:
                d["centroid"] = (w[:, None] * claimed).sum(axis=0) / w_sum
            else:
                d["centroid"] = d["pos"].copy()

    def step(self) -> float:
        self.step_count += 1
        self.compute_voronoi_targets()
        forces = {}
        for i, d in enumerate(self.drones):
            if not d["active"]:
                forces[d["id"]] = np.zeros(2)
                continue
            # Attraction
            to_t = d["centroid"] - d["pos"]
            dist_t = float(np.linalg.norm(to_t))
            f_att = (to_t / dist_t) * min(dist_t * 2.0, 6.5) if dist_t > 0.1 else np.zeros(2)

            # Inter-drone repulsion
            f_drone = np.zeros(2)
            for j, other in enumerate(self.drones):
                if j == i or not other["active"]:
                    continue
                dv = d["pos"] - other["pos"]
                dist = float(np.linalg.norm(dv))
                if 1e-3 < dist < 5.0:
                    mag = min(24.0 * (1.0 / dist - 1.0 / 5.0) / (dist * dist), 25.0)
                    f_drone += (dv / dist) * mag

            # Wall repulsion + sliding
            wdist, gx, gy = self.get_dist_grad(d["pos"])
            if wdist <= 0.8:
                d["collisions"] += 1
                g = np.array([gx, gy])
                gm = float(np.linalg.norm(g))
                if gm > 1e-4:
                    f_wall = (g / gm) * 64.0
                else:
                    ctr = np.array([self.w * 0.5, self.h * 0.5])
                    cv = ctr - d["pos"]
                    cm = float(np.linalg.norm(cv))
                    f_wall = (cv / cm) * 32.0 if cm > 1e-9 else np.zeros(2)
            elif wdist < 4.5:
                g = np.array([gx, gy])
                gm = float(np.linalg.norm(g))
                normal = (g / gm) if gm > 1e-4 else np.array([1.0, 0.0])
                rep_mag = min(32.0 * (1.0 / wdist - 1.0 / 4.5) / (wdist ** 1.2), 40.0)
                f_rep = normal * rep_mag
                t1 = np.array([-normal[1], normal[0]])
                tangent = t1 if float(np.dot(to_t, t1)) >= 0.0 else -t1
                f_slide = tangent * 6.0 * (1.0 - wdist / 4.5)
                f_wall = f_rep + f_slide
            else:
                f_wall = np.zeros(2)

            forces[d["id"]] = f_att + f_wall + f_drone

        for d in self.drones:
            if not d["active"]:
                continue
            acc = forces[d["id"]]
            am = float(np.linalg.norm(acc))
            if am > 4.0:
                acc = (acc / am) * 4.0
            vel = d["vel"] * (1.0 - 0.08) + acc * self.dt
            sp = float(np.linalg.norm(vel))
            if sp > 3.0:
                vel = (vel / sp) * 3.0
            d["vel"] = vel
            pos = d["pos"] + vel * self.dt
            pos[0] = float(np.clip(pos[0], 1.5, self.w - 2.5))
            pos[1] = float(np.clip(pos[1], 1.5, self.h - 2.5))
            d["pos"] = pos
            d["history"].append((float(pos[0]), float(pos[1])))

        self.update_sensors()
        cov = self.get_coverage_ratio()
        self.coverage_history.append(cov)
        return cov


# ---------------------------------------------------------------------------
# Vectorized 2D LiDAR Raycasting Against SDF Oriented Boxes
# ---------------------------------------------------------------------------

def raycast_lidar(
    px: float,
    py: float,
    samples: int,
    max_range: float,
    obstacles: List[BoxObstacle],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast `samples` 360-deg rays against SDF boxes; returns (end_x, end_y, hit_mask)."""
    angles = np.linspace(-math.pi, math.pi, samples, endpoint=False)
    dx = np.cos(angles)
    dy = np.sin(angles)
    best_t = np.full(samples, max_range, dtype=np.float64)
    hit = np.zeros(samples, dtype=bool)

    for ob in obstacles:
        # Quick bounding-circle cull
        max_half = 0.5 * math.hypot(ob.sx, ob.sy)
        if math.hypot(px - ob.cx, py - ob.cy) > max_range + max_half:
            continue
        c = math.cos(-ob.yaw)
        s = math.sin(-ob.yaw)
        # Origin in box-local coordinates
        ox = (px - ob.cx) * c - (py - ob.cy) * s
        oy = (px - ob.cx) * s + (py - ob.cy) * c
        # Ray dirs in box-local coordinates
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        hx = ob.sx * 0.5
        hy = ob.sy * 0.5

        with np.errstate(divide="ignore", invalid="ignore"):
            tx1 = (-hx - ox) / lx
            tx2 = (hx - ox) / lx
            ty1 = (-hy - oy) / ly
            ty2 = (hy - oy) / ly
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        valid = (tmax >= np.maximum(tmin, 0.0)) & (tmin >= 0.0) & (tmin < best_t)
        best_t = np.where(valid, tmin, best_t)
        hit |= valid

    end_x = px + dx * best_t
    end_y = py + dy * best_t
    return end_x, end_y, hit


# ---------------------------------------------------------------------------
# High-Quality Gazebo 2D Top-Down Renderer
# ---------------------------------------------------------------------------

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
F_TITLE = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans-Bold.ttf", 18)
F_SUB = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans.ttf", 11)
F_SEC = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans-Bold.ttf", 11)
F_BIG = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans-Bold.ttf", 24)
F_BODY = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans.ttf", 11)
F_BODY_B = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans-Bold.ttf", 11)
F_MONO = ImageFont.truetype(f"{FONT_DIR}/DejaVuSansMono.ttf", 10)
F_MONO_B = ImageFont.truetype(f"{FONT_DIR}/DejaVuSansMono-Bold.ttf", 10)
F_TINY = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans.ttf", 9)

CANVAS_W, CANVAS_H = 1160, 740
MAP_X0, MAP_Y0 = 36, 42
MAP_PX = 660  # 6.6 px/m
SCALE = MAP_PX / 100.0
SIDE_X = MAP_X0 + MAP_PX + 28
SIDE_W = CANVAS_W - SIDE_X - 24


def w2p(x: float, y: float) -> Tuple[float, float]:
    """World (m, Y-up) to screen pixel (Y-down)."""
    return (MAP_X0 + x * SCALE, MAP_Y0 + (100.0 - y) * SCALE)


def box_poly(cx: float, cy: float, sx: float, sy: float, yaw: float, ox: float = 0.0, oy: float = 0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = sx * 0.5, sy * 0.5
    pts = []
    for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        wx = cx + lx * c - ly * s + ox
        wy = cy + lx * s + ly * c + oy
        pts.append(w2p(wx, wy))
    return pts


def build_static_layers(gw: GazeboWorld) -> Tuple[Image.Image, Image.Image]:
    """Pre-render (1) Gazebo concrete ground + grid + shadows, (2) 3D-shaded SDF obstacle layer."""
    # Base canvas + ground
    base = Image.new("RGBA", (CANVAS_W, CANVAS_H), (10, 14, 21, 255))
    draw = ImageDraw.Draw(base, "RGBA")

    # Subtle concrete floor
    gr, gg, gb = gw.ground_rgb
    draw.rectangle([MAP_X0, MAP_Y0, MAP_X0 + MAP_PX, MAP_Y0 + MAP_PX], fill=(gr, gg, gb, 255))

    # Gazebo metric grid lines (5m minor, 10m major)
    for m in range(0, 101, 5):
        px, _ = w2p(m, 0)
        _, py = w2p(0, m)
        is_major = (m % 10 == 0)
        col = (68, 82, 102, 115) if is_major else (52, 62, 78, 55)
        draw.line([(px, MAP_Y0), (px, MAP_Y0 + MAP_PX)], fill=col, width=1)
        draw.line([(MAP_X0, py), (MAP_X0 + MAP_PX, py)], fill=col, width=1)
        if is_major:
            draw.text((px - 8, MAP_Y0 + MAP_PX + 6), f"{m}m", fill=(125, 140, 160, 255), font=F_TINY)
            draw.text((MAP_X0 - 29, py - 5), f"{m}m", fill=(125, 140, 160, 255), font=F_TINY)

    # World frame header above map
    draw.text((MAP_X0, 14), "GAZEBO HARMONIC · 2D TOP-DOWN VIEW", fill=(226, 232, 240, 255), font=F_SEC)
    draw.text((MAP_X0 + 275, 15), "world: disaster_zone.sdf  (100m × 100m, z_cruise = 2.0m)", fill=(100, 116, 139, 255), font=F_MONO)

    # Sun direction shadow projection offsets per meter height
    sdx, sdy, sdz = gw.sun_dir
    sh_factor_x = (-sdx / abs(sdz)) * 0.85 if abs(sdz) > 1e-4 else 0.35
    sh_factor_y = (-sdy / abs(sdz)) * 0.85 if abs(sdz) > 1e-4 else -0.25

    # Obstacle shadows on ground
    shadow_layer = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer, "RGBA")
    for ob in gw.obstacles:
        if ob.is_boundary:
            continue
        sh_ox = ob.sz * sh_factor_x
        sh_oy = ob.sz * sh_factor_y
        pts = box_poly(ob.cx, ob.cy, ob.sx, ob.sy, ob.yaw, sh_ox, sh_oy)
        sd.polygon(pts, fill=(0, 0, 0, 105))
    base = Image.alpha_composite(base, shadow_layer)

    # Static SDF obstacle layer (rendered above explored overlay so walls stay crisp)
    obs_layer = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    od = ImageDraw.Draw(obs_layer, "RGBA")
    for ob in gw.obstacles:
        pts = box_poly(ob.cx, ob.cy, ob.sx, ob.sy, ob.yaw)
        r, g, b = ob.diffuse_rgb
        if ob.is_boundary:
            od.polygon(pts, fill=(int(r * 0.68), int(g * 0.68), int(b * 0.68), 255), outline=(40, 22, 24, 255))
        elif ob.is_rubble:
            # Weathered rubble block with bevel highlight
            od.polygon(pts, fill=(r, g, b, 255), outline=(48, 40, 34, 255))
            inner = box_poly(ob.cx, ob.cy, max(0.5, ob.sx - 1.1), max(0.5, ob.sy - 1.1), ob.yaw)
            od.polygon(inner, fill=(min(255, r + 22), min(255, g + 20), min(255, b + 16), 255))
            # Subtle rubble texture cross lines
            od.line([inner[0], inner[2]], fill=(90, 78, 68, 130), width=1)
            od.line([inner[1], inner[3]], fill=(90, 78, 68, 130), width=1)
        else:
            # Concrete collapsed wall with top-face highlight
            od.polygon(pts, fill=(int(r * 0.85), int(g * 0.82), int(b * 0.82), 255), outline=(70, 25, 25, 255))
            inner = box_poly(ob.cx, ob.cy, max(0.4, ob.sx - 0.9), max(0.4, ob.sy - 0.9), ob.yaw)
            od.polygon(inner, fill=(min(255, r + 18), min(255, g + 14), min(255, b + 14), 255))

    # Map frame border
    od.rectangle([MAP_X0, MAP_Y0, MAP_X0 + MAP_PX, MAP_Y0 + MAP_PX], outline=(56, 72, 96, 255), width=2)

    # Gazebo origin triad gizmo (+X red, +Y green) at (0,0)
    ox, oy = w2p(2.5, 2.5)
    od.line([(ox, oy), (ox + 26, oy)], fill=(239, 68, 68, 255), width=2)
    od.line([(ox, oy), (ox, oy - 26)], fill=(34, 197, 94, 255), width=2)
    od.ellipse([ox - 3, oy - 3, ox + 3, oy + 3], fill=(59, 130, 246, 255))
    od.text((ox + 28, oy - 6), "X", fill=(248, 113, 113, 255), font=F_TINY)
    od.text((ox - 3, oy - 38), "Y", fill=(74, 222, 128, 255), font=F_TINY)

    # Sun direction indicator badge (top-right inside map border)
    od.rounded_rectangle([MAP_X0 + MAP_PX - 138, MAP_Y0 + 8, MAP_X0 + MAP_PX - 8, MAP_Y0 + 30],
                         radius=4, fill=(15, 23, 42, 190), outline=(71, 85, 105, 180))
    od.ellipse([MAP_X0 + MAP_PX - 130, MAP_Y0 + 13, MAP_X0 + MAP_PX - 118, MAP_Y0 + 25],
               fill=(250, 204, 21, 255))
    od.text((MAP_X0 + MAP_PX - 112, MAP_Y0 + 13), "Sun + Shadows ON", fill=(226, 232, 240, 255), font=F_TINY)

    return base, obs_layer


def draw_quadrotor(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    vel: np.ndarray,
    color: Tuple[int, int, int],
    active: bool,
    step: int,
    label: str,
    sun_dx: float,
    sun_dy: float,
):
    px_f, py_f = w2p(x, y)
    px, py = int(round(px_f)), int(round(py_f))
    r, g, b = color

    if not active:
        # Crashed drone marker with fading pulse
        draw.ellipse([px - 16, py - 16, px + 16, py + 16], fill=(220, 38, 38, 45), outline=(239, 68, 68, 190), width=2)
        draw.line([(px - 9, py - 9), (px + 9, py + 9)], fill=(248, 113, 113, 255), width=3)
        draw.line([(px + 9, py - 9), (px - 9, py + 9)], fill=(248, 113, 113, 255), width=3)
        draw.rounded_rectangle([px + 12, py - 10, px + 62, py + 6], radius=3, fill=(127, 29, 29, 230), outline=(248, 113, 113, 255))
        draw.text((px + 16, py - 7), "FAULT", fill=(254, 226, 226, 255), font=F_TINY)
        return

    # Altitude drop shadow (z=2.0m offset by sun vector)
    shx, shy = w2p(x - sun_dx * 2.1, y - sun_dy * 2.1)
    draw.ellipse([shx - 8, shy - 8, shx + 8, shy + 8], fill=(0, 0, 0, 95))

    # Orientation yaw follows velocity if moving
    speed = float(np.linalg.norm(vel))
    yaw = math.atan2(vel[1], vel[0]) if speed > 0.15 else math.pi * 0.25

    # X-frame arms & 4 rotors (matching recon_drone/model.sdf)
    arm_r = 9.0
    for k in range(4):
        ang = yaw + math.pi * 0.25 + k * (math.pi * 0.5)
        rx = px + arm_r * math.cos(ang)
        ry = py - arm_r * math.sin(ang)
        draw.line([(px, py), (rx, ry)], fill=(148, 163, 184, 255), width=2)
        # Rotor disk blur
        draw.ellipse([rx - 5.2, ry - 5.2, rx + 5.2, ry + 5.2],
                     fill=(r, g, b, 55), outline=(r, g, b, 210), width=1)
        # Spinning blade line
        bang = step * 1.6 + k * 1.1
        bx = 4.2 * math.cos(bang)
        by = 4.2 * math.sin(bang)
        draw.line([(rx - bx, ry - by), (rx + bx, ry + by)], fill=(255, 255, 255, 190), width=1)

    # Central carbon chassis
    draw.rectangle([px - 4.5, py - 4.5, px + 4.5, py + 4.5],
                   fill=(30, 41, 59, 255), outline=(226, 232, 240, 230), width=1)
    # Emissive beacon glow
    draw.ellipse([px - 5.5, py - 5.5, px + 5.5, py + 5.5], fill=(r, g, b, 75))
    draw.ellipse([px - 2.8, py - 2.8, px + 2.8, py + 2.8], fill=(r, g, b, 255))

    # Velocity heading arrow
    if speed > 0.2:
        hx = px + (vel[0] / speed) * 16.0
        hy = py - (vel[1] / speed) * 16.0
        draw.line([(px, py), (hx, hy)], fill=(255, 255, 255, 215), width=1)

    # Compact floating model tag
    draw.rounded_rectangle([px + 10, py - 15, px + 54, py - 2], radius=2,
                           fill=(15, 23, 42, 195), outline=(r, g, b, 150))
    draw.text((px + 13, py - 14), label, fill=(241, 245, 249, 255), font=F_TINY)


def render_frame(
    sim: SwarmSimMirror,
    gw: GazeboWorld,
    base_img: Image.Image,
    obs_layer: Image.Image,
    max_steps: int,
    target_cov: float,
    voronoi_coarse: Tuple[np.ndarray, np.ndarray],
) -> Image.Image:
    frame = base_img.copy()
    ov = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")

    # 1. Explored coverage tint (translucent slate-cyan floor)
    exp_rgba = np.zeros((sim.h, sim.w, 4), dtype=np.uint8)
    exp_mask = (sim.grid == 0)
    exp_rgba[exp_mask] = (34, 197, 224, 52)
    exp_img = Image.fromarray(np.flipud(exp_rgba), mode="RGBA").resize(
        (MAP_PX, MAP_PX), resample=Image.BILINEAR
    )
    ov.alpha_composite(exp_img, (MAP_X0, MAP_Y0))

    # 2. Subtle Voronoi territory tint on unexplored cells
    active = [d for d in sim.drones if d["active"]]
    if active:
        vx, vy = voronoi_coarse
        pos_mat = np.array([d["pos"] for d in active])
        diff = np.stack((vx, vy), axis=-1)[:, None, :] - pos_mat[None, :, :]
        owners = np.argmin(np.sum(diff * diff, axis=2), axis=1).reshape((50, 50))
        v_rgba = np.zeros((50, 50, 4), dtype=np.uint8)
        for k, d in enumerate(active):
            r, g, b = d["color"]
            v_rgba[owners == k] = (r, g, b, 20)
        # Only tint unexplored region
        unexp_sub = (sim.grid[1::2, 1::2] == 1)
        v_rgba[~unexp_sub] = (0, 0, 0, 0)
        v_img = Image.fromarray(np.flipud(v_rgba), mode="RGBA").resize(
            (MAP_PX, MAP_PX), resample=Image.BILINEAR
        )
        ov.alpha_composite(v_img, (MAP_X0, MAP_Y0))

    # 3. Real 120-ray 360-deg gpu_lidar fans & wall hit-points
    lidar_hits_map = {}
    for d in sim.drones:
        if not d["active"]:
            lidar_hits_map[d["id"]] = 0
            continue
        r, g, b = d["color"]
        ex, ey, hit = raycast_lidar(
            float(d["pos"][0]), float(d["pos"][1]),
            d["lidar_samples"], d["lidar_max"], gw.obstacles
        )
        lidar_hits_map[d["id"]] = int(np.sum(hit))
        poly = [w2p(float(x), float(y)) for x, y in zip(ex, ey)]
        od.polygon(poly, fill=(r, g, b, 28), outline=(r, g, b, 90))
        # Draw sample rays every 6th beam for crispness
        px0, py0 = w2p(float(d["pos"][0]), float(d["pos"][1]))
        for idx in range(0, len(ex), 6):
            rx, ry = w2p(float(ex[idx]), float(ey[idx]))
            od.line([(px0, py0), (rx, ry)], fill=(r, g, b, 42), width=1)
        # Bright LiDAR hit dots where laser strikes wall/rubble
        for idx in np.where(hit)[0]:
            hx, hy = w2p(float(ex[idx]), float(ey[idx]))
            od.ellipse([hx - 1.6, hy - 1.6, hx + 1.6, hy + 1.6], fill=(255, 255, 255, 210))

    frame = Image.alpha_composite(frame, ov)
    # Composite SDF obstacles sharply over floor tint & LiDAR fans
    frame = Image.alpha_composite(frame, obs_layer)

    # 4. Trails, Voronoi target vectors, centroid stars, and quadrotors
    act_layer = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    ad = ImageDraw.Draw(act_layer, "RGBA")

    for d in sim.drones:
        r, g, b = d["color"]
        hist = d["history"]
        if len(hist) >= 2:
            # Fading trail (brighter near drone)
            n = len(hist)
            pts = [w2p(hx, hy) for hx, hy in hist]
            for i in range(n - 1):
                alpha = int(55 + 145 * (i / max(1, n - 1))) if d["active"] else 75
                ad.line([pts[i], pts[i + 1]], fill=(r, g, b, alpha), width=2)

        if d["active"]:
            # Dashed attraction line to Voronoi target centroid
            sx, sy = w2p(float(d["pos"][0]), float(d["pos"][1]))
            tx, ty = w2p(float(d["centroid"][0]), float(d["centroid"][1]))
            dist_px = math.hypot(tx - sx, ty - sy)
            steps_dash = max(1, int(dist_px / 8))
            for k in range(0, steps_dash, 2):
                f0 = k / steps_dash
                f1 = min(1.0, (k + 1) / steps_dash)
                ad.line(
                    [(sx + (tx - sx) * f0, sy + (ty - sy) * f0),
                     (sx + (tx - sx) * f1, sy + (ty - sy) * f1)],
                    fill=(r, g, b, 150),
                    width=1,
                )
            # Target centroid star
            for ang in (0, math.pi * 0.5, math.pi * 0.25, math.pi * 0.75):
                rad = 5.5 if ang in (0, math.pi * 0.5) else 4.0
                ad.line(
                    [(tx - rad * math.cos(ang), ty - rad * math.sin(ang)),
                     (tx + rad * math.cos(ang), ty + rad * math.sin(ang))],
                    fill=(r, g, b, 235),
                    width=2,
                )

    for d in sim.drones:
        draw_quadrotor(
            ad, float(d["pos"][0]), float(d["pos"][1]), d["vel"], d["color"],
            d["active"], sim.step_count, d["name"], gw.sun_dir[0], gw.sun_dir[1]
        )

    frame = Image.alpha_composite(frame, act_layer)

    # 5. Telemetry Sidebar
    sd = ImageDraw.Draw(frame, "RGBA")
    sd.rounded_rectangle([SIDE_X, MAP_Y0, SIDE_X + SIDE_W, MAP_Y0 + MAP_PX],
                         radius=8, fill=(16, 22, 33, 255), outline=(48, 62, 82, 255), width=2)

    y = MAP_Y0 + 18
    sd.text((SIDE_X + 18, y), "MISSION TELEMETRY", fill=(56, 189, 248, 255), font=F_TITLE)
    y += 26
    sd.text((SIDE_X + 18, y), "Decentralized Swarm · Voronoi + APF + Zenoh", fill=(148, 163, 184, 255), font=F_SUB)
    y += 22
    sd.line([(SIDE_X + 18, y), (SIDE_X + SIDE_W - 18, y)], fill=(48, 62, 82, 255), width=1)
    y += 14

    cov = sim.coverage_history[-1]
    sim_t = sim.step_count * sim.dt
    sd.text((SIDE_X + 18, y), f"STEP  {sim.step_count:>3} / {max_steps}", fill=(226, 232, 240, 255), font=F_MONO_B)
    sd.text((SIDE_X + SIDE_W - 118, y), f"SIM TIME  {sim_t:5.1f}s", fill=(148, 163, 184, 255), font=F_MONO)
    y += 22

    # Big Coverage KPI
    sd.text((SIDE_X + 18, y), f"{cov * 100.0:.1f}%", fill=(52, 211, 153, 255), font=F_BIG)
    sd.text((SIDE_X + 122, y + 8), f"EXPLORED  (target {target_cov * 100:.0f}%)", fill=(148, 163, 184, 255), font=F_MONO)
    y += 34

    # Progress bar
    bx0, bx1 = SIDE_X + 18, SIDE_X + SIDE_W - 18
    sd.rounded_rectangle([bx0, y, bx1, y + 12], radius=4, fill=(30, 41, 59, 255), outline=(51, 65, 85, 255))
    fill_w = int((bx1 - bx0 - 4) * min(1.0, cov / max(1e-6, target_cov)))
    if fill_w > 2:
        sd.rounded_rectangle([bx0 + 2, y + 2, bx0 + 2 + fill_w, y + 10], radius=3, fill=(16, 185, 129, 255))
    y += 22

    # Live coverage sparkline
    sp_h = 74
    sd.rounded_rectangle([bx0, y, bx1, y + sp_h], radius=5, fill=(11, 16, 25, 255), outline=(45, 58, 76, 255))
    sd.text((bx0 + 8, y + 5), "COVERAGE PROGRESSION", fill=(100, 116, 139, 255), font=F_TINY)
    plot_top = y + 20
    plot_bot = y + sp_h - 6
    plot_h = plot_bot - plot_top
    # Target dashed line
    ty_line = int(round(plot_bot - target_cov * plot_h))
    for xx in range(bx0 + 6, bx1 - 6, 8):
        sd.line([(xx, ty_line), (min(bx1 - 6, xx + 4), ty_line)], fill=(52, 211, 153, 150), width=1)
    sd.text((bx1 - 36, ty_line - 11), f"{target_cov * 100:.0f}%", fill=(52, 211, 153, 190), font=F_TINY)
    hist_c = sim.coverage_history
    if len(hist_c) >= 2:
        pts = []
        for idx, val in enumerate(hist_c):
            cx_p = bx0 + 6 + (idx / max(1, max_steps)) * (bx1 - bx0 - 12)
            cy_p = plot_bot - val * plot_h
            pts.append((cx_p, cy_p))
        sd.line(pts, fill=(34, 211, 238, 255), width=2)
    y += sp_h + 12

    # Fault status banner
    failed = [d for d in sim.drones if not d["active"]]
    n_active = len(sim.drones) - len(failed)
    if failed:
        f_names = ", ".join(d["name"].upper() for d in failed)
        sd.rounded_rectangle([bx0, y, bx1, y + 34], radius=5, fill=(69, 10, 10, 235), outline=(239, 68, 68, 255), width=1)
        sd.text((bx0 + 10, y + 5), f"ALERT: {f_names} FAULT DETECTED", fill=(254, 202, 202, 255), font=F_MONO_B)
        sd.text((bx0 + 10, y + 18), "Voronoi territories dynamically rebalanced", fill=(252, 165, 165, 255), font=F_TINY)
    elif cov >= target_cov:
        sd.rounded_rectangle([bx0, y, bx1, y + 34], radius=5, fill=(6, 78, 59, 235), outline=(52, 211, 153, 255), width=1)
        sd.text((bx0 + 10, y + 5), "MISSION TARGET REACHED", fill=(209, 250, 229, 255), font=F_MONO_B)
        sd.text((bx0 + 10, y + 18), "All surviving peers holding station", fill=(167, 243, 208, 255), font=F_TINY)
    else:
        sd.rounded_rectangle([bx0, y, bx1, y + 34], radius=5, fill=(15, 23, 42, 235), outline=(56, 189, 248, 180), width=1)
        sd.text((bx0 + 10, y + 5), f"SWARM STATUS: {n_active}/{len(sim.drones)} UAVs ACTIVE", fill=(186, 230, 253, 255), font=F_MONO_B)
        sd.text((bx0 + 10, y + 18), "Autonomous Voronoi + APF wall-sliding recon", fill=(148, 163, 184, 255), font=F_TINY)
    y += 46

    # Per-drone telemetry cards
    sd.text((bx0, y), "UAV FLEET  (/model/drone_k/cmd_vel & /scan)", fill=(148, 163, 184, 255), font=F_TINY)
    y += 14
    for d in sim.drones:
        r, g, b = d["color"]
        card_h = 62
        border = (r, g, b, 180) if d["active"] else (220, 38, 38, 190)
        bg = (22, 30, 46, 255) if d["active"] else (42, 18, 22, 255)
        sd.rounded_rectangle([bx0, y, bx1, y + card_h], radius=5, fill=bg, outline=border, width=1)
        # Color swatch dot
        sd.ellipse([bx0 + 10, y + 11, bx0 + 20, y + 21], fill=(r, g, b, 255) if d["active"] else (239, 68, 68, 255))
        sd.text((bx0 + 28, y + 9), f"{d['name']}", fill=(241, 245, 249, 255), font=F_MONO_B)
        status_txt = "ACTIVE" if d["active"] else f"FAILED @ t={d['fail_step']*sim.dt:.0f}s"
        status_col = (52, 211, 153, 255) if d["active"] else (248, 113, 113, 255)
        sd.text((bx1 - (54 if d["active"] else 98), y + 10), status_txt, fill=status_col, font=F_MONO_B)

        px, py = d["pos"]
        vx, vy = d["vel"]
        sp = float(np.linalg.norm(d["vel"]))
        sd.text((bx0 + 12, y + 27), f"pose: ({px:5.1f}, {py:5.1f}) m   |v|={sp:4.2f} m/s", fill=(203, 213, 225, 255), font=F_MONO)
        sd.text((bx0 + 12, y + 42), f"cmd: ({vx:+4.2f}, {vy:+4.2f})   lidar_hits={lidar_hits_map[d['id']]:>2}/120", fill=(148, 163, 184, 255), font=F_MONO)
        y += card_h + 8

    # Bottom Zenoh bus footer & legend
    y = MAP_Y0 + MAP_PX - 66
    sd.line([(bx0, y), (bx1, y)], fill=(48, 62, 82, 255), width=1)
    y += 10
    sd.text((bx0, y), "ZENOH P2P BUS: swarm/drones/*/{state,coverage,map,fault}", fill=(125, 211, 252, 255), font=F_TINY)
    y += 16
    # Compact legend swatches
    sd.rectangle([bx0, y + 2, bx0 + 12, y + 10], fill=(209, 82, 77, 255))
    sd.text((bx0 + 17, y), "Wall (3.8m)", fill=(148, 163, 184, 255), font=F_TINY)
    sd.rectangle([bx0 + 82, y + 2, bx0 + 94, y + 10], fill=(133, 117, 102, 255))
    sd.text((bx0 + 99, y), "Rubble (2.4m)", fill=(148, 163, 184, 255), font=F_TINY)
    sd.rectangle([bx0 + 172, y + 2, bx0 + 184, y + 10], fill=(34, 197, 224, 130))
    sd.text((bx0 + 189, y), "Explored", fill=(148, 163, 184, 255), font=F_TINY)
    sd.ellipse([bx0 + 240, y + 3, bx0 + 246, y + 9], fill=(255, 255, 255, 240))
    sd.text((bx0 + 250, y), "LiDAR Hit", fill=(148, 163, 184, 255), font=F_TINY)

    # Bottom footer text
    sd.text((MAP_X0, CANVAS_H - 22), "Rendered directly from gazebo/worlds/disaster_zone.sdf (walls, yaw-rotated rubble, sun shadows, quadrotors, 120-ray gpu_lidar)", fill=(100, 116, 139, 255), font=F_TINY)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", default="gazebo/worlds/disaster_zone.sdf")
    ap.add_argument("--output", default="gazebo_2d_simulation.gif")
    ap.add_argument("--snapshot", default="gazebo_2d_snapshot.png")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--fail-step", type=int, default=45)
    ap.add_argument("--fail-id", type=int, default=2)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--stride", type=int, default=2, help="Render every Nth step to keep GIF compact")
    args = ap.parse_args()

    gw = parse_sdf_world(args.sdf)
    sim = SwarmSimMirror(gw, sensor_radius=6.0, dt=0.5)
    base_img, obs_layer = build_static_layers(gw)

    gy, gx = np.meshgrid(np.linspace(1, 99, 50), np.linspace(1, 99, 50), indexing="ij")
    voronoi_coarse = (gx.ravel(), gy.ravel())

    frames: List[Image.Image] = []
    snapshot_saved = False

    # Initial frame
    frames.append(render_frame(sim, gw, base_img, obs_layer, args.steps, args.target, voronoi_coarse))

    for step in range(1, args.steps + 1):
        if args.fail_step > 0 and step == args.fail_step:
            sim.inject_failure(args.fail_id)
        cov = sim.step()

        # Print step 1 parity check against Rust dry-run
        if step == 1:
            print("Step 1 parity check:")
            for d in sim.drones:
                print(
                    f"  {d['name']}: vel=({d['vel'][0]:.2f}, {d['vel'][1]:.2f}) "
                    f"pos=({d['pos'][0]:.1f}, {d['pos'][1]:.1f})"
                )

        if step % args.stride == 0 or step == args.fail_step or cov >= args.target or step == args.steps:
            im = render_frame(sim, gw, base_img, obs_layer, args.steps, args.target, voronoi_coarse)
            frames.append(im)
            if not snapshot_saved and step >= max(args.fail_step + 16, 62):
                im.save(args.snapshot)
                snapshot_saved = True
                print(f"Saved snapshot at step {step} -> {args.snapshot}")

        if cov >= args.target:
            print(f"Target coverage {cov * 100:.1f}% reached at step {step}")
            # Hold final frame briefly
            for _ in range(5):
                frames.append(frames[-1])
            break

    if not snapshot_saved and frames:
        frames[-1].save(args.snapshot)

    # Quantize frames with shared adaptive palette for crispness & compact size
    duration_ms = int(round(1000.0 / max(1, args.fps)))
    print(f"Encoding {len(frames)} frames ({CANVAS_W}x{CANVAS_H}) -> {args.output} ...")
    pal_frames = [f.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal_frames[0].save(
        args.output,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    sz_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Done! {args.output} ({sz_mb:.2f} MB), final coverage={sim.coverage_history[-1] * 100:.1f}% in {sim.step_count} steps.")


if __name__ == "__main__":
    main()

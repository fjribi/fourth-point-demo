"""
The Fourth Point: the three-dimensional shadow scene.

A point lamp, the seam on its reference sphere, and a flat pane. Each seam
point P is joined to the lamp L by a full line; its image is where that line
meets the plane of the pane. The pane is a transparent slice of projection
lines and its rectangle only crops the picture: its edge is never infinity.
Forward portions (the line meets the pane on its screen-facing side of the
lamp) are drawn solid, backward extensions (met behind the lamp) dashed; a
non-lamp point in the lamp's plane parallel to the pane has no finite image and
gets a bounded parallel ray with an arrow. The lamp itself needs a limit: S has
a finite limiting image on the cubic pane, and is at infinity on the sensor.

Pure figure construction: every coordinate comes from seam_math; app.py wires
these figures into the interface.

Author: F. Jribi
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

import seam_math as sm

# ---------------------------------------------------------------------------
# Conventions: a dark palette shared with app.py
# ---------------------------------------------------------------------------

BG = "#0e1117"          # chart background, as the dark app theme
TEXT = "#d5d9de"        # labels and ordinary marks
MUTED = "#9aa4ae"       # secondary text, screen outline
GRID = "#3b4250"        # axes and grid, low contrast
GHOST = "#c9d1d9"       # the reference sphere, at very low opacity
GOLD = "#f2c14e"        # the seam
RED = "#e4572e"         # the projected curve; its backward part dashed
BLUE = "#4fc3f7"        # cutting circle and trace, half-turn, P, Q, R
RAY = "#90caf9"         # rays from the lamp
LAMP = "#ffb300"        # the lamp, with a soft halo
SUM = "#f06292"         # P + Q
HALO = "rgba(14,17,23,0.88)"   # dark backing of labels
INK, SEAM, ACC = TEXT, GOLD, BLUE   # older names used by app.py
TAU = 2.0 * math.pi
MINUS = "\u2212"
PRIME = "\u2032"

NAME_TOL = 1e-9      # a computed point carries a mark name within this distance
SAME_TOL = 1e-7      # two computed points are drawn as one within this distance

ROLES = ("P", "Q", "R", "P + Q")
ROLE_STYLE = {
    "P": dict(color=BLUE, symbol="circle", size=11, line=BLUE),
    "Q": dict(color=BLUE, symbol="square", size=10, line=BLUE),
    "R": dict(color=BLUE, symbol="diamond-open", size=13, line=BLUE),
    "P + Q": dict(color=SUM, symbol="diamond", size=12, line=TEXT),
}
ROLE_LEGEND = {"P": "P", "Q": "Q", "R": "R (fourth crossing)", "P + Q": "P + Q"}

SETUP_ORDER = ("cubic", "centre", "sensor")
SETUP_LABELS = {
    "cubic": "Textbook cubic, lamp at S",
    "centre": "Centre lamp, quartic",
    "sensor": "Pinhole at S, upright image",
}
RAY_MODES = ("Off", "Selected", "Marks + samples")
PRESETS = ("free", "whole", "face", "lamp")

# One chart window per set-up, shared by the 3D pane and the 2D reference plot.
WINDOWS = {
    "centre": ((-4.0, 4.0), (-1.2, 1.2)),
    "cubic": ((-0.6, 10.4), (-32.0, 32.0)),
    "sensor": ((-2.3, 2.3), (-2.3, 2.3)),
}
DETAIL_PATCH = ((-0.6, 3.0), (-8.0, 8.0))   # the near-origin pane patch of the cubic

# Scene box and camera. Plotly places 3D camera vectors in normalised scene
# units. With the fixed equal ranges [-10, 10] and equal aspect ratios (s, s, s),
# the data point p sits at camera coordinates CAMERA_UNIT * s * p. The unit was
# measured in Chromium with the pinned bundle, by pixel overlap of seam points
# with their images seen from the lamp. The orthographic picture has
# CAMERA_UNIT * s * h / 2 pixels per data unit for a scene h pixels high,
# whatever the eye distance, so the zoom of a preset is s.
SCENE_RANGE = 10.0
CAMERA_UNIT = 0.05
INCLINE_DEG = 27.5          # the inclined views: elevation above the pane's plane
OFF_AXIS_DEG = 30.0         # ... and azimuth 30 degrees off the pane's long axis
BALL_FRACTION = 0.38        # Free: the ball's diameter as a fraction of the scene height
BALL_AT = {"landscape": (-0.32, 0.22), "portrait": (-0.2, 0.32)}   # its centre, -1..1
FILL = 1.0 / 1.1            # orthographic fits: a 10 percent margin
PERSPECTIVE_FILL = 0.92     # inclined (perspective) fits: about 8 percent margin
FIT_STEPS = 24              # centring steps of the Whole pane fit
PERSPECTIVE_SCALE = 2.0     # equal aspect ratio of the perspective presets (zoom is the eye)
FOVY_DEG = 45.0             # Plotly's fixed vertical field of view in perspective
DEFAULT_RATIO = 1.3         # width / height assumed on the server; the page uses its own
SCENE_HEIGHT = 620
LEGEND_MARGIN = 64          # pixels below the scene kept for the legend
LAMP_PRESET = True          # Eye at the lamp passed the pixel-overlap calibration

SPHERE_OPACITY = 0.05
SCREEN_FILL = 0.05
DISC_OPACITY = 0.12
RAY_EXTRA_T = (0.436, 1.221, 1.920, 2.706, 3.578, 5.847)   # six fixed seam samples
PARALLEL_LENGTH = 2.4       # length of a parallel ray towards a point at infinity

TICKS = {
    "centre": ((-4, -2, 0, 2, 4), (-1, 0, 1)),
    "cubic": ((0, 5, 10), (-30, -20, -10, 0, 10, 20, 30)),
    "sensor": ((-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2)),
}
SCREEN_NOTES = {
    "cubic": ("Backward extensions supply the lower half; turning the ball halfway about SO "
              "becomes reflection across Y = 0.",
              "The pane is a transparent slice of projection lines. Crossing the ball loses "
              "no images; the rectangle only crops the picture.",
              "Any parallel pane not through the lamp shows the same picture, scaled about "
              "the lamp; this one gives the textbook coordinates."),
    "centre": ("C is the lamp; O and S go to infinity, and T and 3T share one image.",),
    "sensor": ("An upright virtual screen in front of the pinhole S: S goes to infinity and "
               "O is its centre.",),
}
NOTE_PRIME = "A prime marks a projected point: P\u2032 is the image of P."
NOTE_DASHED = "Solid: forward projection; dashed: backward extension, met behind the lamp."
NOTE_FORWARD = ("Forward projections only: {names} and the backward extensions are hidden "
                "in 3D; the 2D plot keeps the complete picture.")
NOTE_LAMP_VIEW = ("From the lamp each visible seam point covers its own image; a backward "
                  "image has no visible partner. Click Eye at the lamp again to aim at a "
                  "changed selection.")
NOTE_OFF_VIEW = "Farther along the pane: {names}. Whole pane shows the full rectangle."
NOTE_OUTSIDE = "{names} lies outside this screen at {where}."
NOTE_INFINITE = "{names} is at infinity: its ray is parallel to the screen."
NOTE_INFINITE_MANY = "{names} are at infinity: their rays are parallel to the screen."
NOTE_NEAR = "{names} is finite but very far; its ray is omitted."
NOTE_LIMIT = ("S is the lamp: its image is the limit at (0, 0), where the tangent at S "
              "meets the screen.")
NOTE_S_INFINITE = "S is the pinhole itself; its image is at infinity along its tangent."
NOTE_LINE_AT_INFINITY = ("This cutting plane is parallel to the screen: its trace is the "
                         "line at infinity.")
NOTE_TRACE_MISSES = "The trace of the cutting plane misses this screen."
FACE_HELP = {
    "cubic": "Orthographic view along the pane's normal, with equal scales: the pane keeps its "
             "true shape, so X and Y, which have different unit lengths, do not reproduce the "
             "2D aspect.",
    "centre": "Orthographic view along the screen normal; the screen keeps its true shape.",
    "sensor": "Orthographic view along the screen normal; the screen keeps its true shape.",
}
WHOLE_HELP = "The same inclined view, drawn back to show the whole pane, the ball and the lamp."
FREE_HELP = ("An inclined view framed on the construction: the ball, the lamp and the "
             "images near the origin. The far end of the pane may leave the frame.")

OFFSETS = ((28, -30), (34, -22), (32, 24), (28, 32), (-28, 32), (-34, 22), (-32, -24),
           (-28, -32))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _num(value: float, digits: int = 2) -> str:
    if abs(value) < 0.5 * 10.0 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}".replace("-", MINUS)


def _pair(xy, digits: int = 2) -> str:
    return f"({_num(float(xy[0]), digits)}, {_num(float(xy[1]), digits)})"


def _join(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def param_of(xyz) -> float:
    """Seam parameter of a seam point: cos t = x and sin t = y (1 + x^2)^(1/2)."""
    x, y = float(xyz[0]), float(xyz[1])
    return math.atan2(y * math.sqrt(1.0 + x * x), x) % TAU


def shadow_name(roles: list[str]) -> str:
    """Name of an image: P becomes P', a sum (P + Q)'."""
    return " = ".join(f"({r}){PRIME}" if " " in r else f"{r}{PRIME}" for r in roles)


def _crop_corners(setup: str, rect=None) -> np.ndarray:
    (c0, c1), (d0, d1) = WINDOWS[setup] if rect is None else rect
    chart = np.array([[c0, d0], [c1, d0], [c1, d1], [c0, d1]], dtype=float)
    return sm.chart_to_world(chart, setup)


def screen_centre(setup: str) -> np.ndarray:
    """Physical centre M of the pane: the embedded midpoint of its chart window."""
    (c0, c1), (d0, d1) = WINDOWS[setup]
    return sm.chart_to_world(np.array([(c0 + c1) / 2, (d0 + d1) / 2]), setup)


def _inside(xy, rect) -> bool:
    (x0, x1), (y0, y1) = rect
    return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)


def clip_to_box(a, b, half: float = SCENE_RANGE):
    """Part of the segment a-b inside the cube [-half, half]^3, or None."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    lo, hi = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-300:
            if not -half <= a[k] <= half:
                return None
            continue
        t0, t1 = (-half - a[k]) / d[k], (half - a[k]) / d[k]
        lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
        if lo > hi:
            return None
    return a + lo * d, a + hi * d


def _arrowhead(tip, direction, across, size: float) -> np.ndarray:
    """Two short strokes of an arrowhead at `tip`, in the plane of direction and across."""
    u, w = _unit(direction), _unit(across)
    back = tip - size * u
    nan = np.full(3, np.nan)
    return np.vstack([back + 0.55 * size * w, tip, back - 0.55 * size * w, nan])


def _perpendicular(u, preferred) -> np.ndarray:
    w = np.cross(u, preferred)
    if np.linalg.norm(w) < 1e-9:
        w = np.cross(u, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(w) < 1e-9:
        w = np.cross(u, np.array([1.0, 0.0, 0.0]))
    return _unit(w)


def _line(pts, color, width, name, dash="solid", legend=False, opacity=1.0,
          group=None, hover=None) -> go.Scatter3d:
    pts = np.asarray(pts, dtype=np.float32)   # drawing precision only
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines", connectgaps=False,
        line=dict(color=color, width=width, dash=dash), opacity=opacity, name=name,
        showlegend=legend, legendgroup=group or name,
        hoverinfo="skip" if hover is None else "text",
        hovertext=None if hover is None else [hover] * len(pts))


def _segments(pairs) -> np.ndarray:
    """Join segments into one polyline with NaN breaks."""
    rows = []
    nan = np.full(3, np.nan)
    for a, b in pairs:
        rows.extend([np.asarray(a, float), np.asarray(b, float), nan])
    return np.array(rows) if rows else np.empty((0, 3))


# ---------------------------------------------------------------------------
# The ball's surfaces: the seam is the base curve of the pencil of quadrics spanned
# by the sphere and the saddle, so any two of these four meet exactly in it.
# With u = (x + y)/sqrt(2), v = (x - y)/sqrt(2):
#   cylinder 1: u^2 + (z - 1)^2 / 2 = 1, i.e. (x + y)^2 + (z - 1)^2 = 2,
#   cylinder 2: v^2 + (z + 1)^2 / 2 = 1, i.e. (x - y)^2 + (z + 1)^2 = 2,
#   cylinder 1 + cylinder 2 = sphere,      cylinder 1 - cylinder 2 = 2 (xy - z).
# ---------------------------------------------------------------------------

SURFACES = ("sphere", "saddle", "cylinder1", "cylinder2")
SURFACE_STYLE = {
    "sphere": dict(color=GHOST, opacity=0.06, name="Sphere x\u00b2 + y\u00b2 + z\u00b2 = 1"),
    "saddle": dict(color="#8fa8c8", opacity=0.2, name="Saddle z = xy"),
    "cylinder1": dict(color="#2ec4b6", opacity=0.2,
                      name="Cylinder 1: (x + y)\u00b2 + (z \u2212 1)\u00b2 = 2"),
    "cylinder2": dict(color="#b388ff", opacity=0.2,
                      name="Cylinder 2: (x \u2212 y)\u00b2 + (z + 1)\u00b2 = 2"),
}
SURFACE_REACH = 1.3     # half length of the cylinders and radius of the saddle's disc
SURFACE_TOP = 1.3       # the cylinders are cut at |z| <= SURFACE_TOP to stay in the scene
NOTE_SURFACES = ("Both cylinders are elliptic, with cross-section semi-axes 1 and \u221a2 and "
                 "centre lines one radius above (cylinder 1) and below (cylinder 2) the ball's "
                 "centre; only the part near the ball is drawn. Any two of these surfaces meet "
                 "exactly in the seam.")


def quadric(name: str, points) -> np.ndarray:
    """Value of a surface's equation (zero on the surface) at points (..., 3)."""
    p = np.asarray(points, float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u, v = (x + y) / math.sqrt(2.0), (x - y) / math.sqrt(2.0)
    if name == "sphere":
        return x * x + y * y + z * z - 1.0
    if name == "saddle":
        return z - x * y
    if name == "cylinder1":
        return u * u + (z - 1.0) ** 2 / 2.0 - 1.0
    if name == "cylinder2":
        return v * v + (z + 1.0) ** 2 / 2.0 - 1.0
    raise ValueError(f"Unknown surface {name!r}.")


def quadric_mesh(name: str, n: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid (X, Y, Z) of a surface, kept inside the ball's scene."""
    if name == "sphere":
        return tuple(np.asarray(a, float) for a in sm.sphere_mesh(64, 32))
    if name == "saddle":
        r, th = np.meshgrid(np.linspace(0.0, SURFACE_REACH, n // 2), np.linspace(0.0, TAU, n))
        x, y = r * np.cos(th), r * np.sin(th)
        return x, y, np.clip(x * y, -1.1, 1.1)      # |xy| <= 0.845 on this disc
    if name not in ("cylinder1", "cylinder2"):
        raise ValueError(f"Unknown surface {name!r}.")
    # The arc of the ellipse with |z| <= SURFACE_TOP: z = c + sqrt(2) sin(phi), c = +-1.
    c = 1.0 if name == "cylinder1" else -1.0
    a = math.asin((SURFACE_TOP - 1.0) / math.sqrt(2.0))
    lo, hi = (math.pi - a, TAU + a) if c > 0 else (-a, math.pi + a)
    phi, axis = np.meshgrid(np.linspace(lo, hi, n),
                            np.linspace(-SURFACE_REACH, SURFACE_REACH, n // 2))
    across, z = np.cos(phi), c + math.sqrt(2.0) * np.sin(phi)
    u, v = (across, axis) if name == "cylinder1" else (axis, across)
    return (u + v) / math.sqrt(2.0), (u - v) / math.sqrt(2.0), z


def surface_trace(name: str) -> go.Surface:
    style = SURFACE_STYLE[name]
    X, Y, Z = (np.asarray(a, dtype=np.float32) for a in quadric_mesh(name))
    return go.Surface(x=X, y=Y, z=Z, opacity=style["opacity"], showscale=False,
                      colorscale=[[0.0, style["color"]], [1.0, style["color"]]],
                      hoverinfo="skip", name=style["name"], showlegend=name != "sphere",
                      lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, fresnel=0.0))


# ---------------------------------------------------------------------------
# Cameras: actions that supply a camera once, keyed by set-up
# ---------------------------------------------------------------------------


def _xyz(v) -> dict:
    return dict(zip("xyz", (float(c) for c in v)))


def _roll(direction, up_hint, points, discs=(), aim=None) -> dict:
    """An orthographic view along `direction` (from the target towards the eye).

    Returns the eye, target and up in data units and the half extents of the
    projected objects: `points`, plus spheres of radius 1 at `discs` (a ball
    projects to a disc). With `aim` the frame is centred on it, otherwise on
    the projected bounds.
    """
    v = _unit(direction)
    up = np.asarray(up_hint, float)
    up = _unit(up - (up @ v) * v)
    right = np.cross(-v, up)
    pts = np.asarray(points, float).reshape(-1, 3)
    r, u = pts @ right, pts @ up
    lo_r, hi_r, lo_u, hi_u = r.min(), r.max(), u.min(), u.max()
    for c in discs:
        c = np.asarray(c, float)
        lo_r, hi_r = min(lo_r, c @ right - 1), max(hi_r, c @ right + 1)
        lo_u, hi_u = min(lo_u, c @ up - 1), max(hi_u, c @ up + 1)
    depth_ref = float(np.mean(pts @ v))
    if aim is None:
        mid_r, mid_u = (lo_r + hi_r) / 2, (lo_u + hi_u) / 2
        target = mid_r * right + mid_u * up + depth_ref * v
        half_r, half_u = (hi_r - lo_r) / 2, (hi_u - lo_u) / 2
    else:
        target = np.asarray(aim, float)
        ar, au = target @ right, target @ up
        half_r = max(hi_r - ar, ar - lo_r)
        half_u = max(hi_u - au, au - lo_u)
    reach = max(float(np.max(np.abs((pts - target) @ v))), 1.0)
    eye = target + (reach + 2.0 * SCENE_RANGE) * v
    return {"eye": [float(c) for c in eye], "target": [float(c) for c in target],
            "up": [float(c) for c in up], "half_up": float(half_u), "half_right": float(half_r)}


def zoom_for(roll: dict, ratio: float) -> float:
    """Equal aspect ratio s that fits a roll's objects in a viewport of width / height `ratio`.

    The orthographic scale is CAMERA_UNIT * s * h / 2 pixels per unit for a scene h
    pixels high, so half extents e fill FILL of the viewport when
    s = FILL / (CAMERA_UNIT * e), horizontally with e divided by the ratio.
    """
    return float(FILL / CAMERA_UNIT * min(1.0 / roll["half_up"], ratio / roll["half_right"]))


def _ortho(rolls: dict, ratio: float) -> dict:
    roll = rolls["landscape" if ratio >= 1 else "portrait"]
    scale = zoom_for(roll, ratio)
    k = CAMERA_UNIT * scale
    return {
        "camera": {"eye": _xyz(k * np.asarray(roll["eye"])),
                   "center": _xyz(k * np.asarray(roll["target"])),
                   "up": _xyz(roll["up"]), "projection": {"type": "orthographic"}},
        "aspectratio": {"x": scale, "y": scale, "z": scale},
        # The page applies the same preset at its own width / height.
        "spec": {"unit": CAMERA_UNIT, "fill": FILL, "rolls": rolls},
    }


def _axes(setup: str) -> tuple[np.ndarray, np.ndarray]:
    """The pane's long and short in-plane axes (physical lengths of the chart window)."""
    f = sm.screen_frame(setup)
    (c0, c1), (d0, d1) = WINDOWS[setup]
    width, height = (c1 - c0) / f["A"][0, 0], (d1 - d0) / f["A"][1, 1]
    return (f["e2"], f["e1"]) if height >= width else (f["e1"], f["e2"])


def _inclined(setup: str) -> tuple[np.ndarray, dict]:
    """Outward eye direction of the inclined views and their up vectors per roll.

    The eye is on the lamp's side, INCLINE_DEG above the pane's plane, at the negative
    end of the long axis and OFF_AXIS_DEG off it towards the positive short axis, so
    the long axis recedes diagonally: on the cubic its far end is positive Y, where
    Q' lies, and the backward branch is near. Landscape views
    take the pane's normal (lamp side) as up, so the pane lies like a floor (seen
    straight across the long axis this is the projection of -e1 on the cubic).
    Portrait views take the long axis as up.
    """
    f = sm.screen_frame(setup)
    long_axis, short_axis = _axes(setup)
    el, az = math.radians(INCLINE_DEG), math.radians(OFF_AXIS_DEG)
    in_plane = -math.cos(az) * long_axis + math.sin(az) * short_axis
    direction = _unit(math.cos(el) * in_plane + math.sin(el) * (-f["normal"]))
    ups = {"landscape": -f["normal"], "portrait": long_axis}
    return direction, ups


def sphere_points(n_lat: int = 13, n_lon: int = 24) -> np.ndarray:
    """Points of the unit sphere; a perspective fit keeps all of them in view."""
    lat = np.linspace(-math.pi / 2, math.pi / 2, n_lat)
    lon = np.linspace(0.0, TAU, n_lon, endpoint=False)
    a, b = np.meshgrid(lon, lat)
    return np.c_[(np.cos(b) * np.cos(a)).ravel(), (np.cos(b) * np.sin(a)).ravel(),
                 np.sin(b).ravel()]


def fit_perspective(roll: dict, ratio: float, fill: float = PERSPECTIVE_FILL) -> dict:
    """Eye and target of a perspective view that shows every point of `roll`.

    For a fixed direction the eye distance D is the smallest that keeps each point
    within `fill` of Plotly's 45-degree vertical field (wider by `ratio`
    horizontally); the target is then moved to centre the projected bounds,
    FIT_STEPS times. app.py runs the same steps on the page at its own width / height.
    """
    v, up = np.asarray(roll["dir"], float), np.asarray(roll["up"], float)
    right = np.cross(-v, up)
    pts = np.asarray(roll["points"], float)
    tan_v = math.tan(math.radians(FOVY_DEG) / 2) * fill
    tan_h = tan_v * ratio
    target = np.asarray(roll["target"], float)

    def distance(t: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - t
        x, y, z = rel @ right, rel @ up, rel @ v
        return float(np.max(np.maximum(z + np.abs(x) / tan_h, z + np.abs(y) / tan_v))), x, y, z

    for _ in range(FIT_STEPS):
        D, x, y, z = distance(target)
        px, py = x / (D - z), y / (D - z)
        target = target + right * (px.max() + px.min()) / 2 * D + up * (py.max() + py.min()) / 2 * D
    D, _, _, _ = distance(target)
    return {"eye": target + D * v, "target": target, "up": up}


def frame_construction(roll: dict, ratio: float, at=None) -> dict:
    """Eye and target of the Free view: the unit ball at BALL_FRACTION of the height.

    The eye looks along the roll's direction from the distance at which the ball's
    diameter is BALL_FRACTION of Plotly's 45-degree vertical field, shifted sideways
    so that the ball's centre appears at `at` (x, y in -1..1). app.py runs the same
    steps on the page at its own width / height.
    """
    v, up = np.asarray(roll["dir"], float), np.asarray(roll["up"], float)
    right = np.cross(-v, up)
    tan_v = math.tan(math.radians(FOVY_DEG) / 2)
    bx, by = roll["at"] if at is None else at
    dist = 1.0 / (BALL_FRACTION * tan_v)
    eye = dist * v - bx * dist * tan_v * ratio * right - by * dist * tan_v * up
    return {"eye": eye, "target": eye - dist * v, "up": up}


def _perspective(rolls: dict, ratio: float, frame: str) -> dict:
    kind = "landscape" if ratio >= 1 else "portrait"
    fit = (frame_construction(rolls[kind], ratio) if frame == "construction"
           else fit_perspective(rolls[kind], ratio))
    s = PERSPECTIVE_SCALE
    k = CAMERA_UNIT * s
    return {
        "camera": {"eye": _xyz(k * fit["eye"]), "center": _xyz(k * fit["target"]),
                   "up": _xyz(fit["up"]), "projection": {"type": "perspective"}},
        "aspectratio": {"x": s, "y": s, "z": s},
        # The page frames the same rolls at its own width / height.
        "spec": {"kind": "perspective", "frame": frame, "unit": CAMERA_UNIT, "scale": s,
                 "fill": PERSPECTIVE_FILL, "fovy": FOVY_DEG, "ball": BALL_FRACTION,
                 "steps": FIT_STEPS,
                 "rolls": rolls},
    }


def _inclined_rolls(setup: str, points: np.ndarray | None = None) -> dict:
    direction, ups = _inclined(setup)
    rolls = {}
    for kind, hint in ups.items():
        up = _unit(hint - (hint @ direction) * direction)
        roll = {"dir": [float(c) for c in direction], "up": [float(c) for c in up],
                "at": list(BALL_AT[kind])}
        if points is not None:
            pts = np.asarray(points, float)
            roll["target"] = [float(c) for c in np.mean(pts, axis=0)]
            roll["points"] = [[round(float(c), 6) for c in p] for p in pts]
        rolls[kind] = roll
    return rolls


def lamp_aim(setup: str, points: list[dict] | None = None) -> np.ndarray:
    """Where Eye at the lamp looks: the mean direction of the forward selected points.

    Plotly's perspective view is fixed at 45 degrees, so the camera at the lamp is
    turned towards what it can overlap. Without such points it looks at T's image on
    the cubic pane (T is its own image) or at the centre of the other screens.
    """
    f = sm.screen_frame(setup)
    lamp = f["lamp"]
    dirs = [_unit(e["xyz"] - lamp) for e in (points or [])
            if e["roles"] and e["forward"] and not e["lamp"]]
    if dirs:
        mean = np.sum(dirs, axis=0)
        if np.linalg.norm(mean) > 1e-9:
            return lamp + _unit(mean)
    return np.array([1.0, 0.0, 0.0]) if setup == "cubic" else screen_centre(setup)


def preset_camera(setup: str, preset: str, points: list[dict] | None = None,
                  ratio: float = DEFAULT_RATIO) -> dict:
    """Camera of a preset ('free', 'whole', 'face' or 'lamp') and its equal aspect ratio.

    Free (framed on the construction) and Whole pane are inclined perspective views,
    Face the screen is flat and orthographic. These carry a `spec` with both rolls so
    that the page can fit them to its own width / height; `points` (from
    scene_points) aim the lamp view.
    """
    f = sm.screen_frame(setup)
    M = screen_centre(setup)
    pane = np.vstack([_crop_corners(setup), f["lamp"][None]])
    if preset == "face":
        side = np.cross(f["e1"], f["e2"])
        roll = _roll(side, f["e2"], pane, discs=[np.zeros(3)], aim=M)
        return _ortho({"landscape": roll, "portrait": roll}, ratio)
    if preset == "free":
        return _perspective(_inclined_rolls(setup), ratio, "construction")
    if preset == "whole":
        return _perspective(_inclined_rolls(setup, np.vstack([pane, sphere_points()])), ratio,
                            "whole")
    if preset == "lamp":
        if not LAMP_PRESET:
            raise ValueError("The lamp preset is not available.")
        scale = preset_camera(setup, "face")["aspectratio"]["x"]
        k = CAMERA_UNIT * scale
        aim = lamp_aim(setup, points)
        up = f["e2"] if abs(_unit(aim - f["lamp"]) @ f["e2"]) < 0.98 else f["e1"]
        return {"camera": {"eye": _xyz(k * f["lamp"]), "center": _xyz(k * aim),
                           "up": _xyz(up), "projection": {"type": "perspective"}},
                "aspectratio": {"x": scale, "y": scale, "z": scale}, "spec": None}
    raise ValueError(f"Unknown camera preset {preset!r}.")


# ---------------------------------------------------------------------------
# The points to draw: marks merged with the role points, and their images
# ---------------------------------------------------------------------------


def _mark_t(xyz, marks: list[dict]) -> tuple[float, str | None]:
    v = np.asarray(xyz, dtype=float)
    for m in marks:
        if np.linalg.norm(v - np.asarray(m["xyz"])) <= NAME_TOL:
            return float(m["t"]), m["name"]
    return param_of(v), None


def scene_points(setup: str, marks: list[dict], sel: dict, geo: dict) -> list[dict]:
    """Marks and role points, merged, each with its seam parameter and image status."""
    roles = [("P", sel["tP"], sel["P"]), ("Q", sel["tQ"], sel["Q"])]
    if setup != "centre" and geo.get("error") is None and geo.get("R") is not None:
        for role, key in (("R", "R"), ("P + Q", "sum")):
            t, _ = _mark_t(geo[key], marks)
            roles.append((role, t, geo[key]))
    entries = [{"xyz": np.asarray(m["xyz"], float), "t": float(m["t"]), "name": m["name"],
                "roles": []} for m in marks]
    for role, t, xyz in roles:
        v = np.asarray(xyz, dtype=float)
        target = None
        for e in entries:
            tol = NAME_TOL if e["name"] is not None else SAME_TOL
            if np.linalg.norm(e["xyz"] - v) <= tol:
                target = e
                break
        if target is None:
            entries.append({"xyz": v, "t": float(t) % TAU, "name": None, "roles": [role]})
        else:
            target["roles"].append(role)
    shadow = sm.screen_shadow(np.array([e["t"] for e in entries]), setup)
    frame = sm.screen_frame(setup)
    for i, e in enumerate(entries):
        e.update(H=shadow["H"][i], chart=shadow["chart"][i], d=float(shadow["d"][i]),
                 finite=bool(shadow["finite"][i]), forward=bool(shadow["forward"][i]),
                 backward=bool(shadow["backward"][i]), limit=bool(shadow["limit"][i]),
                 pole=bool(shadow["pole"][i]),
                 lamp=bool(np.linalg.norm(e["xyz"] - frame["lamp"]) <= NAME_TOL),
                 inside=bool(shadow["finite"][i]) and _inside(shadow["chart"][i],
                                                              WINDOWS[setup]))
    return entries


def _hits_note(entry: dict, hits: list[tuple]) -> str:
    for xyz, m in hits:
        if np.linalg.norm(entry["xyz"] - np.asarray(xyz)) <= SAME_TOL and m > 1:
            return f", crossing \u00d7{m}"
    return ""


# ---------------------------------------------------------------------------
# Scene parts
# ---------------------------------------------------------------------------


def _sphere_trace() -> go.Surface:
    X, Y, Z = (np.asarray(a, dtype=np.float32) for a in sm.sphere_mesh(64, 32))
    return go.Surface(x=X, y=Y, z=Z, opacity=SPHERE_OPACITY,
                      colorscale=[[0.0, GHOST], [1.0, GHOST]], showscale=False,
                      hoverinfo="skip", name="Sphere", showlegend=False,
                      lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, fresnel=0.0))


def _screen_traces(setup: str, fill: bool) -> list:
    f = sm.screen_frame(setup)
    corners = _crop_corners(setup)
    label = f"Screen {f['screen_label']}"
    traces = [_line(np.vstack([corners, corners[:1]]), MUTED, 2.5, label, legend=True,
                    group="screen", opacity=0.8)]
    if fill:
        traces.append(go.Mesh3d(
            x=corners[:, 0], y=corners[:, 1], z=corners[:, 2], i=[0, 0], j=[1, 2], k=[2, 3],
            color=MUTED, opacity=SCREEN_FILL, hoverinfo="skip", name="Screen fill",
            showlegend=False, legendgroup="screen", flatshading=True,
            lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, fresnel=0.0)))
    # The two chart axes inside the crop, sparse ticks and their values. A tick has
    # the same physical length on both axes; chart units differ on the cubic screen.
    (c0, c1), (d0, d1) = WINDOWS[setup]
    xt, yt = TICKS[setup]
    sx, sy = f["A"][0, 0], f["A"][1, 1]          # chart units per unit of length
    tick = 0.025 * min((c1 - c0) / sx, (d1 - d0) / sy)
    y0 = 0.0 if d0 <= 0 <= d1 else d0            # where the horizontal axis runs
    x0 = 0.0 if c0 <= 0 <= c1 else c0            # where the vertical axis runs

    def at(u: float, v: float) -> np.ndarray:
        return sm.chart_to_world(np.array([u, v], dtype=float), setup)

    axes = [(at(c0, y0), at(c1, y0)), (at(x0, d0), at(x0, d1))]
    ticks, text_at, text = [], [], []
    for v in xt:
        ticks.append((at(v, y0 - tick * sy), at(v, y0 + tick * sy)))
        if v != 0:
            text_at.append(at(v, y0 - 3.5 * tick * sy))
            text.append(_num(v, 0))
    for v in yt:
        ticks.append((at(x0 - tick * sx, v), at(x0 + tick * sx, v)))
        if v != 0:
            text_at.append(at(x0 - 4 * tick * sx, v))
            text.append(_num(v, 0))
    text_at += [at(c1 - 2 * tick * sx, y0 + 3 * tick * sy),
                at(x0 + 3 * tick * sx, d1 - 3 * tick * sy)]
    text += list(f["chart_names"])
    traces.append(_line(_segments(axes), MUTED, 1.5, "Screen axes", group="screen",
                        opacity=0.9))
    traces.append(_line(_segments(ticks), MUTED, 2.0, "Screen ticks", group="screen"))
    pos = np.array(text_at, dtype=float)
    traces.append(go.Scatter3d(
        x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="text", text=text,
        textfont=dict(color=MUTED, size=10), hoverinfo="skip", showlegend=False,
        name="Screen coordinates", legendgroup="screen"))
    return traces


def _curve_parameters(extra: tuple[float, ...], n: int = 4096) -> np.ndarray:
    t = np.concatenate([np.linspace(0.0, TAU, n, endpoint=False), sm.marks().t,
                        np.mod(np.asarray(extra, dtype=float), TAU), [TAU]])
    return np.unique(t)


def shadow_pieces(setup: str, extra: tuple[float, ...]) -> dict[str, list[np.ndarray]]:
    """World polylines of the projected curve on the pane, split by the sign of d.

    'forward' holds d > 0 and 'backward' d < 0; both include S's limit on the cubic
    pane, so the two styles meet there without a gap. Poles break both.
    """
    t = _curve_parameters(extra)
    sh = sm.screen_shadow(t, setup)
    out = {}
    for kind in ("forward", "backward"):
        chart = np.array(sh["chart"], dtype=float)
        chart[~(sh[kind] | sh["limit"])] = np.nan
        out[kind] = [sm.chart_to_world(piece, setup)
                     for piece in sm.clip_polyline(chart, WINDOWS[setup])]
    return out


def _continuation_arrows(setup: str, pieces: list[np.ndarray]) -> np.ndarray:
    """Small arrows where a branch of the curve leaves the pane (not at infinity)."""
    f = sm.screen_frame(setup)
    (c0, c1), (d0, d1) = WINDOWS[setup]
    tol_x, tol_y = 1e-9 * max(1, c1 - c0), 1e-9 * max(1, d1 - d0)
    size = 0.06 * min((c1 - c0) / f["A"][0, 0], (d1 - d0) / f["A"][1, 1])
    rows = []
    for piece in pieces:
        if len(piece) < 2:
            continue
        chart = sm.world_to_chart(piece, setup)
        for end, before in ((-1, -2), (0, 1)):
            x, y = chart[end]
            on_edge = (abs(x - c0) <= tol_x or abs(x - c1) <= tol_x
                       or abs(y - d0) <= tol_y or abs(y - d1) <= tol_y)
            if not on_edge:
                continue
            k = before
            step = 1 if before > end else -1
            while 0 <= k + step < len(piece) and np.linalg.norm(piece[k] - piece[end]) < 1e-6:
                k += step
            direction = piece[end] - piece[k]
            if np.linalg.norm(direction) < 1e-12:
                continue
            rows.append(_arrowhead(piece[end], direction,
                                   np.cross(f["normal"], direction), size))
    return np.vstack(rows) if rows else np.empty((0, 3))


def _disc(centre, normal, radius: float, n: int = 72) -> tuple[np.ndarray, np.ndarray]:
    u = _perpendicular(normal, np.array([0.0, 0.0, 1.0]))
    v = np.cross(normal, u)
    a = np.linspace(0.0, TAU, n, endpoint=False)
    rim = centre + radius * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    return rim, np.vstack([centre[None], rim])


def _lamp_plane_traces(setup: str) -> tuple[list, list[dict]]:
    f = sm.screen_frame(setup)
    rim, verts = _disc(f["lamp"], f["normal"], sm.LAMP_PLANE_RADIUS)
    n = len(rim)
    traces = [
        go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=[0] * n,
                  j=list(range(1, n + 1)), k=[(m % n) + 1 for m in range(1, n + 1)],
                  color=LAMP, opacity=DISC_OPACITY, hoverinfo="skip", name="Lamp's plane",
                  showlegend=True, legendgroup="lamp-plane", flatshading=True,
                  lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, fresnel=0.0)),
        _line(np.vstack([rim, rim[:1]]), LAMP, 1.5, "Lamp's plane rim", group="lamp-plane",
              opacity=0.6),
    ]
    contacts = sm.lamp_plane_contacts(setup)
    pts = np.asarray(sm.seam(np.array([c["t"] for c in contacts], dtype=float)), float)
    hover = [f"{c['name']}: contact of order {c['multiplicity']}"
             + (" (the lamp)" if c["is_lamp"] else "") for c in contacts]
    traces.append(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name="Lamp's plane contacts",
        legendgroup="lamp-plane", showlegend=False, hoverinfo="text", hovertext=hover,
        marker=dict(symbol="circle-open", size=13, color=LAMP, line=dict(width=3, color=LAMP))))
    labels = []
    for c, p in zip(contacts, pts):
        text = f"{c['name']} \u00d7{c['multiplicity']}" + (" (lamp)" if c["is_lamp"] else "")
        labels.append({"xyz": p, "text": f"lamp's plane: {text}", "ax": -46, "ay": -34})
    return traces, labels


def _role_color(roles: list[str]) -> str:
    return ROLE_STYLE[roles[0]]["color"] if roles else MUTED


def _ray_geometry(entry: dict, lamp: np.ndarray, normal: np.ndarray):
    """(solid, dashed, parallel arrow) segments of one lamp-to-point line, or None parts."""
    P, H = entry["xyz"], entry["H"]
    solid, dashed, arrow = [], [], None
    if entry["pole"]:
        u = _unit(P - lamp)
        end = P + PARALLEL_LENGTH * u
        solid.append((lamp, end))
        arrow = (end, u, _perpendicular(u, normal))
        return solid, dashed, arrow
    if entry["forward"]:
        solid.append((lamp, P))
        if entry["d"] > 0 and np.linalg.norm(H - lamp) > np.linalg.norm(P - lamp):
            solid.append((P, H))
    elif entry["backward"]:
        solid.append((lamp, P))
        dashed.append((lamp, H))
    return solid, dashed, arrow


def _clip_all(pairs) -> list:
    out = []
    for a, b in pairs:
        seg = clip_to_box(a, b)
        if seg is not None and np.linalg.norm(seg[1] - seg[0]) > 1e-9:
            out.append(seg)
    return out


def _dedupe(pairs) -> list:
    seen, out = set(), []
    for a, b in pairs:
        key = tuple(sorted((tuple(np.round(a, 7)), tuple(np.round(b, 7)))))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _arrow_rows(arrows: list) -> np.ndarray:
    rows = []
    for tip, u, w in arrows:
        if np.max(np.abs(tip)) <= SCENE_RANGE:
            rows.append(_arrowhead(tip, u, w, 0.22))
    return np.vstack(rows) if rows else np.empty((0, 3))


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

DEFAULT_OPTIONS = dict(rays="Selected", lamp_plane=False, screen_fill=True, cutting_plane=True,
                       half_turn=True, forward_only=False, labels=True, lamp_view=False,
                       construction=False)


def build_scene(setup: str, marks: list[dict], sel: dict, geo: dict, cen: dict,
                options: dict, camera: dict, revision: str,
                height: int = SCENE_HEIGHT) -> tuple[go.Figure, list[str]]:
    """The 3D scene of one set-up and its short notes, for the given display options."""
    opts = dict(DEFAULT_OPTIONS, **options)
    f = sm.screen_frame(setup)
    lamp, normal = f["lamp"], f["normal"]
    notes: list[str] = list(SCREEN_NOTES[setup]) + [NOTE_PRIME]
    complete = not opts["forward_only"]
    fig = go.Figure()
    annotations: list[dict] = []
    s_based = setup != "centre"
    geo_ok = s_based and geo.get("error") is None and geo.get("R") is not None
    cen_ok = (not s_based) and cen.get("error") is None

    if not opts["lamp_view"]:
        fig.add_trace(_sphere_trace())
    loop_t = np.linspace(0.0, TAU, 2049)
    fig.add_trace(_line(sm.seam(loop_t), GOLD, 6, "Seam", legend=True))
    for trace in _screen_traces(setup, opts["screen_fill"]):
        fig.add_trace(trace)

    # The projected curve on the pane: forward solid, backward dashed (unless hidden).
    extra = [sel["tP"], sel["tQ"]]
    hits: list[tuple] = []
    if geo_ok:
        extra += list(geo.get("hit_t", [])) + [param_of(geo["sum"])]
        hits = list(zip(geo.get("hit_xyz", []), geo.get("hit_m", [])))
    if cen_ok:
        extra += list(cen.get("hit_t", []))
    extra = tuple(sorted(set(round(float(t) % TAU, 15) for t in extra)))
    pieces = shadow_pieces(setup, extra)
    drawn = pieces["forward"] + (pieces["backward"] if complete else [])
    for i, piece in enumerate(pieces["forward"]):
        fig.add_trace(_line(piece, RED, 3.4, "Projected curve, forward", legend=(i == 0),
                            group="curve-forward"))
    if complete:
        for i, piece in enumerate(pieces["backward"]):
            fig.add_trace(_line(piece, RED, 3.4, "Projected curve, backward", dash="dash",
                                legend=(i == 0), group="curve-backward"))
    arrows = _continuation_arrows(setup, drawn)
    if len(arrows):
        fig.add_trace(_line(arrows, RED, 3.4, "Curve continues off the pane",
                            group="curve-forward"))
    if complete and pieces["backward"] and setup != "cubic":
        notes.append(NOTE_DASHED)

    points = scene_points(setup, marks, sel, geo)
    role_entries = [e for e in points if e["roles"]]

    # Lamp's plane.
    if opts["lamp_plane"]:
        traces, labels = _lamp_plane_traces(setup)
        for trace in traces:
            fig.add_trace(trace)
        annotations.extend(labels)
        contacts = [f"{c['name']} (order {c['multiplicity']}"
                    + (", the lamp" if c["is_lamp"] else "") + ")"
                    for c in sm.lamp_plane_contacts(setup)]
        notes.append("Lamp's plane contacts: " + "; ".join(contacts) + ".")

    # Cutting plane: its circle on the ball and its trace on the screen.
    plane = None
    if geo_ok:
        plane = (np.asarray(geo["normal"], float), float(geo["offset"]))
    elif cen_ok:
        plane = (np.asarray(cen["normal"], float), float(cen["offset"]))
    if opts["cutting_plane"] and plane is not None:
        circle = np.asarray(sm.section_circle(plane, 256), float)
        fig.add_trace(_line(np.vstack([circle, circle[:1]]), BLUE, 4, "Cutting plane",
                            legend=True, group="cut"))
        trace = sm.screen_trace(plane[0], plane[1], setup, rect=WINDOWS[setup])
        if trace["parallel"]:
            notes.append(NOTE_LINE_AT_INFINITY)
        elif trace["segment"] is None:
            notes.append(NOTE_TRACE_MISSES)
        else:
            fig.add_trace(_line(trace["segment"], BLUE, 4, "Cutting plane trace", group="cut"))
        if opts["rays"] == "Off":
            gens = []
            candidates = role_entries if s_based else _centre_crossings(cen, setup)
            for e in candidates:
                if e["lamp"] or e["limit"] or not (e["forward"] or e["backward"]):
                    continue
                if not complete and e["backward"]:
                    continue
                if any(np.linalg.norm(e["H"] - g["H"]) < SAME_TOL for g in gens):
                    continue
                gens.append(e)
                if len(gens) == 2:
                    break
            solid, dashed = [], []
            for e in gens:
                s_, d_, _ = _ray_geometry(e, lamp, normal)
                solid += s_
                dashed += d_
            if solid:
                fig.add_trace(_line(_segments(_clip_all(solid)), BLUE, 2, "Generators",
                                    group="cut", opacity=0.45))
            if dashed:
                fig.add_trace(_line(_segments(_clip_all(dashed)), BLUE, 2, "Generators behind",
                                    dash="dash", group="cut", opacity=0.45))

    # Half-turn on the ball and its endpoint correspondence on the screen.
    if opts["half_turn"] and geo_ok:
        fig.add_trace(_line([[0, -1.35, 0], [0, 1.35, 0]], MUTED, 3, "Axis SO", dash="dash",
                            legend=True, group="flip"))
        fig.add_trace(_line(geo["arc"], BLUE, 4, "Half-turn", dash="dot", legend=True,
                            group="flip"))
        R_entry = next(e for e in points if "R" in e["roles"])
        sum_entry = next(e for e in points if "P + Q" in e["roles"])
        crop = WINDOWS[setup]
        if setup == "cubic":
            (c0, c1), _ = crop
            axis = sm.chart_to_world(np.array([[c0, 0.0], [c1, 0.0]]), setup)
            fig.add_trace(_line(axis, BLUE, 2, "Reflection axis Y = 0", dash="dot",
                                group="flip", opacity=0.8))
            if R_entry["finite"] and sum_entry["finite"]:
                chart = np.vstack([R_entry["chart"], sum_entry["chart"]])
                for piece in sm.clip_polyline(chart, crop):
                    fig.add_trace(_line(sm.chart_to_world(piece, setup), BLUE, 3,
                                        "Half-turn on the screen", dash="dot", group="flip"))
        elif setup == "sensor" and R_entry["finite"]:
            a0, b0 = R_entry["chart"]
            if math.hypot(a0, b0) > 1e-9:
                theta = np.linspace(0.0, -math.pi, 97)
                arc = np.c_[np.cos(theta) * a0 + np.sin(theta) * b0,
                            -np.sin(theta) * a0 + np.cos(theta) * b0]
                for piece in sm.clip_polyline(arc, crop):
                    fig.add_trace(_line(sm.chart_to_world(piece, setup), BLUE, 3,
                                        "Half-turn on the screen", dash="dot", group="flip"))

    # Rays from the lamp.
    if opts["rays"] != "Off":
        chosen = list(role_entries)
        if opts["rays"] == "Marks + samples" and not opts["lamp_view"]:
            chosen_extra = [e for e in points if not e["roles"]]
            sample_t = np.array(RAY_EXTRA_T)
            sh = sm.screen_shadow(sample_t, setup)
            for i, t in enumerate(sample_t):
                xyz = np.asarray(sm.seam(t), float)
                chosen_extra.append({
                    "xyz": xyz, "t": float(t), "name": None, "roles": [],
                    "H": sh["H"][i], "chart": sh["chart"][i], "d": float(sh["d"][i]),
                    "finite": bool(sh["finite"][i]), "forward": bool(sh["forward"][i]),
                    "backward": bool(sh["backward"][i]), "limit": bool(sh["limit"][i]),
                    "pole": bool(sh["pole"][i]), "lamp": False,
                    "inside": bool(sh["finite"][i]) and _inside(sh["chart"][i],
                                                                 WINDOWS[setup])})
        else:
            chosen_extra = []
        directions: list[np.ndarray] = []
        groups = {"role": ([], [], []), "extra": ([], [], [])}
        for kind, entries in (("role", chosen), ("extra", chosen_extra)):
            for e in entries:
                if e["lamp"] or e["limit"]:
                    continue
                if kind == "extra":
                    if e["pole"]:
                        continue
                    u = _unit(e["xyz"] - lamp)
                    if any(np.linalg.norm(np.cross(u, w)) < 1e-9 for w in directions):
                        continue
                if not complete and e["backward"]:
                    continue
                directions.append(_unit(e["xyz"] - lamp))
                s_, d_, a_ = _ray_geometry(e, lamp, normal)
                groups[kind][0].extend(s_)
                groups[kind][1].extend(d_)
                if a_ is not None:
                    groups[kind][2].append(a_)
        for kind, colour, width, opacity in (("role", RAY, 3, 0.9), ("extra", MUTED, 2, 0.7)):
            solid, dashed, arrows_ = groups[kind]
            name = "Rays" if kind == "role" else "Sample rays"
            if solid:
                fig.add_trace(_line(_segments(_dedupe(_clip_all(solid))), colour, width, name,
                                    legend=(kind == "role"), group=f"rays-{kind}",
                                    opacity=opacity))
            if dashed:
                fig.add_trace(_line(_segments(_dedupe(_clip_all(dashed))), colour, width,
                                    f"{name} behind the lamp", dash="dash",
                                    legend=(kind == "role"), group=f"rays-{kind}",
                                    opacity=opacity))
            rows = _arrow_rows(arrows_)
            if len(rows):
                fig.add_trace(_line(rows, colour, width + 1, f"{name} to infinity",
                                    group=f"rays-{kind}", opacity=opacity))
        # S itself: the tangent at S replaces a zero-length ray.
        for e in role_entries:
            if not e["lamp"]:
                continue
            tangent = _unit(sm.seam(3 * math.pi / 2, derivative=1))
            if setup == "cubic":
                fig.add_trace(_line([e["xyz"], e["H"]], RAY, 3, "Tangent at S", dash="dot",
                                    group="rays-role", hover="tangent at S"))
            elif setup == "sensor":
                rows = []
                for sign in (1.0, -1.0):
                    end = e["xyz"] + sign * PARALLEL_LENGTH * tangent
                    rows.append(np.vstack([e["xyz"], end, np.full(3, np.nan)]))
                    rows.append(_arrowhead(end, sign * tangent, normal, 0.22))
                fig.add_trace(_line(np.vstack(rows), RAY, 3, "Tangent at S, to infinity",
                                    group="rays-role", hover="tangent at S"))

    # Centre comparison: the sheet's own crossings, never named R.
    if cen_ok:
        cross = _centre_crossings(cen, setup)
        pts = np.array([c["xyz"] for c in cross])
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name="Crossings",
            marker=dict(symbol="circle-open", size=11, color=BLUE, line=dict(width=2, color=BLUE)),
            hovertext=[f"crossing, multiplicity {c['m']}" for c in cross], hoverinfo="text",
            showlegend=True, legendgroup="crossings"))
        images = [c for c in cross if c["inside"] and (complete or not c["backward"])]
        if images:
            hp = np.array([c["H"] for c in images])
            fig.add_trace(go.Scatter3d(
                x=hp[:, 0], y=hp[:, 1], z=hp[:, 2], mode="markers", name="Crossing images",
                marker=dict(symbol="circle-open", size=12, color=BLUE,
                            line=dict(width=2, color=BLUE)),
                hovertext=[f"image of a crossing: (u, v) = {_pair(c['chart'])}"
                           for c in images], hoverinfo="text", showlegend=False,
                legendgroup="crossings"))

    # Points on the ball (merged roles keep one symbol each, as on the ball).
    for role in ROLES:
        owners = [e for e in role_entries if role in e["roles"]]
        if not owners:
            continue
        e = owners[0]
        style = ROLE_STYLE[role]
        label = " = ".join(e["roles"]) + (f" = {e['name']}" if e["name"] else "")
        fig.add_trace(go.Scatter3d(
            x=[e["xyz"][0]], y=[e["xyz"][1]], z=[e["xyz"][2]], mode="markers",
            name=ROLE_LEGEND[role], legendgroup=f"role-{role}", showlegend=True,
            marker=dict(symbol=style["symbol"], size=style["size"] * 0.7,
                        color=style["color"], line=dict(width=2, color=style["line"])),
            hovertext=[f"{label}: ({', '.join(_num(v, 4) for v in e['xyz'])})"
                       + _hits_note(e, hits)], hoverinfo="text"))
    m = np.array([mk["xyz"] for mk in marks])
    fig.add_trace(go.Scatter3d(
        x=m[:, 0], y=m[:, 1], z=m[:, 2], mode="markers", name="Marks kA",
        marker=dict(size=4, color=TEXT), showlegend=False, hoverinfo="text",
        hovertext=[f"{mk['name']}: ({', '.join(_num(v, 4) for v in mk['xyz'])})"
                   for mk in marks]))

    # Images of the role points and the marks.
    shadow_status = _shadow_markers(fig, setup, points, opts, annotations)
    notes.extend(shadow_status["notes"])

    # The lamp.
    if not opts["lamp_view"]:
        fig.add_trace(go.Scatter3d(
            x=[lamp[0]], y=[lamp[1]], z=[lamp[2]], mode="markers", name="Lamp halo",
            legendgroup="lamp", showlegend=False, hoverinfo="skip",
            marker=dict(symbol="circle", size=20, color=LAMP, opacity=0.22,
                        line=dict(width=0))))
        fig.add_trace(go.Scatter3d(
            x=[lamp[0]], y=[lamp[1]], z=[lamp[2]], mode="markers",
            name=f"Lamp {f['lamp_name']}", legendgroup="lamp", showlegend=True,
            marker=dict(symbol="circle", size=7, color=LAMP, line=dict(width=1.5, color=BG)),
            hovertext=[f"lamp {f['lamp_name']}"], hoverinfo="text"))
    if opts["lamp_view"]:
        notes.append(NOTE_LAMP_VIEW)
    if opts["construction"]:
        far = [shadow_name(e["roles"]) for e in role_order(role_entries)
               if e["finite"] and not e["limit"] and not (e["lamp"] and setup == "sensor")
               and not (opts["forward_only"] and e["backward"])
               and not _in_construction_view(setup, e["H"])]
        if far:
            notes.append(NOTE_OFF_VIEW.format(names=_join(far)))

    # Labels on the ball: roles, the lamp, O and the screen name always; other marks
    # follow the labels toggle.
    for i, e in enumerate(points):
        parts = list(e["roles"])
        if e["lamp"]:
            if opts["lamp_view"] and not parts:
                continue
            parts.append("S (lamp)")
        elif e["name"] == "O" or (e["name"] is not None and opts["labels"]):
            parts.append(e["name"])
        if not parts:
            continue
        ax, ay = OFFSETS[i % 8]
        annotations.append({"xyz": e["xyz"], "text": " = ".join(parts), "ax": ax, "ay": ay})
    if setup == "centre" and not opts["lamp_view"]:
        annotations.append({"xyz": lamp, "text": "C (lamp)", "ax": -30, "ay": 30})
    fig.update_layout(_layout(annotations, camera, revision, height,
                              f"screen {f['screen_label']}"))
    return fig, _unique(notes)


def _in_construction_view(setup: str, point) -> bool:
    """Whether a point is comfortably inside the Free view of a typical scene.

    The page's width / height varies (about 1.1 beside the 2D plot on a wide
    screen); this check uses 1.1 and the inner 92 percent of the frame.
    """
    ratio = 1.1
    roll = _inclined_rolls(setup)["landscape"]
    fit = frame_construction(roll, ratio)
    v, up = np.asarray(roll["dir"]), np.asarray(roll["up"])
    right = np.cross(-v, up)
    rel = np.asarray(point, float) - fit["eye"]
    depth = -(rel @ v)
    if depth <= 0:
        return False
    tan_v = math.tan(math.radians(FOVY_DEG) / 2) * PERSPECTIVE_FILL
    return bool(abs(rel @ right) <= depth * tan_v * ratio and abs(rel @ up) <= depth * tan_v)


def role_order(entries: list[dict]) -> list[dict]:
    def order(e: dict) -> int:
        return min(ROLES.index(r) for r in e["roles"]) if e["roles"] else len(ROLES)
    return sorted(entries, key=order)


def _unique(items: list[str]) -> list[str]:
    out = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def _centre_crossings(cen: dict, setup: str) -> list[dict]:
    ts = np.asarray(cen.get("hit_t", []), dtype=float)
    if ts.size == 0:
        return []
    sh = sm.screen_shadow(ts, setup)
    crop = WINDOWS[setup]
    out = []
    for i, t in enumerate(ts):
        out.append({"xyz": np.asarray(sm.seam(t), float), "t": float(t),
                    "m": int(cen["hit_m"][i]), "H": sh["H"][i], "chart": sh["chart"][i],
                    "d": float(sh["d"][i]), "finite": bool(sh["finite"][i]),
                    "forward": bool(sh["forward"][i]), "backward": bool(sh["backward"][i]),
                    "limit": bool(sh["limit"][i]), "pole": bool(sh["pole"][i]),
                    "lamp": False, "roles": [], "name": None,
                    "inside": bool(sh["finite"][i]) and _inside(sh["chart"][i], crop)})
    return out


def _shadow_markers(fig: go.Figure, setup: str, points: list[dict], opts: dict,
                    annotations: list[dict]) -> dict:
    f = sm.screen_frame(setup)
    names = f["chart_names"]
    notes: list[str] = []
    outside, infinite, near, hidden = [], [], [], []
    groups: dict = {}
    for e in role_order(points):
        if not e["roles"]:
            continue
        name = shadow_name(e["roles"])
        if e["lamp"] and setup == "sensor":
            notes.append(NOTE_S_INFINITE)
            continue
        if e["pole"]:
            infinite.append(name)
            continue
        if e["backward"] and opts["forward_only"]:
            hidden.append(name)
            continue
        if not e["inside"]:
            where = f"({names[0]}, {names[1]}) = {_pair(e['chart'])}"
            outside.append((name, where))
            if not (e["forward"] or e["backward"]):
                near.append(name)
            elif np.max(np.abs(e["H"])) <= SCENE_RANGE:
                # Labelled where it is, in the screen's plane: no marker on the crop's edge.
                annotations.append({"xyz": e["H"], "text": f"{name} (off screen)",
                                    "ax": 30, "ay": -28})
            continue
        key = (round(float(e["chart"][0]), 7), round(float(e["chart"][1]), 7))
        groups.setdefault(key, []).append(e)
    for key, owners in groups.items():
        roles = [r for e in owners for r in e["roles"]]
        e = owners[0]
        limit = any(o["limit"] for o in owners)
        for role in ROLES:
            if role not in roles:
                continue
            style = ROLE_STYLE[role]
            symbol = style["symbol"]
            if limit:
                symbol = "circle-open"
            fig.add_trace(go.Scatter3d(
                x=[e["H"][0]], y=[e["H"][1]], z=[e["H"][2]], mode="markers",
                name=f"Image of {role}", legendgroup=f"role-{role}", showlegend=False,
                marker=dict(symbol=symbol, size=style["size"] * 0.7, color=style["color"],
                            line=dict(width=2, color=style["line"])),
                hovertext=[f"{shadow_name([role])}: ({names[0]}, {names[1]}) = "
                           f"{_pair(e['chart'], 4)}" + (", limit at S" if limit else "")
                           + (", behind the lamp" if e["backward"] else "")],
                hoverinfo="text"))
        text = shadow_name(roles) + (": limit at S" if limit else "")
        annotations.append({"xyz": e["H"], "text": text, "ax": 30, "ay": -28})
    # S's finite limit on the cubic pane: a hollow marker, a geometric annotation with no
    # projection ray (with a role, the role's own marker above is hollow instead).
    for e in points:
        if e["limit"] and not e["roles"]:
            fig.add_trace(go.Scatter3d(
                x=[e["H"][0]], y=[e["H"][1]], z=[e["H"][2]], mode="markers",
                name="Limit at S", showlegend=False, hoverinfo="text",
                hovertext=[f"limit at S: ({names[0]}, {names[1]}) = (0, 0)"],
                marker=dict(symbol="circle-open", size=9, color=TEXT,
                            line=dict(width=2, color=TEXT))))
            annotations.append({"xyz": e["H"], "text": "limit at S", "ax": -40, "ay": 26})
    # Marks' images: small dots, hover only.
    dots = [e for e in points if e["name"] is not None and e["inside"]
            and not (opts["forward_only"] and e["backward"]) and not e["limit"]]
    if dots:
        pts = np.array([e["H"] for e in dots])
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name="Images of marks",
            marker=dict(size=3.5, color=TEXT), showlegend=False, hoverinfo="text",
            hovertext=[f"{e['name']}{PRIME}: ({names[0]}, {names[1]}) = {_pair(e['chart'], 4)}"
                       + (" (limit at S)" if e["limit"] else "") for e in dots]))
    for name, where in outside:
        if name in near:
            notes.append(NOTE_NEAR.format(names=name))
        else:
            notes.append(NOTE_OUTSIDE.format(names=name, where=where))
    if infinite:
        note = NOTE_INFINITE if len(infinite) == 1 else NOTE_INFINITE_MANY
        notes.append(note.format(names=_join(infinite)))
    if hidden:
        notes.append(NOTE_FORWARD.format(names=_join(hidden)))
    if any(e["limit"] and e["roles"] for e in points):
        notes.append(NOTE_LIMIT)
    return {"notes": notes, "outside": outside, "infinite": infinite, "hidden": hidden}


def _layout(annotations: list[dict], camera: dict, revision: str, height: int,
            screen_name: str) -> dict:
    scene_annotations = []
    for a in annotations:
        x, y, z = (float(v) for v in a["xyz"])
        if max(abs(x), abs(y), abs(z)) > SCENE_RANGE:
            continue
        plain = a.get("plain", False)
        scene_annotations.append(dict(
            x=x, y=y, z=z, text=a["text"], ax=a["ax"], ay=a["ay"], showarrow=True,
            arrowhead=0, arrowwidth=1, arrowcolor=MUTED, standoff=6,
            bgcolor=HALO, borderpad=3,
            font=dict(color=MUTED if plain else TEXT, size=11 if plain else 12),
            captureevents=False))
    axis = dict(visible=False, range=[-SCENE_RANGE, SCENE_RANGE], autorange=False)
    return dict(
        height=height, margin=dict(l=0, r=0, t=0, b=LEGEND_MARGIN),
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT, size=13),
        uirevision=revision, meta={"preset": camera.get("spec")},
        # The screen's name stays in the corner of the figure, whatever the camera.
        annotations=[dict(xref="paper", yref="paper", x=0.01, y=0.98, xanchor="left",
                          yanchor="top", showarrow=False, text=screen_name,
                          font=dict(color=MUTED, size=12), bgcolor=HALO, borderpad=3)],
        legend=dict(orientation="h", x=0.0, y=0.0, xanchor="left", yanchor="top",
                    bgcolor="rgba(14,17,23,0.75)", font=dict(size=11, color=TEXT)),
        scene=dict(
            xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="manual",
            aspectratio=dict(camera["aspectratio"]), bgcolor=BG,
            annotations=scene_annotations, camera=camera["camera"], uirevision=revision,
            dragmode="orbit"),
    )

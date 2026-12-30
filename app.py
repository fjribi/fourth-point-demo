"""
The Fourth Point: interactive companion to the technical note

    F. Jribi, "Where Did the Fourth Point Go? A tennis ball for the
    elliptic-curve group law, from the real seam to the curve modulo p" (2026).

The tennis-ball seam, the intersection of the unit sphere with the saddle
z = xy, is an elliptic curve with identity O = (0, 1, 0). Two of its points
P and Q are added by one plane cut and one half-turn: the plane through the
pinhole S = (0, -1, 0), P and Q meets the seam in a fourth point R, and the
half-turn about the axis SO, (x, y, z) -> (-x, y, -z), sends R to P + Q.

Four sections, chosen with a segmented control; each has its own block of
parameters in the sidebar, under the shared choice of P and Q:
  - The ball: the cut and the half-turn in space, checked against the
    Edwards addition formula.
  - Shadows: three central projections of the seam (lamp at the centre C,
    lamp at S, pinhole at S), one set-up at a time, as a 3D scene with lamp,
    ball and screen beside its flat 2D plot; a plane through the lamp becomes
    a line.
  - Modulo p: the same integer equations read modulo a prime, with the
    eight marks kA, the forward addition and a step-by-step walk kA.
  - About: what the companion is and is not, sources and links.

All arithmetic lives in seam_math.py, the 3D shadow figure in shadow_scene.py;
this file holds the interface.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
import streamlit as st
import streamlit.components.v2 as components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seam_math as sm  # noqa: E402
import shadow_scene as sc  # noqa: E402

# ---------------------------------------------------------------------------
# Conventions (colours and names follow the figures of the note)
# ---------------------------------------------------------------------------

# Dark palette (shadow_scene.py): text, grid, blues, the gold seam and the red projected curve.
INK, GRID, ACC, MUTED = sc.TEXT, sc.GRID, sc.BLUE, sc.MUTED
GOLD, RED, BG, HALO = sc.GOLD, sc.RED, sc.BG, sc.HALO
TEXT_HALO = f"0 0 3px {BG}, 0 0 3px {BG}"   # a dark halo behind light labels on 2D charts
TAU = 2.0 * math.pi
MINUS = "\u2212"

NAME_TOL = sc.NAME_TOL   # a computed point carries a mark name within this distance
SAME_TOL = sc.SAME_TOL   # two computed points are drawn as one within this distance

SECTIONS = ("The ball", "Shadows", "Modulo p", "About")
MODES = ("Eight marks", "Free points")
DEFAULT_P, DEFAULT_Q = 2, 1          # T and A: the worked example T + A = 3A
SHORT_PRIMES = (7, 23, 31, 47)
ROLES = sc.ROLES
SITE_LIMIT = 47                      # unmarked grid sites are drawn up to this prime
WALK_STEPS = 8                       # the walk O, A, ..., 8A = O
VIEWS = ("3D", "2D")
SETUPS = sc.SETUP_ORDER
SCENE_HEIGHT = sc.SCENE_HEIGHT

PAPER_URL = ("https://www.researchgate.net/publication/419957149_Where_Did_the_Fourth_Point_Go_"
             "A_tennis_ball_for_the_elliptic-curve_group_law_from_the_real_seam_to_the_curve_modulo_p")
SOURCE_URL = "https://github.com/fjribi/fourth-point-demo"

ELEVATION_DEG, AZIMUTH_DEG = 25.0, -48.0
BALL_RANGE = 1.7          # the ball's scene box; it holds the cylinders' ends (|x|, |y| < 1.63)
BALL_FILL = 0.675         # the ball's diameter as a fraction of the scene's smaller side
BALL_HEIGHT = 640
BALL_MARGIN = 70          # pixels below the ball's scene kept for the legend

WINDOWS = sc.WINDOWS   # one chart window per set-up, shared with the 3D pane
NEAR_ORIGIN = ((-0.2, 2.7), (-5.2, 5.8))   # the near-origin view of the cubic, as in the note
CLIP = 25.0   # sampled shadows are cut where they leave 25 times the default window

ROLE_STYLE = sc.ROLE_STYLE
ROLE_LEGEND = sc.ROLE_LEGEND
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]}

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

INTRO = (
    "The tennis-ball seam is an elliptic curve. Two of its points are added by "
    "one plane cut through the pinhole S and one half-turn about the axis SO. "
    "Choose the points in the sidebar; every view below uses the same pair."
)

CAP_BALL = (
    "The seam is the intersection of the unit sphere and the saddle z = xy.",
    "The plane through S, P and Q meets the seam four times, counting repeated "
    "crossings. Its remaining crossing is R.",
    "A half-turn about SO sends R to P + Q. The rotation arc need not follow the seam.",
)
MSG_REPEATED = "Repeated crossings are counted with multiplicity."
MSG_UNRESOLVED = "The numerical cut could not be resolved at the stated tolerance."

CAP_CENTRE = (
    "Lamp at C, screen x = 1. This sheet passes through C, P and Q. It can meet the "
    "seam in two or four real points. O and S share a point at infinity; T and 3T "
    "share the finite crossing."
)
CAP_CUBIC = (
    "Lamp at S, screen x \u2212 z = 1. Removing the fixed crossing at S leaves a cubic. "
    "S has the limiting image (0, 0); O is at infinity. Reflect the remaining crossing across the "
    "X-axis to obtain the sum."
)
CAP_SENSOR = (
    "Pinhole at S, upright virtual screen y = 0. O is the centre of this picture and S is "
    "at infinity. A half-turn of the remaining crossing about the centre gives the sum."
)
MSG_RAYS = "These rays coincide; the equatorial plane is shown."
MSG_OUTSIDE = "{names} lie outside this window."
MSG_OUTSIDE_ONE = "{names} lies outside this window."
MSG_INFINITE = "{names} lie at infinity on this screen."
MSG_INFINITE_ONE = "{names} lies at infinity on this screen."
MSG_LINE_AT_INFINITY = "This plane is parallel to the screen: its image is the line at infinity."
EQUATION = {
    "centre": "Lamp at C: the quartic u\u00b2(1 \u2212 v\u00b2) = v\u00b2(1 + v\u00b2)",
    "cubic": "Lamp at S: the cubic Y\u00b2 = X\u00b3 + 4X",
    "sensor": "Pinhole at S: (a + b)(a\u00b2 + b\u00b2) = a \u2212 b",
}
CAPTION = {"centre": CAP_CENTRE, "cubic": CAP_CUBIC, "sensor": CAP_SENSOR}
HELP_SETUP = ("One lamp, one screen, the same P and Q. The textbook cubic is the main "
              "picture; the other two compare a different lamp or a different screen.")
HELP_VIEW = "3D: lamp, ball and screen in space, beside the flat plot. 2D: the flat plot only."
HELP_LAMP = ("Perspective view from the lamp, turned towards the forward selected points: "
             "each visible seam point covers its own image. A camera cannot see behind "
             "itself, so backward images have no visible partner. The direction is chosen "
             "when you click; later point edits keep the view. Click again to re-aim.")
HELP_FREE = sc.FREE_HELP
HELP_RAYS = ("Selected: lines from the lamp through P, Q, R and P + Q. Marks + samples adds "
             "the eight marks and six fixed seam points.")
SURFACE_LABELS = {"sphere": "Sphere", "saddle": "Saddle z = xy", "cylinder1": "Cylinder 1",
                  "cylinder2": "Cylinder 2"}
HELP_SURFACES = ("The seam lies on all four: the sphere, the saddle z = xy and the elliptic "
                 "cylinders (x + y)\u00b2 + (z \u2212 1)\u00b2 = 2 and "
                 "(x \u2212 y)\u00b2 + (z + 1)\u00b2 = 2, with cross-section semi-axes 1 and "
                 "\u221a2. It is the base curve of the pencil of quadrics spanned by the "
                 "sphere and the saddle, so any two of them meet exactly in it.")
HELP_FORWARD = ("Hides the backward extensions, their images and rays in 3D. The 2D plot "
                "keeps the complete picture and lists what the 3D view omits.")

CAP_MOD = (
    "The marked sites satisfy x\u00b2 + y\u00b2 + x\u00b2y\u00b2 \u2261 1 modulo p. "
    "The third coordinate is z \u2261 xy.",
    "The labels kA record k forward additions of A from O. They are displayed, not measured.",
    "The choice \u03b1 \u21a6 {r} uses the smallest root of t\u2074 + 2t\u00b2 \u2212 1.",
)
CAP_FREE = (
    "Free real points have no specified reduction. Choose two named marks to follow "
    "their addition modulo p."
)
MSG_STEP = "Step {k}: {k}A = ({x}, {y}), the mark {name}, after {k} additions of A from O."
MSG_STEP_ONE = "Step 1: 1A = ({x}, {y}), the mark A, after one addition of A to O."
MSG_STEP_CLOSED = "Step 8: 8A = ({x}, {y}) = O. Eight additions of A close the walk."
MSG_STEP_PART = "The walk visits the eight marks only, not the other affine points."
HELP_STEP = ("Adds A once per step with the forward law, starting from O. "
             "The rings mark the points already visited.")

ABOUT_TEXT = (
    "The unit sphere and the saddle z = xy meet along a smooth curve. Its top view has "
    "Edwards equation x\u00b2 + y\u00b2 = 1 \u2212 x\u00b2y\u00b2. Projection from S gives "
    "Y\u00b2 = X\u00b3 + 4X. This companion shows addition, three projections and the same "
    "equations modulo a prime. It simulates the forward law on one toy curve; "
    "it is not a key-recovery device."
)
ABOUT_SOURCES = (
    "Sources: Edwards (2007); Bernstein\u2013Lange (2007); Wunderlich (1982); "
    "Kimberling\u2013Moses (2013), following Bishop; Ferr\u00e9ol\u2013Esculier, MathCurve "
    "(2019); Casey (1871); Ar\u00e8ne\u2013Lange\u2013Naehrig\u2013Ritzenthaler (2011); "
    "Hales (2016); Corbellini (2015); Hajouji\u2013Trettel (2025); Silverman (2009)."
)
ABOUT_AUTHOR = "F. Jribi"

HOW_BALL = (
    "1. Choose two points P and Q of the seam.\n"
    "2. The plane through S, P and Q cuts the seam in four points, counted with "
    "multiplicity: S, P, Q and a fourth point R. When P = Q the plane contains the "
    "tangent at P; when P or Q is S it contains the tangent at S.\n"
    "3. The half-turn about the axis through S and O, (x, y, z) \u21a6 (\u2212x, y, \u2212z), "
    "sends R to P + Q.\n"
    "4. The Edwards formula in the top-view coordinates gives the same point "
    "independently: x\u2083 = (x\u2081y\u2082 + y\u2081x\u2082)/(1 \u2212 x\u2081x\u2082y\u2081y\u2082), "
    "y\u2083 = (y\u2081y\u2082 \u2212 x\u2081x\u2082)/(1 + x\u2081x\u2082y\u2081y\u2082), lifted by z = xy. "
    "The table reports both results and their distance.\n\n"
    "Worked example: with \u03b1 = \u221a(\u221a2 \u2212 1), the plane through S, T and A is "
    "z + \u03b1\u00b2(x \u2212 y \u2212 1) = 0. Its fourth crossing is R = 5A, and the "
    "half-turn gives T + A = 3A. O is the identity: the plane through S, P and O meets "
    "the seam again at \u2212P, which the half-turn returns to P."
)
HOW_SHADOWS = (
    "Each picture is a central projection of the seam from a lamp onto a screen. "
    "A plane through the lamp projects to a line.\n\n"
    "- **Lamp at C**, coordinates (u, v) = (y/x, z/x). A plane through C, P and Q "
    "is a sheet of light; its line meets the image in every crossing of the sheet "
    "with the seam.\n"
    "- **Lamp at S**, coordinates X = 2(x + z)/(x \u2212 z), Y = 4(1 + y)/(x \u2212 z). "
    "The plane through S, P and Q becomes the chord through the images of P, Q and R: "
    "the chord rule of the textbook cubic. The half-turn becomes the reflection "
    "Y \u21a6 \u2212Y.\n"
    "- **Pinhole at S**, upright sensor coordinates (a, b) = (x, z)/(1 + y). "
    "The image is (a + b)(a\u00b2 + b\u00b2) = a \u2212 b, with O at the centre, and the "
    "half-turn about SO is the half-turn of the picture about its centre.\n\n"
    "In the 3D view the pane is a transparent slice of projection lines; its rectangle "
    "only crops the picture and its edge is not infinity. Each seam point and its image lie "
    "on one full line through the lamp. Forward portions, met on the screen-facing side of "
    "the lamp, are solid; backward extensions, met behind the lamp, are dashed and still "
    "belong to the curve. A seam point other than the lamp in the lamp's plane, parallel "
    "to the pane, has no finite image: its ray is parallel to the pane and ends in an arrow. "
    "At the lamp itself use the limit: S has the finite limiting image (0, 0) on the cubic "
    "pane and is at infinity on the pinhole screen. The pane and the 2D plot "
    "share one chart window. The pinhole screen y = 0 is an upright virtual image in front "
    "of S, not the inverted sensor behind it."
)
HOW_MOD = (
    "The same integer equations are read modulo an odd prime p \u2261 3 (mod 4). For such p, "
    "\u22121 is not a square modulo p, so the Edwards addition law has no vanishing "
    "denominator and the affine points form the whole group. The eight marks exist "
    "modulo p when t\u2074 + 2t\u00b2 \u2212 1 has a root r; the app sends \u03b1 to the "
    "smallest such root. The sum is computed with the Edwards formula, using modular "
    "inverses. The labels come from the forward walk O, A, 2A, \u2026, 7A."
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _field(row, name: str):
    """Read field `name` from a structured row, a record, a dataclass or a dict."""
    names = getattr(getattr(row, "dtype", None), "names", None)
    if names and name in names:
        return row[name]
    if isinstance(row, dict):
        return row[name]
    return getattr(row, name)


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _vec(values) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(values, dtype=float).reshape(-1))


def _num(value: float, digits: int = 6) -> str:
    """Fixed-point number with a typographic minus and no negative zero."""
    if abs(value) < 0.5 * 10.0 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}".replace("-", MINUS)


def _sci(value: float) -> str:
    return f"{value:.1e}".replace("-", MINUS)


def fmt_xyz(v, digits: int = 6) -> str:
    return "(" + ", ".join(_num(float(c), digits) for c in v) + ")"


def fmt_plane(normal, offset) -> str:
    """Plane n.X = d, scaled so that its largest coefficient is 1."""
    n = np.asarray(normal, dtype=float)
    scale = n[int(np.argmax(np.abs(n)))]
    coef, d = n / scale, float(offset) / scale
    terms = [(c, var) for c, var in zip(coef, ("x", "y", "z")) if abs(c) >= 5e-5]
    text = ""
    for i, (c, var) in enumerate(terms):
        sign = MINUS if c < 0 else "+"
        body = f"{abs(c):.4f} {var}"
        text += (MINUS + body if sign == MINUS else body) if i == 0 else f" {sign} {body}"
    return f"{text} = {_num(d, 4)}"


def join_names(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def name_of(xyz, marks: list[dict]) -> str | None:
    """Mark name of a point within NAME_TOL, else None."""
    v = np.asarray(xyz, dtype=float)
    for m in marks:
        if np.linalg.norm(v - np.asarray(m["xyz"])) <= NAME_TOL:
            return m["name"]
    return None


param_of = sc.param_of   # seam parameter of a seam point


def _inside(xy, window) -> bool:
    (x0, x1), (y0, y1) = window
    return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)


# ---------------------------------------------------------------------------
# Cached computations (all arithmetic is delegated to seam_math)
# ---------------------------------------------------------------------------

PROJECT = {
    "centre": sm.project_centre,
    "cubic": sm.project_cubic,
    "sensor": sm.project_sensor,
}


@st.cache_data(show_spinner=False)
def mark_table() -> list[dict]:
    """The eight marks kA as plain records sorted by k."""
    rows = []
    for row in sm.marks():
        rows.append({
            "k": int(_field(row, "k")),
            "name": _text(_field(row, "name")),
            "t": float(_field(row, "t")) % TAU,
            "xyz": _vec(_field(row, "xyz")),
        })
    rows.sort(key=lambda r: r["k"])
    return rows


@st.cache_data(show_spinner=False)
def seam_loop(n: int = 2048) -> np.ndarray:
    _, pts = sm.sample_seam(n)
    pts = np.asarray(pts, dtype=float)
    return np.vstack([pts, pts[:1]])


@st.cache_data(show_spinner=False, max_entries=256)
def ball_pair(tP: float, tQ: float, P: tuple, Q: tuple) -> dict:
    """The cut through S, P, Q, its half-turn, and the Edwards formula result."""
    out: dict = {"error": None, "edwards": None, "edwards_error": None}
    try:
        total, R, plane, hits, perr, pres = sm.add_geometric(tP, tQ)
        hit_t = np.asarray(hits[0], dtype=float).reshape(-1) % TAU
        out.update(
            sum=_vec(total), R=_vec(R),
            normal=_vec(plane[0]), offset=float(plane[1]),
            hit_t=[float(t) for t in hit_t],
            hit_m=[int(m) for m in np.asarray(hits[1]).reshape(-1)],
            hit_xyz=[_vec(p) for p in np.asarray(sm.seam(hit_t), float).reshape(-1, 3)],
            perr=float(perr), pres=float(pres),
        )
        plane_arg = (np.asarray(out["normal"]), out["offset"])
        circle = np.asarray(sm.section_circle(plane_arg, 256), dtype=float)
        out["circle"] = np.vstack([circle, circle[:1]])
        out["arc"] = np.asarray(sm.half_turn_arc(np.asarray(out["R"]), 96), dtype=float)
    except (ArithmeticError, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["edwards"] = _vec(sm.add_edwards(np.asarray(P), np.asarray(Q)))
    except (ArithmeticError, ValueError) as exc:
        out["edwards_error"] = f"{type(exc).__name__}: {exc}"
    return out


@st.cache_data(show_spinner=False, max_entries=256)
def centre_pair(tP: float, tQ: float) -> dict:
    """The sheet of light through C, P and Q and its crossings with the seam."""
    try:
        plane, hits = sm.centre_section(tP, tQ)
        hit_t = np.asarray(hits[0], dtype=float).reshape(-1) % TAU
        return {
            "error": None,
            "normal": _vec(plane[0]), "offset": float(plane[1]),
            "hit_t": [float(t) for t in hit_t],
            "hit_m": [int(m) for m in np.asarray(hits[1]).reshape(-1)],
            "hit_xyz": [_vec(p) for p in np.asarray(sm.seam(hit_t), float).reshape(-1, 3)],
        }
    except (ArithmeticError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _project(screen: str, pts) -> tuple[np.ndarray, np.ndarray]:
    """Project seam points; infinite images become NaN with a false mask."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    xy, ok = PROJECT[screen](pts)
    xy = np.array(xy, dtype=float).reshape(-1, 2)
    ok = np.array(ok, dtype=bool).reshape(-1) & np.isfinite(xy).all(axis=1)
    xy[~ok] = np.nan
    return xy, ok


@st.cache_data(show_spinner=False, max_entries=256)
def shadow_curve(screen: str, extra: tuple[float, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """4096 seam samples plus the marks and the selected crossings, projected.

    Returns the forward part (d > 0) and the backward part (d < 0), each with NaN
    elsewhere; both keep S's limit on the cubic, so the two styles meet without a
    gap. Poles are exact samples (NaN), and the polyline is cut where it leaves
    CLIP times the default window, so no segment jumps across infinity.
    """
    t, _ = sm.sample_seam(4096)
    ts = np.concatenate([np.asarray(t, dtype=float),
                         [m["t"] for m in mark_table()],
                         np.asarray(extra, dtype=float)])
    ts = np.unique(np.mod(ts, TAU))
    xy, _ = _project(screen, sm.seam(ts))
    (x0, x1), (y0, y1) = WINDOWS[screen]
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    with np.errstate(invalid="ignore"):
        far = (np.abs(xy[:, 0] - cx) > CLIP * hx) | (np.abs(xy[:, 1] - cy) > CLIP * hy)
    xy[far] = np.nan
    sign = sm.screen_shadow(ts, screen)
    parts = []
    for kind in ("forward", "backward"):
        part = xy.copy()
        part[~(sign[kind] | sign["limit"])] = np.nan
        parts.append(np.vstack([part, part[:1]]))
    return parts[0], parts[1]


def _plane_line(normal, offset, screen: str):
    """Homogeneous line (a, b, c), a U + b V + c = 0, or None if the plane is rejected."""
    try:
        return _vec(sm.project_plane((np.asarray(normal), float(offset)), screen))
    except (ValueError, ArithmeticError):
        return None


@st.cache_data(show_spinner=False, max_entries=32)
def field_data(p: int) -> dict:
    pts = np.asarray(sm.affine_points(p), dtype=np.int64).reshape(-1, 3)
    labels = []
    for row in sm.marks_mod(p):
        xyz = [int(v) for v in np.asarray(_field(row, "xyz")).reshape(-1)]
        if len(xyz) == 2:
            xyz.append(xyz[0] * xyz[1] % p)
        labels.append({"k": int(_field(row, "k")), "name": _text(_field(row, "name")),
                       "xyz": tuple(xyz)})
    labels.sort(key=lambda r: r["k"])
    sites = {(int(x), int(y)) for x, y, _ in pts}
    marked = {(r["xyz"][0], r["xyz"][1]) for r in labels}
    return {"points": pts, "labels": labels, "root": sm.smallest_root(p),
            "count": int(len(pts)), "exhaust": marked == sites}


@st.cache_data(show_spinner=False, max_entries=256)
def field_sum(P: tuple[int, int], Q: tuple[int, int], p: int) -> dict:
    try:
        return {"error": None, "xyz": tuple(int(v) for v in sm.add_edwards_mod(P, Q, p))}
    except (ArithmeticError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def field_walk(p: int) -> list[tuple[int, int, int]]:
    """O, A, 2A, ..., 8A by repeated forward addition of A (the label of k = 1).

    Eight modular additions; not cached, since each st.cache_data function costs a
    source lookup on every rerun.
    """
    labels = field_data(p)["labels"]
    A = labels[1]["xyz"]
    walk = [tuple(labels[0]["xyz"])]
    for _ in range(WALK_STEPS):
        x, y, _ = walk[-1]
        walk.append(tuple(int(v) for v in sm.add_edwards_mod((x, y), (A[0], A[1]), p)))
    return walk


@st.cache_data(show_spinner=False, max_entries=96)
def scene_data(setup: str, tP: float, tQ: float, P: tuple, Q: tuple, options: tuple,
               preset: str, revision: str) -> tuple[str, tuple[str, ...]]:
    """The 3D shadow scene as Plotly JSON, with its notes; options as sorted pairs."""
    marks = mark_table()
    sel = {"tP": tP, "tQ": tQ, "P": P, "Q": Q}
    geo = ball_pair(tP, tQ, P, Q)
    cen = centre_pair(tP, tQ)
    points = sc.scene_points(setup, marks, sel, geo)
    camera = sc.preset_camera(setup, preset, points)
    fig, notes = sc.build_scene(setup, marks, sel, geo, cen, dict(options), camera, revision)
    return fig.to_json(), tuple(notes)


# ---------------------------------------------------------------------------
# Session state: canonical selections live apart from widget keys, so that a
# hidden widget (another section, another point mode) never erases them.
# ---------------------------------------------------------------------------


SHADOW_DEFAULTS = {
    "setup": "cubic", "shadow_view": "3D", "rays": "Selected", "lamp_plane": False,
    "screen_fill": True, "cut_plane": True, "flip": True, "forward_only": False,
}


def _init_state(marks: list[dict]) -> None:
    defaults = {
        "section": SECTIONS[0], "mode": MODES[0],
        "kP": DEFAULT_P, "kQ": DEFAULT_Q,
        "sP": marks[DEFAULT_P]["t"] / math.pi, "sQ": marks[DEFAULT_Q]["t"] / math.pi,
        "labels": True, "show_circle": True, "show_arc": True,
        "surf_sphere": True, "surf_saddle": False, "surf_cylinder1": False,
        "surf_cylinder2": False,
        "prime": 7, "all_primes": False, "step_k": 0, "ball_rev": 0,
        **SHADOW_DEFAULTS,
    }
    for setup in SETUPS:
        # Camera revision and last preset of each set-up's scene, and its 2D plot revision.
        defaults[f"cam_rev_{setup}"] = 0
        defaults[f"cam_preset_{setup}"] = "free"
        defaults[f"plot_rev_{setup}"] = 0
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _seed(widget_key: str, saved_key: str) -> None:
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state[saved_key]


def _reset_example() -> None:
    ss = st.session_state
    marks = mark_table()
    ss["mode"] = ss["w_mode"] = MODES[0]
    ss["kP"] = ss["w_kP"] = DEFAULT_P
    ss["kQ"] = ss["w_kQ"] = DEFAULT_Q
    ss["sP"] = ss["w_sP"] = marks[DEFAULT_P]["t"] / math.pi
    ss["sQ"] = ss["w_sQ"] = marks[DEFAULT_Q]["t"] / math.pi


def _bump(key: str) -> None:
    st.session_state[key] += 1


def _on_section() -> None:
    """Commit the section strip; a click on the selected section restores it."""
    ss = st.session_state
    if ss.get("w_section") in SECTIONS:
        ss["section"] = ss["w_section"]
    else:
        ss["w_section"] = ss["section"]


def _preset(setup: str, preset: str) -> None:
    """A camera action: advance the set-up's camera revision and supply the preset once."""
    ss = st.session_state
    ss[f"cam_preset_{setup}"] = preset
    ss[f"cam_rev_{setup}"] += 1


def _reset_scene(setup: str) -> None:
    _preset(setup, "free")
    _bump(f"plot_rev_{setup}")


def _step(delta: int) -> None:
    ss = st.session_state
    ss["step_k"] = ss["w_step"] = min(WALK_STEPS, max(0, int(ss["step_k"]) + delta))


def _saved_toggle(container, label: str, widget_key: str, saved_key: str, **kwargs) -> bool:
    ss = st.session_state
    _seed(widget_key, saved_key)
    container.toggle(label, key=widget_key, **kwargs)
    ss[saved_key] = bool(ss[widget_key])
    return ss[saved_key]


def section_strip() -> str:
    ss = st.session_state
    _seed("w_section", "section")
    st.segmented_control("Section", SECTIONS, key="w_section", selection_mode="single",
                         label_visibility="collapsed", on_change=_on_section)
    if ss.get("w_section") in SECTIONS:
        ss["section"] = ss["w_section"]
    return ss["section"]


def sidebar(marks: list[dict]) -> None:
    ss = st.session_state
    sb = st.sidebar
    sb.header("Points")
    _seed("w_mode", "mode")
    sb.radio("Point selection", MODES, key="w_mode",
             help="Eight marks: the points kA, k = 0, ..., 7. "
                  "Free points: any two points of the seam, by their parameter t.")
    ss["mode"] = ss["w_mode"]

    if ss["mode"] == MODES[0]:
        labels = {m["k"]: m["name"] for m in marks}
        labels[0] += " (identity)"
        labels[4] += " (pinhole)"
        for role, wkey, ckey, skey in (("P", "w_kP", "kP", "sP"), ("Q", "w_kQ", "kQ", "sQ")):
            _seed(wkey, ckey)
            sb.selectbox(role, list(range(len(marks))), key=wkey,
                         format_func=lambda k: labels[k])
            k = int(ss[wkey])
            if k != ss[ckey]:
                ss[ckey] = k
                ss[skey] = marks[k]["t"] / math.pi   # free points start from the marks
    else:
        for role, wkey, skey in (("P", "w_sP", "sP"), ("Q", "w_sQ", "sQ")):
            _seed(wkey, skey)
            sb.slider(f"{role}: parameter t / \u03c0", 0.0, 2.0, step=0.001, key=wkey,
                      format="%.3f")
            ss[skey] = float(ss[wkey])

    _seed("w_labels", "labels")
    sb.checkbox("Show labels", key="w_labels")
    ss["labels"] = bool(ss["w_labels"])
    sb.button("Reset example", key="w_reset", on_click=_reset_example,
              help="Restores P = T and Q = A.")
    sb.caption("Marks in walk order: O, A, T = 2A, 3A, S = 4A, 5A, 3T = 6A, 7A.")


def sidebar_section(section: str) -> None:
    """The selected section's own parameters, under the shared block."""
    if section == "About":
        return
    sb = st.sidebar
    sb.markdown("---")
    sb.header(section)
    if section == "The ball":
        _saved_toggle(sb, "Show cutting circle", "w_circle", "show_circle")
        _saved_toggle(sb, "Show half-turn", "w_arc", "show_arc")
        sb.markdown("**Surfaces**", help=HELP_SURFACES)
        for name, label in SURFACE_LABELS.items():
            _seed(f"w_surf_{name}", f"surf_{name}")
            sb.checkbox(label, key=f"w_surf_{name}")
            st.session_state[f"surf_{name}"] = bool(st.session_state[f"w_surf_{name}"])
        sb.button("Reset view", key="w_reset_ball", on_click=_bump, args=("ball_rev",))
    elif section == "Shadows":
        sidebar_shadows(sb)
    else:
        sidebar_modp(sb)


def sidebar_shadows(sb) -> None:
    ss = st.session_state
    _seed("w_setup", "setup")
    sb.selectbox("Set-up", SETUPS, key="w_setup", format_func=sc.SETUP_LABELS.get,
                 help=HELP_SETUP)
    ss["setup"] = ss["w_setup"]
    setup = ss["setup"]
    _seed("w_view", "shadow_view")
    sb.radio("View", VIEWS, key="w_view", horizontal=True, help=HELP_VIEW)
    ss["shadow_view"] = ss["w_view"]
    three_d = ss["shadow_view"] == "3D"
    if three_d:
        c1, c2 = sb.columns(2)
        c1.button("Free", key="w_free", on_click=_preset, args=(setup, "free"),
                  help=HELP_FREE, width="stretch")
        c2.button("Whole pane", key="w_whole", on_click=_preset, args=(setup, "whole"),
                  help=sc.WHOLE_HELP, width="stretch")
        c1.button("Face the screen", key="w_face", on_click=_preset, args=(setup, "face"),
                  help=sc.FACE_HELP[setup], width="stretch")
        if sc.LAMP_PRESET:
            c2.button("Eye at the lamp", key="w_lamp", on_click=_preset, args=(setup, "lamp"),
                      help=HELP_LAMP, width="stretch")
        sb.button("Reset view", key="w_reset_scene", on_click=_reset_scene, args=(setup,),
                  help="Restores the Free view of this set-up; P and Q are unchanged.",
                  width="stretch")
    else:
        sb.button("Reset plot", key="w_reset_plot", on_click=_bump,
                  args=(f"plot_rev_{setup}",))
    with sb.expander("More display options"):
        if three_d:
            _seed("w_rays", "rays")
            st.radio("Rays", sc.RAY_MODES, key="w_rays", horizontal=True, help=HELP_RAYS)
            ss["rays"] = ss["w_rays"]
            _saved_toggle(st, "Lamp's plane", "w_lamp_plane", "lamp_plane",
                          help="The plane through the lamp parallel to the screen, and its "
                               "contacts with the seam.")
            _saved_toggle(st, "Screen fill", "w_screen_fill", "screen_fill")
        _saved_toggle(st, "Cutting plane", "w_cut_plane", "cut_plane")
        if setup != "centre":
            _saved_toggle(st, "Half-turn", "w_flip", "flip")
        if three_d:
            _saved_toggle(st, "Forward projections only", "w_forward_only", "forward_only",
                          help=HELP_FORWARD)


def sidebar_modp(sb) -> None:
    ss = st.session_state
    primes = tuple(int(q) for q in sm.display_primes())
    _seed("w_all_primes", "all_primes")
    options = (list(primes) if ss["w_all_primes"]
               else [q for q in SHORT_PRIMES if q in primes])
    if ss["prime"] not in options:
        ss["prime"] = options[0]
    if ss.get("w_prime") not in options:
        ss["w_prime"] = ss["prime"]
    sb.selectbox("Prime p", options, key="w_prime")
    ss["prime"] = int(ss["w_prime"])
    sb.toggle("All display primes", key="w_all_primes",
              help="Every prime p < 200 with p \u2261 3 (mod 4) for which "
                   "t\u2074 + 2t\u00b2 \u2212 1 has a root modulo p.")
    ss["all_primes"] = bool(ss["w_all_primes"])
    with sb.expander("Step through kA"):
        _seed("w_step", "step_k")
        st.slider("k", 0, WALK_STEPS, key="w_step", help=HELP_STEP)
        ss["step_k"] = int(ss["w_step"])
        c1, c2 = st.columns(2)
        c1.button("Previous", key="w_step_prev", on_click=_step, args=(-1,),
                  disabled=ss["step_k"] == 0, width="stretch")
        c2.button("Next", key="w_step_next", on_click=_step, args=(1,),
                  disabled=ss["step_k"] == WALK_STEPS, width="stretch")


def selection(marks: list[dict]) -> dict:
    ss = st.session_state
    if ss["mode"] == MODES[0]:
        mP, mQ = marks[ss["kP"]], marks[ss["kQ"]]
        return {"free": False, "tP": mP["t"], "tQ": mQ["t"],
                "P": mP["xyz"], "Q": mQ["xyz"], "kP": mP["k"], "kQ": mQ["k"],
                "left": mP["name"], "right": mQ["name"]}
    tP = (float(ss["sP"]) * math.pi) % TAU
    tQ = (float(ss["sQ"]) * math.pi) % TAU
    P = _vec(sm.seam(tP))
    Q = _vec(sm.seam(tQ))
    return {"free": True, "tP": tP, "tQ": tQ, "P": P, "Q": Q, "kP": None, "kQ": None,
            "left": "P", "right": "Q"}


# ---------------------------------------------------------------------------
# Points to draw: the eight marks merged with the role points P, Q, R, P + Q
# ---------------------------------------------------------------------------


def _entries(marks: list[dict], roles: dict) -> list[dict]:
    entries = [{"xyz": np.asarray(m["xyz"]), "name": m["name"], "roles": []} for m in marks]
    for role in ROLES:
        xyz = roles.get(role)
        if xyz is None:
            continue
        v = np.asarray(xyz, dtype=float)
        target = None
        for e in entries:
            tol = NAME_TOL if e["name"] is not None else SAME_TOL
            if np.linalg.norm(e["xyz"] - v) <= tol:
                target = e
                break
        if target is None:
            entries.append({"xyz": v, "name": None, "roles": [role]})
        else:
            target["roles"].append(role)
    return entries


def _entry_label(entry: dict, show_names: bool) -> str:
    parts = list(entry["roles"])
    if show_names and entry["name"] is not None:
        parts.append(entry["name"])
    return " = ".join(parts)


def _crossing_label(xyz, sel: dict, res: dict, marks: list[dict]) -> str:
    v = np.asarray(xyz, dtype=float)
    parts = []
    if np.linalg.norm(v - np.array([0.0, -1.0, 0.0])) <= SAME_TOL:
        parts.append("S")
    for role, point in (("P", sel["P"]), ("Q", sel["Q"]), ("R", res.get("R"))):
        if point is not None and np.linalg.norm(v - np.asarray(point)) <= SAME_TOL:
            parts.append(role)
    name = name_of(v, marks)
    if name is not None and name != "S":
        parts.append(name)
    return " = ".join(parts) if parts else f"t = {_num(param_of(v) / math.pi, 4)}\u03c0"


# ---------------------------------------------------------------------------
# The ball (3D)
# ---------------------------------------------------------------------------


SCENE_PLOT_JS = """
// One saved view per scene ("ball", "shadow-cubic", ...): a camera, and the equal
// aspect ratio that an orthographic zoom changes. A view applies only to its own
// revision; a preset or reset advances the revision and so supplies its camera once.
const views = new Map();
const xyz = (v, k) => ({x: v[0] * k, y: v[1] * k, z: v[2] * k});
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]];
// Set a scene's camera and equal aspect ratio from a preset at width / height `ratio`.
function applyPreset(scene, preset, ratio) {
    if (!preset || !(ratio > 0)) return false;
    const roll = preset.rolls[ratio >= 1 ? 'landscape' : 'portrait'];
    if (preset.kind === 'perspective') {
        const fit = preset.frame === 'construction'
            ? frameConstruction(roll, ratio, preset.ball, preset.fovy)
            : fitPerspective(roll, ratio, preset.fill, preset.fovy, preset.steps);
        const k = preset.unit * preset.scale;
        scene.camera = {eye: xyz(fit.eye, k), center: xyz(fit.target, k),
                        up: xyz(roll.up, 1), projection: {type: 'perspective'}};
        scene.aspectratio = {x: preset.scale, y: preset.scale, z: preset.scale};
    } else {
        const s = preset.fill / preset.unit *
            Math.min(1 / roll.half_up, ratio / roll.half_right);
        const k = preset.unit * s;
        scene.camera = {eye: xyz(roll.eye, k), center: xyz(roll.target, k),
                        up: xyz(roll.up, 1), projection: {type: 'orthographic'}};
        scene.aspectratio = {x: s, y: s, z: s};
    }
    scene.aspectmode = 'manual';
    return true;
}
// The Free framing of shadow_scene.frame_construction: the ball's diameter a fixed
// fraction of the height, its centre at roll.at (x, y in -1..1).
function frameConstruction(roll, ratio, fraction, fovy) {
    const v = roll.dir, up = roll.up, right = cross(v.map(c => -c), up);
    const tanV = Math.tan(fovy * Math.PI / 360);
    const dist = 1 / (fraction * tanV);
    const [bx, by] = roll.at;
    const eye = v.map((c, j) => dist * c - bx * dist * tanV * ratio * right[j]
                                - by * dist * tanV * up[j]);
    return {eye, target: eye.map((c, j) => c - dist * v[j])};
}
// The perspective fit of shadow_scene.fit_perspective: the smallest eye distance that keeps
// every point within `fill` of the field of view, then centre the projected bounds.
function fitPerspective(roll, ratio, fill, fovy, preset_steps) {
    const v = roll.dir, up = roll.up, right = cross(v.map(c => -c), up);
    const tanV = Math.tan(fovy * Math.PI / 360) * fill, tanH = tanV * ratio;
    let target = roll.target.slice();
    const distance = t => {
        let D = -Infinity;
        const rows = roll.points.map(p => {
            const rel = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
            const row = [dot(rel, right), dot(rel, up), dot(rel, v)];
            D = Math.max(D, row[2] + Math.abs(row[0]) / tanH, row[2] + Math.abs(row[1]) / tanV);
            return row;
        });
        return [D, rows];
    };
    for (let i = 0; i < preset_steps; i++) {
        const [D, rows] = distance(target);
        const px = rows.map(r => r[0] / (D - r[2])), py = rows.map(r => r[1] / (D - r[2]));
        const cx = (Math.max(...px) + Math.min(...px)) / 2 * D;
        const cy = (Math.max(...py) + Math.min(...py)) / 2 * D;
        target = target.map((c, j) => c + right[j] * cx + up[j] * cy);
    }
    const [D] = distance(target);
    return {eye: target.map((c, j) => c + v[j] * D), target};
}
export default function ({parentElement, data}) {
    const graph = parentElement.querySelector('.scene-plot');
    const view = data.view;
    graph.dataset.view = view;
    graph.setAttribute('aria-label', data.label);
    const figure = JSON.parse(data.figure);
    const scene = figure.layout.scene;
    const revision = scene.uirevision;
    const saved = views.get(view);
    let applied = false;
    if (saved?.revision === revision) {
        scene.camera = structuredClone(saved.camera);
        if (saved.aspectratio) {
            scene.aspectmode = 'manual';
            scene.aspectratio = structuredClone(saved.aspectratio);
        }
    } else {
        // Apply the preset at this scene's own width / height: choose the roll
        // (landscape or portrait) and fit its objects with the calibrated unit.
        const margin = figure.layout.margin ?? {};
        applyPreset(scene, figure.layout.meta?.preset, parentElement.clientWidth /
            (figure.layout.height - (margin.t ?? 0) - (margin.b ?? 0)));
        views.set(view, {revision, camera: structuredClone(scene.camera),
                         aspectratio: structuredClone(scene.aspectratio)});
        applied = true;
    }
    Plotly.react(graph, figure.data, figure.layout, data.config);
    // The legend can take more room than the margin (narrow pages): refit once to the
    // plotting area Plotly actually drew, keeping the same preset and revision.
    const size = graph._fullLayout?._size;
    if (applied && size?.w > 0 && size?.h > 0) {
        const fitted = structuredClone(scene);
        if (applyPreset(fitted, figure.layout.meta?.preset, size.w / size.h)) {
            Plotly.relayout(graph, {'scene.camera': fitted.camera,
                                    'scene.aspectratio': fitted.aspectratio});
            views.set(view, {revision, camera: structuredClone(fitted.camera),
                             aspectratio: structuredClone(fitted.aspectratio)});
        }
    }
    graph.dataset.revision = revision;
    const rememberCamera = event => {
        const camera = event['scene.camera'];
        const ratio = event['scene.aspectratio'];
        if (!camera && !ratio) return;
        const previous = views.get(view)?.revision === revision ? views.get(view) : undefined;
        views.set(view, {
            revision,
            camera: structuredClone(camera ?? previous?.camera ?? graph.layout.scene.camera),
            aspectratio: structuredClone(
                ratio ?? previous?.aspectratio ?? graph.layout.scene.aspectratio),
        });
    };
    graph.on('plotly_relayout', rememberCamera);
    let width = parentElement.clientWidth;
    const observer = new ResizeObserver(entries => {
        const nextWidth = entries[0].contentRect.width;
        if (nextWidth > 0 && nextWidth !== width && graph.isConnected) {
            width = nextWidth;
            Plotly.relayout(graph, {width});
        }
    });
    observer.observe(parentElement);
    return () => {
        observer.disconnect();
        graph.removeListener('plotly_relayout', rememberCamera);
        if (!graph.isConnected) Plotly.purge(graph);
    };
}
"""


@st.cache_resource
def _scene_component(js: str):
    """Keep keyed 3D charts across data updates; serve the installed bundle locally.

    In Streamlit 1.54, st.plotly_chart hashes the figure even with a key and
    on_select enabled. A v2 component has stable identity and lets the public
    Plotly relayout event retain the camera without a server rerun on rotation.
    The ball and each shadow set-up use their own key and their own saved view.
    """
    return components.component(
        "scene_plot", html='<div class="scene-plot"></div>',
        js=get_plotlyjs() + "\n" + js, isolate_styles=False)


def show_scene(figure_json: str, view: str, label: str, height: int) -> None:
    _scene_component(SCENE_PLOT_JS)(
        data={"figure": figure_json, "config": PLOT_CONFIG, "view": view, "label": label},
        key=view, height=height)


def _line3d(pts, color, width, name, dash="solid", legend=False, opacity=1.0):
    pts = np.asarray(pts, dtype=np.float32)   # drawing precision only; halves the payload
    return go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
                        line=dict(color=color, width=width, dash=dash), opacity=opacity,
                        name=name, showlegend=legend, hoverinfo="skip")


def ball_camera(ratio: float = sc.DEFAULT_RATIO) -> dict:
    """The ball's default orthographic camera, its zoom and the preset the page refits.

    The page sets the zoom so that the ball's diameter is BALL_FILL of the scene's
    smaller side (the unit for the ranges +-BALL_RANGE is 1 / (2 BALL_RANGE), as
    calibrated for the shadow scenes).
    """
    el, az = math.radians(ELEVATION_DEG), math.radians(AZIMUTH_DEG)
    view = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    unit = 1.0 / (2.0 * BALL_RANGE)
    roll = {"eye": [6.0 * c for c in view], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
            "half_up": 1.0, "half_right": 1.0}
    scale = BALL_FILL / unit * min(1.0, ratio)
    k = unit * scale
    return {"camera": {"eye": dict(zip("xyz", (k * c for c in roll["eye"]))),
                       "center": {"x": 0.0, "y": 0.0, "z": 0.0},
                       "up": {"x": 0.0, "y": 0.0, "z": 1.0},
                       "projection": {"type": "orthographic"}},
            "aspectratio": {"x": scale, "y": scale, "z": scale},
            "spec": {"kind": "orthographic", "unit": unit, "fill": BALL_FILL,
                     "rolls": {"landscape": roll, "portrait": roll}}}


def ball_figure(marks: list[dict], sel: dict, res: dict, show_names: bool,
                show_circle: bool, show_arc: bool, rev: int,
                surfaces: tuple[str, ...] = ("sphere",)) -> go.Figure:
    fig = go.Figure()
    # Translucent surfaces first, the gold seam above them.
    for name in sc.SURFACES:
        if name in surfaces:
            fig.add_trace(sc.surface_trace(name))
    a = np.linspace(0.0, TAU, 181)
    zero = np.zeros_like(a)
    for circle in (np.c_[np.cos(a), np.sin(a), zero], np.c_[np.cos(a), zero, np.sin(a)],
                   np.c_[zero, np.cos(a), np.sin(a)]):
        fig.add_trace(_line3d(circle, MUTED, 1.5, "Great circle", opacity=0.35))
    fig.add_trace(_line3d([[0, -BALL_RANGE, 0], [0, BALL_RANGE, 0]], MUTED, 3,
                          "Axis SO", dash="dash", legend=True))
    fig.add_trace(_line3d(seam_loop(), GOLD, 6, "Seam", legend=True))

    ok = res["error"] is None
    if ok and show_circle:
        fig.add_trace(_line3d(res["circle"], ACC, 4, "Cutting circle", legend=True))
    if ok and show_arc:
        fig.add_trace(_line3d(res["arc"], ACC, 4, "Half-turn", dash="dot", legend=True))
    if ok:
        h = np.asarray(res["hit_xyz"])
        fig.add_trace(go.Scatter3d(
            x=h[:, 0], y=h[:, 1], z=h[:, 2], mode="markers", name="Crossings",
            marker=dict(symbol="circle-open", size=11, color=ACC, line=dict(width=2, color=ACC)),
            hovertext=[f"crossing, multiplicity {m}" for m in res["hit_m"]],
            hoverinfo="text", showlegend=True))

    roles = {"P": sel["P"], "Q": sel["Q"]}
    if ok:
        roles["R"], roles["P + Q"] = res["R"], res["sum"]
    for role, xyz in roles.items():
        style = ROLE_STYLE[role]
        fig.add_trace(go.Scatter3d(
            x=[xyz[0]], y=[xyz[1]], z=[xyz[2]], mode="markers", name=ROLE_LEGEND[role],
            marker=dict(symbol=style["symbol"], size=style["size"] * 0.7, color=style["color"],
                        line=dict(width=2, color=style["line"])),
            hovertext=[f"{role}: {fmt_xyz(xyz, 4)}"], hoverinfo="text", showlegend=True))

    m = np.array([mk["xyz"] for mk in marks])
    fig.add_trace(go.Scatter3d(
        x=m[:, 0], y=m[:, 1], z=m[:, 2], mode="markers", name="Marks kA",
        marker=dict(size=4, color=INK), showlegend=False, hoverinfo="text",
        hovertext=[f"{mk['name']}: {fmt_xyz(mk['xyz'], 4)}" for mk in marks]))
    for k, symbol, label in ((4, "circle-open", "S (pinhole)"), (0, "diamond-open", "O (identity)")):
        xyz = marks[k]["xyz"]
        fig.add_trace(go.Scatter3d(
            x=[xyz[0]], y=[xyz[1]], z=[xyz[2]], mode="markers", name=label,
            marker=dict(symbol=symbol, size=9, color=INK, line=dict(width=2, color=INK)),
            hovertext=[label], hoverinfo="text", showlegend=False))

    # Pixel offsets and opaque text boxes stay legible in front of the seam,
    # including marks on the far side of the sphere. Leaders identify the point.
    annotations = []
    for i, entry in enumerate(_entries(marks, roles)):
        label = _entry_label(entry, show_names)
        if not label:
            continue
        x, y, z = entry["xyz"]
        ax, ay = ((28, -30), (34, -22), (32, 24), (28, 32),
                  (-28, 32), (-34, 22), (-32, -24), (-28, -32))[i % 8]
        annotations.append(dict(
            x=float(x), y=float(y), z=float(z), text=label,
            ax=ax, ay=ay, showarrow=True, arrowhead=0, arrowwidth=1,
            arrowcolor=MUTED, standoff=8, bgcolor=HALO, borderpad=3,
            font=dict(color=INK, size=13), captureevents=False))

    axis = dict(visible=False, range=[-BALL_RANGE, BALL_RANGE])
    camera = ball_camera()
    fig.update_layout(
        height=BALL_HEIGHT,
        # The extra surfaces add long legend entries: keep them below the scene.
        margin=dict(l=0, r=0, t=0, b=BALL_MARGIN + 46 * (len(set(surfaces) - {"sphere"}) > 0)),
        paper_bgcolor=BG, font=dict(color=INK, size=13),
        uirevision=f"ball-{rev}", meta={"preset": camera["spec"]},
        legend=dict(orientation="h", x=0.0, y=0.0, xanchor="left", yanchor="top",
                    bgcolor="rgba(14,17,23,0.75)", font=dict(size=12, color=INK)),
        scene=dict(
            xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="manual",
            aspectratio=camera["aspectratio"], bgcolor=BG, annotations=annotations,
            camera=camera["camera"], uirevision=f"ball-{rev}",
        ),
    )
    return fig


def ball_results(marks: list[dict], sel: dict, res: dict) -> None:
    ok = res["error"] is None
    edw = res["edwards"]

    def show(v):
        n = name_of(v, marks)
        return n if n is not None else fmt_xyz(v)

    if ok:
        st.markdown(f"### {sel['left']} + {sel['right']} = {show(res['sum'])}")
    else:
        st.markdown(f"### {sel['left']} + {sel['right']}")
        st.warning(MSG_UNRESOLVED)
        st.caption(res["error"])

    def row(label, v):
        if v is None:
            return f"| {label} | \u2014 | \u2014 |"
        n = name_of(v, marks)
        return f"| {label} | {n if n is not None else chr(0x2014)} | {fmt_xyz(v)} |"

    lines = ["| | Mark | Coordinates (x, y, z) |", "|:--|:--|:--|",
             row("P", sel["P"]), row("Q", sel["Q"])]
    if ok:
        lines += [row("R, fourth crossing", res["R"]), row("P + Q, half-turn of R", res["sum"])]
    lines.append(row("P + Q, Edwards formula", edw))
    st.markdown("\n".join(lines))
    if sel["free"]:
        st.caption(f"t of P = {_num(sel['tP'] / math.pi, 4)}\u03c0, "
                   f"t of Q = {_num(sel['tQ'] / math.pi, 4)}\u03c0.")
    if res["edwards_error"]:
        st.caption(f"Edwards formula: {res['edwards_error']}")

    if ok:
        if edw is not None:
            gap = float(np.linalg.norm(np.asarray(res["sum"]) - np.asarray(edw)))
            st.markdown(f"Discrepancy between the two sums (Euclidean): **{_sci(gap)}**")
        st.markdown("Plane through S, P and Q: " + fmt_plane(res["normal"], res["offset"]))
        crossings = [f"{_crossing_label(x, sel, res, marks)} \u00d7{m}"
                     for x, m in zip(res["hit_xyz"], res["hit_m"])]
        st.markdown("Crossings with the seam: " + ", ".join(crossings) + ".")
        st.caption(f"Numerical error estimate of the cut: parameter bracket {_sci(res['perr'])}, "
                   f"plane residual {_sci(res['pres'])}.")
        if any(m > 1 for m in res["hit_m"]):
            st.info(MSG_REPEATED)


def tab_ball(marks: list[dict], sel: dict) -> None:
    ss = st.session_state
    res = ball_pair(sel["tP"], sel["tQ"], sel["P"], sel["Q"])
    col_plot, col_res = st.columns([3, 2])
    with col_plot:
        rev = ss["ball_rev"]
        surfaces = tuple(name for name in sc.SURFACES if ss[f"surf_{name}"])
        fig = ball_figure(marks, sel, res, ss["labels"], ss["show_circle"], ss["show_arc"], rev,
                          surfaces)
        show_scene(fig.to_json(), "ball", "The ball", BALL_HEIGHT)
        for text in CAP_BALL:
            st.caption(text)
        if {"cylinder1", "cylinder2"} & set(surfaces):
            st.caption(sc.NOTE_SURFACES)
    with col_res:
        ball_results(marks, sel, res)
        with st.expander("How the addition works"):
            st.markdown(HOW_BALL)


# ---------------------------------------------------------------------------
# Shadows (2D)
# ---------------------------------------------------------------------------


def _figure_2d(window, xtitle: str, ytitle: str, uirev: str, height: int,
               equal: bool = False) -> go.Figure:
    (x0, x1), (y0, y1) = window
    fig = go.Figure()
    axis = dict(showgrid=False, zeroline=True, zerolinecolor=GRID, zerolinewidth=1,
                showline=True, linecolor=GRID, ticks="outside", tickcolor=GRID,
                tickfont=dict(color=MUTED, size=11), title_font=dict(color=INK, size=12))
    fig.update_layout(height=height, margin=dict(l=50, r=12, t=30, b=44),
                      paper_bgcolor=BG, plot_bgcolor=BG,
                      legend=dict(orientation="h", x=1.0, y=1.0, xanchor="right",
                                  yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                                  font=dict(size=10, color=INK)),
                      uirevision=uirev, font=dict(color=INK), hovermode="closest")
    fig.update_xaxes(range=[x0, x1], title_text=xtitle, **axis)
    fig.update_yaxes(range=[y0, y1], title_text=ytitle, **axis)
    if equal:
        fig.update_xaxes(constrain="domain")
        fig.update_yaxes(constrain="domain")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _line_points(coef, window):
    """Two far points of the line a U + b V + c = 0, or None for the line at infinity."""
    a, b, c = coef
    (x0, x1), (y0, y1) = window
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = CLIP * (x1 - x0) / 2, CLIP * (y1 - y0) / 2
    if math.hypot(a, b) <= 1e-12 * max(1.0, abs(c)):
        return None
    if abs(b) * hy >= abs(a) * hx:
        xs = np.array([cx - hx, cx + hx])
        ys = -(a * xs + c) / b
    else:
        ys = np.array([cy - hy, cy + hy])
        xs = -(b * ys + c) / a
    return xs, ys


def _add_curve(fig: go.Figure, parts: tuple[np.ndarray, np.ndarray]) -> None:
    """The projected curve: forward portions solid, backward portions dashed, same red."""
    for xy, dash, name in zip(parts, ("solid", "dash"), ("forward", "backward")):
        xy = np.asarray(xy, dtype=np.float32)   # drawing precision only; halves the payload
        if not np.isfinite(xy).any():
            continue
        fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", connectgaps=False,
                                 line=dict(color=RED, width=2.4, dash=dash), hoverinfo="skip",
                                 name=name, showlegend=True, legendgroup=name))


def _add_line(fig: go.Figure, coef, window, color=ACC, dash="dash", width=1.6) -> bool:
    """Draw a line; return False when it is the line at infinity."""
    seg = _line_points(coef, window)
    if seg is None:
        return False
    fig.add_trace(go.Scatter(x=seg[0], y=seg[1], mode="lines", hoverinfo="skip",
                             line=dict(color=color, width=width, dash=dash)))
    return True


def _add_points(fig: go.Figure, screen: str, entries: list[dict], show_names: bool,
                window) -> list[tuple[str, str]]:
    """Draw roles and marks; return (role, 'outside' or 'infinite') for hidden roles."""
    xy, ok = _project(screen, [e["xyz"] for e in entries])
    status = []
    for role in ROLES:
        idx = [i for i, e in enumerate(entries) if role in e["roles"]]
        if not idx:
            continue
        i = idx[0]
        if not ok[i]:
            status.append((role, "infinite"))
            continue
        if not _inside(xy[i], window):
            status.append((role, "outside"))
        style = ROLE_STYLE[role]
        is_limit = screen == "cubic" and entries[i]["name"] == "S"
        fig.add_trace(go.Scatter(
            x=[xy[i, 0]], y=[xy[i, 1]], mode="markers", name=role,
            marker=dict(symbol="circle-open" if is_limit else style["symbol"],
                        size=style["size"], color=style["color"],
                        line=dict(width=2, color=style["line"])),
            hovertext=[f"{role}: ({_num(xy[i, 0], 4)}, {_num(xy[i, 1], 4)})"],
            hoverinfo="text"))
    # On the cubic screen S has only a limiting image at (0, 0): a hollow marker,
    # always labelled, never a projection of its own.
    limit = [i for i, e in enumerate(entries)
             if screen == "cubic" and e["name"] == "S" and ok[i]]
    idx = [i for i, e in enumerate(entries)
           if e["name"] is not None and ok[i] and i not in limit]
    if idx:
        fig.add_trace(go.Scatter(
            x=xy[idx, 0], y=xy[idx, 1], mode="markers", name="Marks",
            marker=dict(size=6, color=INK), hoverinfo="text",
            hovertext=[f"{entries[i]['name']}: ({_num(xy[i, 0], 4)}, {_num(xy[i, 1], 4)})"
                       for i in idx]))
    if limit:
        fig.add_trace(go.Scatter(
            x=[0.0], y=[0.0], mode="markers", name="Limit at S", hoverinfo="text",
            hovertext=["limit at S: (0, 0)"],
            marker=dict(size=9, symbol="circle-open", color=INK, line=dict(width=2))))
    groups: dict = {}
    for i, e in enumerate(entries):
        text = _entry_label(e, show_names)
        if i in limit:
            text = " = ".join(list(e["roles"]) + ["limit at S"])
        if not ok[i] or not text:
            continue
        key = (round(float(xy[i, 0]), 6), round(float(xy[i, 1]), 6))
        groups.setdefault(key, [xy[i], []])[1].append(text)
    if groups:
        pts = np.array([g[0] for g in groups.values()])
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode="text", textposition=label_positions(pts, window),
            text=[", ".join(g[1]) for g in groups.values()],
            textfont=dict(color=INK, size=12, shadow=TEXT_HALO), hoverinfo="skip"))
    return status


def label_positions(pts: np.ndarray, window) -> list[str]:
    """Labels to the right of their points, or to the left in the right fifth of the window."""
    (x0, x1), _ = window
    edge = x1 - 0.2 * (x1 - x0)
    return ["top left" if x > edge else "top right" for x in np.asarray(pts)[:, 0]]


def _legend_curves_only(fig: go.Figure) -> go.Figure:
    """Keep the small legend of a 2D plot to the solid and dashed curve styles."""
    for trace in fig.data:
        if trace.legendgroup not in ("forward", "backward"):
            trace.showlegend = False
    return fig


def _status_messages(status: list[tuple[str, str]]) -> list[str]:
    msgs = []
    for kind, many, one in (("outside", MSG_OUTSIDE, MSG_OUTSIDE_ONE),
                            ("infinite", MSG_INFINITE, MSG_INFINITE_ONE)):
        names = [role for role, s in status if s == kind]
        if names:
            msgs.append((one if len(names) == 1 else many).format(names=join_names(names)))
    return msgs


def _s_roles(sel: dict, geo: dict) -> dict:
    roles = {"P": sel["P"], "Q": sel["Q"]}
    if geo["error"] is None:
        roles["R"], roles["P + Q"] = geo["R"], geo["sum"]
    return roles


def _extra_params(sel: dict, hits: dict) -> tuple[float, ...]:
    extra = [sel["tP"], sel["tQ"]] + list(hits.get("hit_t", []))
    if hits.get("sum") is not None:
        extra.append(param_of(hits["sum"]))
    return tuple(sorted(set(round(t, 15) for t in extra)))


def centre_figure(marks, sel, cen, show_names, uirev, height=400, show_line=True):
    window = WINDOWS["centre"]
    fig = _figure_2d(window, "u = y/x", "v = z/x", uirev, height)
    for level in (-1.0, 1.0):
        _add_line(fig, (0.0, 1.0, -level), window, color=GRID, dash="dot", width=1.0)
    _add_curve(fig, shadow_curve("centre", _extra_params(sel, cen)))
    at_infinity = False
    if cen["error"] is None:
        coef = _plane_line(cen["normal"], cen["offset"], "centre")
        if coef is not None and show_line:
            at_infinity = not _add_line(fig, coef, window)
        hxy, hok = _project("centre", cen["hit_xyz"])
        if hok.any():
            fig.add_trace(go.Scatter(
                x=hxy[hok, 0], y=hxy[hok, 1], mode="markers", name="Crossings",
                marker=dict(symbol="circle-open", size=15, color=ACC, line=dict(width=2)),
                hovertext=[f"crossing, multiplicity {m}"
                           for m, k in zip(cen["hit_m"], hok) if k],
                hoverinfo="text"))
    status = _add_points(fig, "centre", _entries(marks, {"P": sel["P"], "Q": sel["Q"]}),
                         show_names, window)
    return _legend_curves_only(fig), status, at_infinity


def cubic_figure(marks, sel, geo, show_names, window, uirev, height, show_line=True,
                 show_flip=True):
    fig = _figure_2d(window, "X", "Y", uirev, height)
    _add_curve(fig, shadow_curve("cubic", _extra_params(sel, geo)))
    at_infinity = False
    roles = _s_roles(sel, geo)
    if geo["error"] is None:
        coef = _plane_line(geo["normal"], geo["offset"], "cubic")
        if coef is not None and show_line:
            at_infinity = not _add_line(fig, coef, window)
        rs, ok = _project("cubic", [geo["R"], geo["sum"]])
        if show_flip and ok.all() and np.linalg.norm(rs[0] - rs[1]) > 1e-9:
            fig.add_trace(go.Scatter(x=rs[:, 0], y=rs[:, 1], mode="lines", hoverinfo="skip",
                                     line=dict(color=ACC, width=1.2, dash="dot")))
            fig.add_annotation(x=rs[1, 0], y=rs[1, 1], ax=rs[0, 0], ay=rs[0, 1],
                               xref="x", yref="y", axref="x", ayref="y", text="",
                               showarrow=True, arrowhead=3, arrowsize=1.2,
                               arrowwidth=1.4, arrowcolor=ACC, standoff=6)
    status = _add_points(fig, "cubic", _entries(marks, roles), show_names, window)
    return _legend_curves_only(fig), status, at_infinity


def sensor_figure(marks, sel, geo, show_names, uirev, height=400, show_line=True,
                  show_flip=True):
    window = WINDOWS["sensor"]
    fig = _figure_2d(window, "a = x/(1 + y)", "b = z/(1 + y)", uirev, height, equal=True)
    _add_line(fig, (1.0, 1.0, 0.0), window, color=GRID, dash="dot", width=1.0)  # b = -a
    _add_curve(fig, shadow_curve("sensor", _extra_params(sel, geo)))
    at_infinity = False
    roles = _s_roles(sel, geo)
    if geo["error"] is None:
        coef = _plane_line(geo["normal"], geo["offset"], "sensor")
        if coef is not None and show_line:
            at_infinity = not _add_line(fig, coef, window)
        rxy, rok = _project("sensor", [geo["R"]])
        if show_flip and rok[0] and np.linalg.norm(rxy[0]) > 1e-9:
            # The half-turn about SO keeps y and turns (x, z), hence turns (a, b)
            # about the centre of the picture by the same angle, 0 to -pi.
            theta = np.linspace(0.0, -math.pi, 96)
            a0, b0 = rxy[0]
            arc_a = np.cos(theta) * a0 + np.sin(theta) * b0
            arc_b = -np.sin(theta) * a0 + np.cos(theta) * b0
            fig.add_trace(go.Scatter(x=arc_a, y=arc_b, mode="lines", hoverinfo="skip",
                                     line=dict(color=ACC, width=1.4, dash="dot")))
    status = _add_points(fig, "sensor", _entries(marks, roles), show_names, window)
    return _legend_curves_only(fig), status, at_infinity


def _show_messages(status, at_infinity: bool, error: str | None) -> None:
    if error is not None:
        st.warning(MSG_UNRESOLVED)
    if at_infinity:
        st.caption(MSG_LINE_AT_INFINITY)
    for msg in _status_messages(status):
        st.caption(msg)


MSG_OMITTED = "omitted in 3D: {names}"


def omitted_in_3d(setup: str, marks: list[dict], sel: dict, geo: dict) -> list[str]:
    """Selected points whose images are backward, hence hidden by Forward projections only."""
    points = sc.scene_points(setup, marks, sel, geo)
    return [" = ".join(e["roles"] + ([e["name"]] if e["name"] else []))
            for e in sc.role_order(points) if e["roles"] and e["backward"]]


def _label_omitted(fig: go.Figure, names: list[str]) -> None:
    if names:
        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, xanchor="left",
                           yanchor="top", showarrow=False, bgcolor=HALO,
                           text=MSG_OMITTED.format(names="; ".join(names)),
                           font=dict(color=INK, size=11))


def flat_plots(marks: list[dict], sel: dict, geo: dict, cen: dict, compact: bool) -> None:
    """The 2D plot of the selected set-up: compact beside the scene, or with more room.

    It always shows the complete projection; beside a forward-only 3D scene it names
    the selected images that the scene omits.
    """
    ss = st.session_state
    setup, view = ss["setup"], ss["shadow_view"]
    omitted = (omitted_in_3d(setup, marks, sel, geo)
               if compact and ss["forward_only"] else [])
    rev = ss[f"plot_rev_{setup}"]
    show, line = ss["labels"], ss["cut_plane"]
    flip = ss["flip"]
    tag = f"{setup}-{view}-{rev}"
    height = 340 if compact else 560
    if setup == "centre":
        fig, status, at_inf = centre_figure(marks, sel, cen, show, f"ref-{tag}", height, line)
        _label_omitted(fig, omitted)
        main_col, side_col = (st.container(), st.container()) if compact else st.columns([3, 2])
        with main_col:
            st.plotly_chart(fig, key=f"ref-{tag}", theme=None, config=PLOT_CONFIG)
        with side_col:
            st.caption(CAP_CENTRE)
            if cen["error"] is None:
                total = sum(cen["hit_m"])
                st.caption(f"This sheet meets the seam in {total} real points, "
                           f"counted with multiplicity.")
                antipodal = (np.linalg.norm(np.asarray(sel["P"]) + np.asarray(sel["Q"]))
                             <= NAME_TOL)
                equatorial = abs(abs(cen["normal"][2]) - 1.0) <= 1e-12
                if antipodal and equatorial:
                    st.caption(MSG_RAYS)
            _show_messages(status, at_inf, cen["error"])
    elif setup == "cubic":
        fig, status, at_inf = cubic_figure(marks, sel, geo, show, WINDOWS["cubic"],
                                           f"ref-{tag}", height, line, flip)
        near, _, _ = cubic_figure(marks, sel, geo, show, NEAR_ORIGIN, f"near-{tag}",
                                  240 if compact else 320, line, flip)
        near.update_layout(showlegend=False)
        _label_omitted(fig, omitted)
        main_col, side_col = (st.container(), st.container()) if compact else st.columns([3, 2])
        with main_col:
            st.plotly_chart(fig, key=f"ref-{tag}", theme=None, config=PLOT_CONFIG)
        with side_col:
            st.markdown("*Near the origin*")
            st.plotly_chart(near, key=f"near-{tag}", theme=None, config=PLOT_CONFIG)
            st.caption(CAP_CUBIC)
            _show_messages(status, at_inf, geo["error"])
    else:
        fig, status, at_inf = sensor_figure(marks, sel, geo, show, f"ref-{tag}", height, line,
                                            flip)
        _label_omitted(fig, omitted)
        main_col, side_col = (st.container(), st.container()) if compact else st.columns([3, 2])
        with main_col:
            st.plotly_chart(fig, key=f"ref-{tag}", theme=None, config=PLOT_CONFIG)
        with side_col:
            st.caption(CAP_SENSOR)
            _show_messages(status, at_inf, geo["error"])


def scene_options() -> tuple:
    """Display options of the 3D scene, as hashable sorted pairs."""
    ss = st.session_state
    setup = ss["setup"]
    options = {
        "rays": ss["rays"], "lamp_plane": ss["lamp_plane"], "screen_fill": ss["screen_fill"],
        "cutting_plane": ss["cut_plane"], "half_turn": ss["flip"] and setup != "centre",
        "forward_only": ss["forward_only"], "labels": ss["labels"],
        "lamp_view": ss[f"cam_preset_{setup}"] == "lamp",
        "construction": ss[f"cam_preset_{setup}"] == "free",
    }
    return tuple(sorted(options.items()))


def tab_shadows(marks: list[dict], sel: dict) -> None:
    ss = st.session_state
    setup = ss["setup"]
    geo = ball_pair(sel["tP"], sel["tQ"], sel["P"], sel["Q"])
    cen = centre_pair(sel["tP"], sel["tQ"])
    st.markdown(f"**{EQUATION[setup]}**")
    if ss["shadow_view"] == "3D":
        col_scene, col_ref = st.columns([3, 2])
        with col_scene:
            revision = f"shadow-{setup}-{ss[f'cam_rev_{setup}']}"
            figure, notes = scene_data(setup, sel["tP"], sel["tQ"], tuple(sel["P"]),
                                       tuple(sel["Q"]), scene_options(),
                                       ss[f"cam_preset_{setup}"], revision)
            show_scene(figure, f"shadow-{setup}", f"Shadow scene: {sc.SETUP_LABELS[setup]}",
                       SCENE_HEIGHT)
            for note in notes:
                st.caption(note)
        with col_ref:
            flat_plots(marks, sel, geo, cen, compact=True)
    else:
        flat_plots(marks, sel, geo, cen, compact=False)
    with st.expander("How the shadows work"):
        st.markdown(HOW_SHADOWS)


# ---------------------------------------------------------------------------
# Modulo p
# ---------------------------------------------------------------------------


def grid_figure(p: int, data: dict, roles: dict, show_names: bool,
                walk: list[tuple[int, int, int]] | None = None) -> go.Figure:
    """The p x p grid, its solutions and roles; `walk` = the points O, ..., kA visited."""
    fig = go.Figure()
    size = max(4.0, 15.0 - p / 4.0)
    if p <= SITE_LIMIT:
        gx, gy = np.meshgrid(np.arange(p), np.arange(p))
        fig.add_trace(go.Scatter(
            x=gx.ravel(), y=gy.ravel(), mode="markers", hoverinfo="skip", name="Sites",
            marker=dict(size=max(3.0, size * 0.45), color=BG,
                        line=dict(width=1, color=MUTED))))
    pts = data["points"]
    fig.add_trace(go.Scatter(
        x=pts[:, 0], y=pts[:, 1], mode="markers", name="Solutions",
        marker=dict(size=size, color=GOLD), hoverinfo="text",
        hovertext=[f"({x}, {y}), z = {z}" for x, y, z in pts]))
    for role, xy in roles.items():
        style = ROLE_STYLE[role]
        fig.add_trace(go.Scatter(
            x=[xy[0]], y=[xy[1]], mode="markers", name=role, hoverinfo="text",
            hovertext=[f"{role}: ({xy[0]}, {xy[1]}), z = {xy[2]}"],
            marker=dict(size=size + 10, symbol=f"{style['symbol'].split('-')[0]}-open",
                        color=style["color"], line=dict(width=2.5, color=style["color"]))))
    texts: dict = {}
    for r in data["labels"]:
        key = (r["xyz"][0], r["xyz"][1])
        texts.setdefault(key, [[], f"{r['k']}A"])
    for role, xy in roles.items():
        texts.setdefault((xy[0], xy[1]), [[], None])[0].append(role)
    pos, lab = [], []
    for key, (rl, kA) in texts.items():
        parts = list(rl) + ([kA] if (kA and show_names) else [])
        if parts:
            pos.append(key)
            lab.append(" = ".join(parts))
    if pos:
        fig.add_trace(go.Scatter(
            x=[q[0] for q in pos], y=[q[1] for q in pos], mode="text", text=lab,
            textposition="top right", textfont=dict(color=INK, size=12, shadow=TEXT_HALO),
            hoverinfo="skip"))
    if walk:
        # Visited marks as rings, the current step as a larger ring; no lines between
        # grid sites, which would suggest points in between.
        k = len(walk) - 1
        seen = walk[:-1]
        if seen:
            fig.add_trace(go.Scatter(
                x=[w[0] for w in seen], y=[w[1] for w in seen], mode="markers",
                name="Walk so far", hoverinfo="text",
                hovertext=[f"{j}A: ({w[0]}, {w[1]})" for j, w in enumerate(seen)],
                marker=dict(size=size + 18, symbol="circle-open", color=sc.LAMP,
                            line=dict(width=2, color=sc.LAMP))))
        x, y, _ = walk[-1]
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", name="Step", text=[f"{k}A"],
            textposition="bottom right" if x == 0 else "bottom left",
            textfont=dict(color=sc.LAMP, size=13),
            hovertext=[f"{k}A: ({x}, {y})"], hoverinfo="text",
            marker=dict(size=size + 26, symbol="circle-open", color=sc.LAMP,
                        line=dict(width=3.5, color=sc.LAMP))))
    dtick = 1 if p <= 31 else (5 if p <= 103 else 10)
    axis = dict(range=[-0.8, p - 0.2], dtick=dtick, showgrid=p > SITE_LIMIT,
                gridcolor="#1d232d", zeroline=False, showline=True, linecolor=GRID,
                tickfont=dict(color=MUTED, size=11), title_font=dict(color=INK, size=12))
    fig.update_layout(height=600, margin=dict(l=50, r=20, t=12, b=44), showlegend=False,
                      paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=INK),
                      uirevision=f"grid-{p}")
    fig.update_xaxes(title_text="x", **axis)
    fig.update_yaxes(title_text="y", scaleanchor="x", scaleratio=1, **axis)
    return fig


def tab_modp(marks: list[dict], sel: dict) -> None:
    ss = st.session_state
    p = ss["prime"]
    data = field_data(p)
    labels = data["labels"]

    roles: dict = {}
    added = None
    if not sel["free"]:
        P, Q = labels[sel["kP"]]["xyz"], labels[sel["kQ"]]["xyz"]
        added = field_sum((P[0], P[1]), (Q[0], Q[1]), p)
        roles = {"P": P, "Q": Q}
        if added["error"] is None:
            roles["P + Q"] = added["xyz"]

    col_grid, col_text = st.columns([3, 2])
    with col_grid:
        k = int(ss["step_k"])
        walk = field_walk(p)[:k + 1] if k > 0 else None
        fig = grid_figure(p, data, roles, ss["labels"], walk)
        st.plotly_chart(fig, key=f"grid-{p}", theme=None, config=PLOT_CONFIG)
        st.caption(CAP_MOD[0])
        st.caption(CAP_MOD[1])
        st.caption(CAP_MOD[2].format(r=data["root"]))
    with col_text:
        st.markdown(f"#### Modulo {p}")
        if walk:
            x, y, _ = walk[-1]
            if k == WALK_STEPS:
                st.markdown(MSG_STEP_CLOSED.format(x=x, y=y))
            elif k == 1:
                st.markdown(MSG_STEP_ONE.format(x=x, y=y))
            else:
                st.markdown(MSG_STEP.format(k=k, x=x, y=y, name=labels[k]["name"]))
            if not data["exhaust"]:
                st.caption(MSG_STEP_PART)
        st.markdown(f"Affine points: **{data['count']}**, counted by enumeration "
                    f"of the {p} \u00d7 {p} grid.")
        if data["exhaust"]:
            st.markdown("The eight marks exhaust the affine curve.")
        else:
            st.markdown(f"The eight marks are 8 of the {data['count']} affine points.")
        if sel["free"]:
            st.info(CAP_FREE)
        elif added is not None and added["error"] is None:
            x1, y1, _ = roles["P"]
            x2, y2, _ = roles["Q"]
            x3, y3, z3 = added["xyz"]
            name = next((r["name"] for r in labels if r["xyz"][:2] == (x3, y3)), None)
            right = name if name is not None else f"({x3}, {y3})"
            st.markdown(f"### {sel['left']} + {sel['right']} = {right}")
            st.markdown(f"({x1}, {y1}) + ({x2}, {y2}) = ({x3}, {y3}), third coordinate "
                        f"z \u2261 {x3} \u00b7 {y3} \u2261 {z3} (mod {p}).")
        elif added is not None:
            st.warning(added["error"])
        table = ["| kA | Mark | (x, y) | z |", "|:--|:--|:--|:--|"]
        for r in labels:
            x, y, z = r["xyz"]
            table.append(f"| {r['k']}A | {r['name']} | ({x}, {y}) | {z} |")
        st.markdown("\n".join(table))
        with st.expander("How the finite display works"):
            st.markdown(HOW_MOD)


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------


def tab_about() -> None:
    st.markdown(ABOUT_TEXT)
    st.markdown(ABOUT_SOURCES)
    st.markdown(ABOUT_AUTHOR)
    st.markdown(f"- [Technical note]({PAPER_URL}) (ResearchGate)\n"
                f"- Medium article \u2014 link forthcoming\n"
                f"- [Source code]({SOURCE_URL})")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="The Fourth Point", layout="wide")
    st.markdown("<style>div.block-container {padding-top: 2rem;}</style>",
                unsafe_allow_html=True)
    marks = mark_table()
    _init_state(marks)

    st.subheader("The Fourth Point")
    st.caption(INTRO)
    section = section_strip()          # committed before any section control is built
    sidebar(marks)
    sidebar_section(section)
    sel = selection(marks)

    if section == SECTIONS[0]:
        tab_ball(marks, sel)
    elif section == SECTIONS[1]:
        tab_shadows(marks, sel)
    elif section == SECTIONS[2]:
        tab_modp(marks, sel)
    else:
        tab_about()

main()

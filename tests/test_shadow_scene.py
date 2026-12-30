"""The 3D shadow scene: figure contents, limit cases and camera presets.

Run from the demo folder:

    python -m pytest -q tests/test_shadow_scene.py

The geometry itself is tested in test_screen.py; these tests check that the
scene draws what that geometry says, with no fabricated finite points or lines.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import seam_math as sm
import shadow_scene as sc

TAU = 2.0 * math.pi
K = {"O": 0, "A": 1, "T": 2, "3A": 3, "S": 4, "5A": 5, "3T": 6, "7A": 7}
PRIME = "\u2032"
MARKS = sorted(({"k": int(r.k), "name": str(r.name), "t": float(r.t) % TAU,
                 "xyz": tuple(float(v) for v in r.xyz)} for r in sm.marks()),
               key=lambda r: r["k"])


def _vec(v):
    return tuple(float(x) for x in np.asarray(v, float).reshape(-1))


def case(p: str, q: str) -> tuple[dict, dict, dict]:
    """Selection, S cut and centre section of two named marks, as app.py builds them."""
    mP, mQ = MARKS[K[p]], MARKS[K[q]]
    sel = {"tP": mP["t"], "tQ": mQ["t"], "P": mP["xyz"], "Q": mQ["xyz"]}
    total, R, plane, hits, _, _ = sm.add_geometric(sel["tP"], sel["tQ"])
    hit_t = np.asarray(hits[0], float) % TAU
    geo = {"error": None, "sum": _vec(total), "R": _vec(R), "normal": _vec(plane[0]),
           "offset": float(plane[1]), "hit_t": list(hit_t),
           "hit_m": [int(m) for m in hits[1]], "hit_xyz": [_vec(x) for x in sm.seam(hit_t)],
           "arc": np.asarray(sm.half_turn_arc(np.asarray(R), 96), float)}
    cplane, chits = sm.centre_section(sel["tP"], sel["tQ"])
    cen = {"error": None, "normal": _vec(cplane[0]), "offset": float(cplane[1]),
           "hit_t": list(np.asarray(chits[0], float) % TAU),
           "hit_m": [int(m) for m in chits[1]]}
    return sel, geo, cen


def build(setup: str, p: str = "T", q: str = "A", preset: str = "free", **options):
    sel, geo, cen = case(p, q)
    camera = sc.preset_camera(setup, preset)
    return sc.build_scene(setup, MARKS, sel, geo, cen, options, camera, f"t-{setup}-0")


def traces(fig, name: str) -> list:
    return [t for t in fig.data if t.name == name]


def points(trace) -> np.ndarray:
    return np.c_[np.asarray(trace.x, float), np.asarray(trace.y, float),
                 np.asarray(trace.z, float)]


def labels(fig) -> list[str]:
    return [a.text for a in fig.layout.scene.annotations]


def corner_label(fig) -> list[str]:
    """Figure annotations anchored to the paper (the screen's name)."""
    return [a.text for a in fig.layout.annotations if a.xref == "paper" and a.yref == "paper"]


def on_screen(setup: str, pts: np.ndarray, tol: float = 2e-5) -> bool:
    f = sm.screen_frame(setup)
    pts = pts[np.isfinite(pts).all(axis=1)]
    return bool(np.all(np.abs((pts - f["origin"]) @ f["normal"]) <= tol))


def in_crop(setup: str, pts: np.ndarray, tol: float = 1e-4) -> bool:
    (c0, c1), (d0, d1) = sc.WINDOWS[setup]
    chart = sm.world_to_chart(pts[np.isfinite(pts).all(axis=1)], setup)
    return bool(np.all((chart[:, 0] >= c0 - tol) & (chart[:, 0] <= c1 + tol)
                       & (chart[:, 1] >= d0 - tol) & (chart[:, 1] <= d1 + tol)))


# ---------------------------------------------------------------------------
# The worked example on the main screen
# ---------------------------------------------------------------------------


def test_worked_example_on_the_cubic_screen():
    fig, notes = build("cubic")
    f = sm.screen_frame("cubic")
    lamp = f["lamp"]
    expected = {"P": (2.0, 4.0), "Q": (9.223164, 28.661423), "R": (0.433691, -1.347715),
                "P + Q": (0.433691, 1.347715)}
    for role, chart in expected.items():
        (marker,) = traces(fig, f"Image of {role}")
        H = points(marker)[0]
        assert on_screen("cubic", H[None], 2e-6)       # float32 drawing precision
        assert sm.world_to_chart(H, "cubic") == pytest.approx(chart, abs=1e-4)
    # each image lies on the full line through the lamp and its seam point
    for role, xyz in (("P", MARKS[K["T"]]["xyz"]), ("R", MARKS[K["5A"]]["xyz"])):
        H = points(traces(fig, f"Image of {role}")[0])[0]
        assert np.linalg.norm(np.cross(H - lamp, np.asarray(xyz) - lamp)) < 1e-5
    # 5A is behind the lamp: its extension from the lamp is dashed and reaches R'
    (behind,) = traces(fig, "Rays behind the lamp")
    assert behind.line.dash == "dash"
    seg = points(behind)
    R_image = points(traces(fig, "Image of R")[0])[0]
    assert np.min(np.linalg.norm(seg[np.isfinite(seg).all(axis=1)] - R_image, axis=1)) < 1e-5
    for caption in sc.SCREEN_NOTES["cubic"]:
        assert caption in notes
    assert not any("true " + "shadow" in n for n in notes)
    # the half-turn ends at 3A on the ball and at (P + Q)' on the screen, with dots
    (arc,) = traces(fig, "Half-turn")
    assert points(arc)[-1] == pytest.approx(MARKS[K["3A"]]["xyz"], abs=1e-6)
    (flip,) = traces(fig, "Half-turn on the screen")
    assert flip.line.dash == "dot"
    ends = sm.world_to_chart(points(flip), "cubic")
    assert ends[-1] == pytest.approx(expected["P + Q"], abs=1e-4)
    assert ends[0] == pytest.approx(expected["R"], abs=1e-4)
    texts = labels(fig)
    for text in ("P = T", "Q = A", "R = 5A", "P + Q = 3A", "S (lamp)", "O",
                 f"P{PRIME}", f"Q{PRIME}", f"R{PRIME}", f"(P + Q){PRIME}", "limit at S"):
        assert text in texts


def test_scene_box_and_window_are_fixed():
    for p, q in (("T", "A"), ("O", "O"), ("S", "7A")):
        fig, _ = build("cubic", p, q)
        scene = fig.layout.scene
        for axis in (scene.xaxis, scene.yaxis, scene.zaxis):
            assert tuple(axis.range) == (-10, 10)
        ratio = scene.aspectratio
        assert ratio.x == ratio.y == ratio.z
        for trace in fig.data:
            if getattr(trace, "x", None) is not None and trace.type == "scatter3d":
                pts = points(trace)
                assert np.all(np.abs(pts[np.isfinite(pts).all(axis=1)]) <= 10 + 1e-6)
        # the pane is the 2D window X in [-0.6, 10.4], Y in [-32, 32]: world y from -9 to 7
        border = points(traces(fig, "Screen x \u2212 z = 1")[0])
        chart = sm.world_to_chart(border, "cubic")
        assert chart.min(axis=0) == pytest.approx((-0.6, -32), abs=1e-4)
        assert chart.max(axis=0) == pytest.approx((10.4, 32), abs=1e-4)
        assert (border[:, 1].min(), border[:, 1].max()) == pytest.approx((-9, 7), abs=1e-5)
    assert sc.WINDOWS["centre"] == ((-4.0, 4.0), (-1.2, 1.2))
    assert sc.WINDOWS["sensor"] == ((-2.3, 2.3), (-2.3, 2.3))


def test_forward_solid_backward_dashed_meeting_at_s():
    fig, _ = build("cubic")
    forward = traces(fig, "Projected curve, forward")
    backward = traces(fig, "Projected curve, backward")
    assert forward and backward
    assert all(t.line.dash == "solid" for t in forward)
    assert all(t.line.dash == "dash" and t.line.color == forward[0].line.color
               for t in backward)
    assert sum(bool(t.showlegend) for t in forward) == 1
    assert sum(bool(t.showlegend) for t in backward) == 1
    # forward images have Y >= 0 and backward Y <= 0 on the cubic pane; both reach (0, 0)
    for group, sign in ((forward, 1), (backward, -1)):
        charts = [sm.world_to_chart(points(t), "cubic") for t in group]
        assert all(np.all(sign * c[:, 1] >= -1e-4) for c in charts)
        ends = np.vstack([c[[0, -1]] for c in charts])
        assert np.min(np.linalg.norm(ends, axis=1)) < 1e-6
    # S's limit: a hollow marker labelled "limit at S", with no ray
    (limit,) = traces(fig, "Limit at S")
    assert limit.marker.symbol == "circle-open"
    assert not traces(fig, "Tangent at S")


def test_curve_pieces_stay_on_the_window_and_never_bridge_a_pole():
    for setup in sc.SETUP_ORDER:
        fig, _ = build(setup)
        curve = (traces(fig, "Projected curve, forward")
                 + traces(fig, "Projected curve, backward"))
        assert curve and all(t.connectgaps is False for t in curve)
        for t in curve:
            pts = points(t)
            assert on_screen(setup, pts) and in_crop(setup, pts)
        # continuation arrows sit on the window boundary, not at infinity
        for t in traces(fig, "Curve continues off the pane"):
            pts = points(t)
            assert on_screen(setup, pts) and in_crop(setup, pts, 1.0)


def test_forward_projections_only_hides_backward_parts_and_says_so():
    fig, notes = build("cubic", forward_only=True)
    assert not traces(fig, "Image of R")
    assert not traces(fig, "Rays behind the lamp")
    assert not traces(fig, "Projected curve, backward")
    assert traces(fig, "Limit at S")                      # the geometric annotation stays
    assert any(n.startswith("Forward projections only: R\u2032") for n in notes)
    for t in traces(fig, "Projected curve, forward"):
        chart = sm.world_to_chart(points(t), "cubic")
        assert np.all(chart[:, 1] >= -1e-4)


def test_forward_only_filters_auxiliary_generators_and_centre_crossings():
    for setup in ("cubic", "centre"):
        complete, _ = build(setup, "5A", "7A", rays="Off")
        forward, _ = build(setup, "5A", "7A", rays="Off", forward_only=True)
        assert traces(complete, "Generators behind")
        assert not traces(forward, "Generators behind")
        if setup == "centre":
            # Only T is forward in this centre section; the other three crossings
            # are backward (3T shares T's image, but 5A and 7A have distinct images).
            images = points(traces(forward, "Crossing images")[0])
            assert images.shape == (1, 3)
            assert images[0] == pytest.approx((1, 0, 0), abs=1e-12)


# ---------------------------------------------------------------------------
# Limit cases of the design table
# ---------------------------------------------------------------------------


def test_a_point_in_the_lamps_plane_gets_a_parallel_ray():
    for setup, p in (("cubic", "O"), ("centre", "O"), ("centre", "S")):
        fig, notes = build(setup, p, "T")
        f = sm.screen_frame(setup)
        assert f"P{PRIME}" not in labels(fig)
        assert "P\u2032 is at infinity: its ray is parallel to the screen." in notes
        assert traces(fig, "Rays to infinity")
        P = np.asarray(MARKS[K[p]]["xyz"])
        segments = points(traces(fig, "Rays")[0]).reshape(-1, 3, 3)[:, :2]
        # one segment from the lamp runs through P and stays in the lamp's plane
        through = [(a, b) for a, b in segments
                   if np.linalg.norm(np.cross(b - a, P - a)) < 1e-5
                   and 0 < (P - a) @ (b - a) < (b - a) @ (b - a)]
        assert through
        a, b = through[0]
        assert a == pytest.approx(f["lamp"], abs=1e-6)
        assert abs((b - a) @ f["normal"]) < 1e-6


def test_s_on_the_cubic_is_a_finite_limit_with_its_tangent():
    fig, notes = build("cubic", "S", "T")
    f = sm.screen_frame("cubic")
    (tangent,) = traces(fig, "Tangent at S")
    ends = points(tangent)
    assert ends[0] == pytest.approx((0, -1, 0), abs=1e-6)
    assert ends[1] == pytest.approx(f["origin"], abs=1e-6)       # the chart origin (0, 0)
    assert f"P{PRIME}: limit at S" in labels(fig)
    (marker,) = traces(fig, "Image of P")
    assert marker.marker.symbol == "circle-open"
    assert not traces(fig, "Limit at S")       # the role's own marker is the hollow one
    # no ordinary ray of zero length from the lamp to S
    ray = points(traces(fig, "Rays")[0])
    pairs = ray.reshape(-1, 3, 3)[:, :2]
    assert all(np.linalg.norm(a - b) > 1e-6 for a, b in pairs)


def test_s_on_the_pinhole_screen_points_along_its_tangent():
    fig, notes = build("sensor", "S", "T")
    assert traces(fig, "Tangent at S, to infinity")
    assert "S is the pinhole itself; its image is at infinity along its tangent." in notes
    assert f"P{PRIME}" not in labels(fig)


def test_o_plus_o_draws_no_finite_trace():
    fig, notes = build("cubic", "O", "O")
    assert not traces(fig, "Cutting plane trace")
    assert ("This cutting plane is parallel to the screen: its trace is the line at "
            "infinity.") in notes
    assert not any(t.name and t.name.startswith("Image of") for t in fig.data)


def test_doubling_draws_one_coincident_marker():
    fig, _ = build("cubic", "A", "A")
    texts = labels(fig)
    assert "P = Q = A" in texts and f"P{PRIME} = Q{PRIME}" in texts
    assert len(traces(fig, "Image of P")) == len(traces(fig, "Image of Q")) == 1


def test_s_plus_s_on_the_cubic():
    fig, _ = build("cubic", "S", "S")
    (trace,) = traces(fig, "Cutting plane trace")
    chart = sm.world_to_chart(points(trace), "cubic")
    assert chart[:, 0] == pytest.approx([0, 0], abs=1e-5)           # the trace X = 0


def test_centre_uses_its_own_section_and_no_flip():
    for p, q in (("T", "A"), ("T", "3T"), ("O", "S")):
        fig, notes = build("centre", p, q)
        names = {t.name for t in fig.data}
        assert "Crossings" in names
        assert not names & {"Half-turn", "Axis SO", "Half-turn on the screen",
                            "Image of R", "Image of P + Q"}
        assert not any(text.startswith("R") or "(P + Q)" in text for text in labels(fig))
    fig, _ = build("centre", "T", "A")
    (crossings,) = traces(fig, "Crossings")
    assert len(crossings.x) == 4


def test_lamp_plane_contacts_are_labelled_with_their_orders():
    fig, notes = build("cubic", lamp_plane=True)
    texts = labels(fig)
    assert "lamp's plane: O \u00d73" in texts and "lamp's plane: S \u00d71 (lamp)" in texts
    assert "Lamp's plane contacts: O (order 3); S (order 1, the lamp)." in notes
    fig, notes = build("sensor", lamp_plane=True)
    assert "lamp's plane: S \u00d72 (lamp)" in labels(fig)
    assert "Lamp's plane contacts: S (order 2, the lamp)." in notes
    (disc,) = traces(fig, "Lamp's plane")
    f = sm.screen_frame("sensor")
    verts = np.c_[disc.x, disc.y, disc.z]
    assert np.allclose((verts - f["lamp"]) @ f["normal"], 0, atol=1e-12)
    assert np.max(np.linalg.norm(verts - f["lamp"], axis=1)) == pytest.approx(
        sm.LAMP_PLANE_RADIUS)


def test_sample_rays_skip_poles_and_repeated_directions():
    fig, _ = build("centre", rays="Marks + samples")
    (rays,) = traces(fig, "Sample rays")
    pts = points(rays)
    segments = pts.reshape(-1, 3, 3)[:, :2]
    f = sm.screen_frame("centre")
    for a, b in segments:
        assert abs((b - a) @ f["normal"]) > 1e-9     # never parallel to the screen
    fig, _ = build("cubic", rays="Off")
    assert not traces(fig, "Rays") and traces(fig, "Generators")


def test_labels_toggle_keeps_roles_lamp_o_and_screen():
    fig, _ = build("cubic", labels=False)
    texts = set(labels(fig))
    assert {"P", "Q", "R", "P + Q", "S (lamp)", "O"} <= texts
    assert corner_label(fig) == ["screen x \u2212 z = 1"]
    assert "3T" not in texts and "7A" not in texts
    fig, _ = build("cubic", labels=True)
    assert {"3T", "7A"} <= set(labels(fig))


def test_lamp_view_hides_the_lamp_and_the_sphere():
    fig, notes = build("cubic", "T", "A", preset="lamp", lamp_view=True)
    names = {t.name for t in fig.data}
    assert "Sphere" not in names and "Lamp S" not in names
    assert any(n.startswith("From the lamp each visible seam point") for n in notes)


# ---------------------------------------------------------------------------
# Camera presets
# ---------------------------------------------------------------------------


def _vector(d: dict) -> np.ndarray:
    return np.array([d["x"], d["y"], d["z"]], dtype=float)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fitted(preset: dict, ratio: float) -> tuple[dict, float]:
    """The roll and zoom the page applies at width / height `ratio`."""
    roll = preset["spec"]["rolls"]["landscape" if ratio >= 1 else "portrait"]
    return roll, sc.zoom_for(roll, ratio)


def pane_corners(setup: str, rect=None) -> np.ndarray:
    (c0, c1), (d0, d1) = sc.WINDOWS[setup] if rect is None else rect
    return sm.chart_to_world(np.array([[c0, d0], [c1, d0], [c1, d1], [c0, d1]], float), setup)


def check_fit(roll: dict, scale: float, ratio: float, pts, discs=(), centred=False) -> None:
    """Every object inside the viewport with the 10 percent margin, one direction tight."""
    target = np.asarray(roll["target"])
    v = _unit(np.asarray(roll["eye"]) - target)
    up = np.asarray(roll["up"])
    right = np.cross(-v, up)
    rel = np.asarray(pts, float) - target
    r, u = rel @ right, rel @ up
    lo_r, hi_r, lo_u, hi_u = r.min(), r.max(), u.min(), u.max()
    for c in discs:
        c = np.asarray(c, float) - target
        lo_r, hi_r = min(lo_r, c @ right - 1), max(hi_r, c @ right + 1)
        lo_u, hi_u = min(lo_u, c @ up - 1), max(hi_u, c @ up + 1)
    if not centred:                                 # the target is the bounds' centre
        assert (lo_r + hi_r) == pytest.approx(0, abs=1e-9)
        assert (lo_u + hi_u) == pytest.approx(0, abs=1e-9)
    hr, hu = max(hi_r, -lo_r), max(hi_u, -lo_u)
    # (CAMERA_UNIT * s / 2) * h pixels per unit: fractions of the half height and width
    up_fill = hu * sc.CAMERA_UNIT * scale
    right_fill = hr * sc.CAMERA_UNIT * scale / ratio
    assert up_fill <= sc.FILL + 1e-9 and right_fill <= sc.FILL + 1e-9
    assert max(up_fill, right_fill) == pytest.approx(sc.FILL)


@pytest.mark.parametrize("setup", sc.SETUP_ORDER)
def test_face_the_screen(setup):
    preset = sc.preset_camera(setup, "face")
    f = sm.screen_frame(setup)
    cam = preset["camera"]
    assert cam["projection"]["type"] == "orthographic"
    assert _vector(cam["up"]) == pytest.approx(f["e2"])
    k = sc.CAMERA_UNIT * preset["aspectratio"]["x"]
    assert _vector(cam["center"]) == pytest.approx(k * sc.screen_centre(setup))
    offset = (_vector(cam["eye"]) - _vector(cam["center"])) / k
    side = np.cross(f["e1"], f["e2"])
    assert np.linalg.norm(np.cross(offset, side)) < 1e-9 and offset @ side > 0
    for ratio in (0.7, 1.0, 1.6):
        roll, scale = fitted(preset, ratio)
        assert np.asarray(roll["target"]) == pytest.approx(sc.screen_centre(setup))
        check_fit(roll, scale, ratio, np.vstack([pane_corners(setup), f["lamp"]]),
                  discs=[np.zeros(3)], centred=True)


TAN_V = math.tan(math.radians(22.5))


def perspective_ndc(roll: dict, fit: dict, ratio: float, pts) -> tuple[np.ndarray, np.ndarray]:
    """Normalised picture coordinates (-1..1) and depths of points seen by a fitted camera."""
    v, up = np.asarray(roll["dir"]), np.asarray(roll["up"])
    right = np.cross(-v, up)
    rel = np.atleast_2d(np.asarray(pts, float)) - np.asarray(fit["eye"])
    depth = -(rel @ v)
    return np.c_[(rel @ right) / (depth * TAN_V * ratio), (rel @ up) / (depth * TAN_V)], depth


@pytest.mark.parametrize("setup", sc.SETUP_ORDER)
def test_inclined_views_share_one_inclination(setup):
    f = sm.screen_frame(setup)
    long_axis, short_axis = sc._axes(setup)
    for preset in ("free", "whole"):
        camera = sc.preset_camera(setup, preset)
        assert camera["camera"]["projection"]["type"] == "perspective"
        for kind, roll in camera["spec"]["rolls"].items():
            v = np.asarray(roll["dir"])
            lamp_side = -f["normal"]
            assert math.degrees(math.asin(v @ lamp_side)) == pytest.approx(27.5)
            in_plane = _unit(v - (v @ lamp_side) * lamp_side)
            assert math.degrees(math.acos(in_plane @ -long_axis)) == pytest.approx(30.0)
            assert in_plane @ short_axis > 0
            up = np.asarray(roll["up"])
            assert abs(up @ v) < 1e-12
            hint = lamp_side if kind == "landscape" else long_axis
            assert up == pytest.approx(_unit(hint - (hint @ v) * v))


def test_free_view_frames_the_construction():
    camera = sc.preset_camera("cubic", "free")
    assert camera["spec"]["frame"] == "construction"
    for ratio, kind in ((1.3, "landscape"), (0.8, "portrait")):
        roll = camera["spec"]["rolls"][kind]
        fit = sc.frame_construction(roll, ratio)
        ball, _ = perspective_ndc(roll, fit, ratio, sc.sphere_points(25, 48))
        centre, _ = perspective_ndc(roll, fit, ratio, np.zeros(3))
        # the ball's diameter: about 38 percent of the height, in the upper-left half
        diameter = (ball[:, 1].max() - ball[:, 1].min()) / 2
        assert 0.35 <= diameter <= 0.42
        assert centre[0] == pytest.approx(sc.BALL_AT[kind], abs=1e-9)
        assert centre[0, 0] < 0 < centre[0, 1]
        # near-origin images are in view; the far end (positive Y) recedes
        near = sm.chart_to_world(np.array([[0, 0], [2, 4], [0.4337, 1.3477],
                                           [0.4337, -1.3477]]), "cubic")
        ndc, _ = perspective_ndc(roll, fit, ratio, near)
        assert np.all(np.abs(ndc) < 1)
        along = sm.chart_to_world(np.array([[5.0, -8.0], [5.0, 0.0], [5.0, 32.0]]), "cubic")
        _, depth = perspective_ndc(roll, fit, ratio, along)
        assert depth[2] > depth[1] > depth[0] > 0      # the far end is positive Y
    fig, notes = build("cubic")
    assert "Farther along the pane: Q\u2032. Whole pane shows the full rectangle." not in notes
    fig, notes = build("cubic", construction=True)
    assert "Farther along the pane: Q\u2032. Whole pane shows the full rectangle." in notes


@pytest.mark.parametrize("setup", sc.SETUP_ORDER)
def test_whole_pane_fits_pane_ball_and_lamp(setup):
    f = sm.screen_frame(setup)
    camera = sc.preset_camera(setup, "whole")
    assert camera["spec"]["frame"] == "whole"
    objects = np.vstack([pane_corners(setup), f["lamp"], sc.sphere_points(25, 48)])
    for ratio, kind in ((1.3, "landscape"), (0.8, "portrait")):
        roll = camera["spec"]["rolls"][kind]
        fit = sc.fit_perspective(roll, ratio)
        ndc, depth = perspective_ndc(roll, fit, ratio, objects)
        assert np.all(depth > 0)
        assert np.max(np.abs(ndc)) <= sc.PERSPECTIVE_FILL + 2e-3       # about 8 percent margin
        assert np.max(np.abs(ndc)) == pytest.approx(sc.PERSPECTIVE_FILL, abs=5e-3)
        mid = (ndc.max(axis=0) + ndc.min(axis=0)) / 2                  # centred
        assert np.abs(mid).max() < 0.02
    free = sc.preset_camera(setup, "free")["spec"]["rolls"]["landscape"]
    assert free["dir"] == camera["spec"]["rolls"]["landscape"]["dir"]


@pytest.mark.parametrize("setup", sc.SETUP_ORDER)
def test_eye_at_the_lamp(setup):
    preset = sc.preset_camera(setup, "lamp")
    cam, s = preset["camera"], preset["aspectratio"]["x"]
    f = sm.screen_frame(setup)
    assert cam["projection"]["type"] == "perspective"
    assert _vector(cam["eye"]) == pytest.approx(sc.CAMERA_UNIT * s * f["lamp"], abs=1e-15)
    assert np.linalg.norm(_vector(cam["center"]) - _vector(cam["eye"])) > 1e-3
    assert preset["spec"] is None


def test_eye_at_the_lamp_turns_to_the_forward_selected_points():
    sel, geo, _ = case("T", "A")
    pts = sc.scene_points("cubic", MARKS, sel, geo)
    lamp = sm.screen_frame("cubic")["lamp"]
    forward = [e for e in pts if e["roles"] and e["forward"]]
    assert {r for e in forward for r in e["roles"]} == {"P", "Q", "P + Q"}   # R = 5A is behind
    mean = _unit(np.sum([_unit(e["xyz"] - lamp) for e in forward], axis=0))
    assert _unit(sc.lamp_aim("cubic", pts) - lamp) == pytest.approx(mean)
    assert sc.lamp_aim("cubic") == pytest.approx((1, 0, 0))     # T, its own image


def test_unknown_preset():
    with pytest.raises(ValueError):
        sc.preset_camera("cubic", "sideways")


def test_screen_name_sits_in_the_figure_corner():
    for setup, name in (("cubic", "screen x \u2212 z = 1"), ("centre", "screen x = 1"),
                        ("sensor", "screen y = 0")):
        for preset in ("free", "whole", "face"):
            fig, _ = build(setup, preset=preset)
            (note,) = [a for a in fig.layout.annotations if a.text == name]
            assert (note.xref, note.yref, note.x, note.y) == ("paper", "paper", 0.01, 0.98)
            assert (note.xanchor, note.yanchor, note.showarrow) == ("left", "top", False)
            assert name not in labels(fig)


def test_quadric_surfaces_meet_in_the_seam():
    t = np.linspace(0.0, 2 * math.pi, 4096, endpoint=False)
    seam = sm.seam(t)
    for name in sc.SURFACES:
        X, Y, Z = sc.quadric_mesh(name)
        mesh = np.stack([X, Y, Z], axis=-1)
        assert np.max(np.abs(sc.quadric(name, mesh))) < 1e-12
        assert np.max(np.abs(sc.quadric(name, seam))) < 1e-12
        assert np.max(np.abs(mesh)) < 1.7                        # inside the ball's scene
    # the pencil: cylinder 1 + cylinder 2 = sphere, cylinder 1 - cylinder 2 = 2 (xy - z)
    pts = np.random.default_rng(8).normal(size=(200, 3))
    c1, c2 = sc.quadric("cylinder1", pts), sc.quadric("cylinder2", pts)
    assert c1 + c2 == pytest.approx(sc.quadric("sphere", pts), abs=1e-12)
    assert c1 - c2 == pytest.approx(-2 * sc.quadric("saddle", pts), abs=1e-12)
    trace = sc.surface_trace("cylinder1")
    assert trace.showscale is False and 0.15 <= trace.opacity <= 0.25
    assert trace.name == "Cylinder 1: (x + y)\u00b2 + (z \u2212 1)\u00b2 = 2"
    assert (sc.surface_trace("cylinder2").name
            == "Cylinder 2: (x \u2212 y)\u00b2 + (z + 1)\u00b2 = 2")


def test_dark_palette():
    fig, _ = build("cubic")
    assert fig.layout.paper_bgcolor == sc.BG and fig.layout.scene.bgcolor == sc.BG
    assert traces(fig, "Seam")[0].line.color == sc.GOLD == "#f2c14e"
    assert traces(fig, "Projected curve, forward")[0].line.color == sc.RED
    assert traces(fig, "Cutting plane")[0].line.color == sc.BLUE
    assert traces(fig, "Rays")[0].line.color == sc.RAY
    assert traces(fig, "Lamp S")[0].marker.color == sc.LAMP == "#ffb300"
    assert traces(fig, "Lamp halo")[0].marker.opacity < 0.5
    assert all(a.bgcolor == sc.HALO for a in fig.layout.scene.annotations)

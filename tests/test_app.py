"""Smoke tests of the interface, run headless with streamlit.testing.v1.AppTest.

Run from the demo folder:

    python -m pytest -q tests/test_app.py

Every rerun is followed by a check that the script raised no exception. The
published captions are copied here on purpose, so that a change of wording in
app.py is a visible, deliberate change.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from streamlit.components.v2.component_manager import BidiComponentManager
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
TIMEOUT = 60
COMPONENTS = BidiComponentManager()

K = {"O": 0, "A": 1, "T": 2, "3A": 3, "S": 4, "5A": 5, "3T": 6, "7A": 7}
NAMES = list(K)

CAP_BALL = (
    "The seam is the intersection of the unit sphere and the saddle z = xy.",
    "The plane through S, P and Q meets the seam four times, counting repeated crossings. "
    "Its remaining crossing is R.",
    "A half-turn about SO sends R to P + Q. The rotation arc need not follow the seam.",
)
MSG_REPEATED = "Repeated crossings are counted with multiplicity."
CAP_SHADOWS = (
    "Lamp at C, screen x = 1. This sheet passes through C, P and Q. It can meet the seam in "
    "two or four real points. O and S share a point at infinity; T and 3T share the finite "
    "crossing.",
    "Lamp at S, screen x \u2212 z = 1. Removing the fixed crossing at S leaves a cubic. S has the "
    "limiting image (0, 0); O is at infinity. Reflect the remaining crossing across the X-axis to obtain "
    "the sum.",
    "Pinhole at S, upright virtual screen y = 0. O is the centre of this picture and S is "
    "at infinity. A half-turn of the remaining crossing about the centre gives the sum.",
)
MSG_RAYS = "These rays coincide; the equatorial plane is shown."
CAP_MOD = (
    "The marked sites satisfy x\u00b2 + y\u00b2 + x\u00b2y\u00b2 \u2261 1 modulo p. "
    "The third coordinate is z \u2261 xy.",
    "The labels kA record k forward additions of A from O. They are displayed, not measured.",
)
CAP_ROOT = "The choice \u03b1 \u21a6 {r} uses the smallest root of t\u2074 + 2t\u00b2 \u2212 1."
CAP_FREE = ("Free real points have no specified reduction. Choose two named marks to follow "
            "their addition modulo p.")
ABOUT_TEXT = (
    "The unit sphere and the saddle z = xy meet along a smooth curve. Its top view has Edwards "
    "equation x\u00b2 + y\u00b2 = 1 \u2212 x\u00b2y\u00b2. Projection from S gives "
    "Y\u00b2 = X\u00b3 + 4X. This companion shows addition, three projections and the same "
    "equations modulo a prime. It simulates the forward law on one toy curve; "
    "it is not a key-recovery device."
)
DISPLAY_PRIMES = (7, 23, 31, 47, 71, 79, 103, 127, 151, 167, 191, 199)
SETUP_CAPTION = dict(zip(("centre", "cubic", "sensor"), CAP_SHADOWS))
NOTES_CUBIC = (
    "Backward extensions supply the lower half; turning the ball halfway about SO becomes "
    "reflection across Y = 0.",
    "The pane is a transparent slice of projection lines. Crossing the ball loses no images; "
    "the rectangle only crops the picture.",
    "Any parallel pane not through the lamp shows the same picture, scaled about the lamp; this one gives the "
    "textbook coordinates.",
)
NOTE_DASHED = "Solid: forward projection; dashed: backward extension, met behind the lamp."
NOTE_PRIME = "A prime marks a projected point: P\u2032 is the image of P."
WALK_7 = ((0, 1), (3, 3), (1, 0), (3, 4), (0, 6), (4, 4), (6, 0), (4, 3), (0, 1))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def run(at: AppTest) -> AppTest:
    # AppTest 1.54 supplies only a mock v2 registry. Use the real registry so
    # registration, serialization and element identity are exercised here.
    def runtime_mock(*args, **kwargs):
        runtime = MagicMock(*args, **kwargs)
        runtime.bidi_component_registry = COMPONENTS
        return runtime

    # AppTest 1.54 reads a single-selection segmented control's stored value as a
    # sequence of options, so a selected "Shadows" would be read letter by letter.
    # Hand it the one-element list the frontend would send.
    for group in at.get("button_group"):
        if group._value is None and isinstance(group.value, str):
            group.set_value([group.value])
    with patch("streamlit.testing.v1.app_test.MagicMock", side_effect=runtime_mock):
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at: AppTest) -> list[str]:
    out: list[str] = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.subheader):
        out.extend(e.value for e in group)
    return out


def headlines(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if m.value.startswith("### ")]


def warnings(at: AppTest) -> list[str]:
    return [w.value for w in at.warning]


def section_strip(at: AppTest):
    return next(g for g in at.get("button_group") if g.key == "w_section")


def go_to(at: AppTest, section: str) -> AppTest:
    section_strip(at).set_value([section])
    return run(at)


def set_up(at: AppTest, setup: str) -> AppTest:
    at.selectbox(key="w_setup").set_value(setup)
    return run(at)


def scene(at: AppTest) -> tuple[str, dict, dict]:
    """The one 3D chart on the page: its element id, its data and its figure."""
    (chart,) = at.get("bidi_component")
    data = json.loads(chart.proto.json)
    return chart.proto.id, data, json.loads(data["figure"])


def trace_names(figure: dict) -> set[str]:
    return {t.get("name") for t in figure["data"]}


def labels_of(figure: dict) -> set[str]:
    return {a["text"] for a in figure["layout"]["scene"]["annotations"]}


def flat_figures(at: AppTest) -> list[dict]:
    """The 2D Plotly charts on the page, as figures."""
    return [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]


def omitted_label(at: AppTest) -> list[str]:
    return [a["text"] for fig in flat_figures(at) for a in fig["layout"].get("annotations", [])
            if a.get("text", "").startswith("omitted in 3D")]


def choose(at: AppTest, p: str, q: str) -> AppTest:
    at.selectbox(key="w_kP").set_value(K[p])
    run(at)
    at.selectbox(key="w_kQ").set_value(K[q])
    return run(at)


@pytest.fixture
def app() -> AppTest:
    return run(AppTest.from_file(str(APP), default_timeout=TIMEOUT))


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_default_result(app):
    assert headlines(app) == ["### T + A = 3A"]
    body = "\n".join(texts(app))
    assert "| R, fourth crossing | 5A |" in body
    assert "| P + Q, half-turn of R | 3A |" in body
    assert "| P + Q, Edwards formula | 3A |" in body
    assert "Discrepancy between the two sums" in body
    # the worked plane z + a^2 (x - y - 1) = 0 with a^2 = sqrt(2) - 1
    assert "0.4142 x \u2212 0.4142 y + 1.0000 z = 0.4142" in body
    for caption in CAP_BALL:
        assert caption in body
    assert not warnings(app)


def test_every_section_renders(app):
    go_to(app, "Shadows")
    body = "\n".join(texts(app))
    assert "**Lamp at S: the cubic Y\u00b2 = X\u00b3 + 4X**" in body
    assert SETUP_CAPTION["cubic"] in body
    for note in NOTES_CUBIC + (NOTE_PRIME,):
        assert note in body
    assert "true " + "shadow" not in body
    assert not warnings(app)
    set_up(app, "centre")
    body = "\n".join(texts(app))
    assert "**Lamp at C: the quartic u\u00b2(1 \u2212 v\u00b2) = v\u00b2(1 + v\u00b2)**" in body
    assert SETUP_CAPTION["centre"] in body
    assert "This sheet meets the seam in 4 real points, counted with multiplicity." in body
    assert not warnings(app)
    set_up(app, "sensor")
    body = "\n".join(texts(app))
    assert "**Pinhole at S: (a + b)(a\u00b2 + b\u00b2) = a \u2212 b**" in body
    assert SETUP_CAPTION["sensor"] in body
    assert not warnings(app)
    # the 2D view keeps the equation and the caption of the selected set-up
    app.radio(key="w_view").set_value("2D")
    run(app)
    assert SETUP_CAPTION["sensor"] in texts(app)
    assert not app.get("bidi_component")

    go_to(app, "Modulo p")
    body = "\n".join(texts(app))
    for caption in CAP_MOD:
        assert caption in body
    assert CAP_ROOT.format(r=3) in body
    assert "Affine points: **8**" in body
    assert "The eight marks exhaust the affine curve." in body
    assert "### T + A = 3A" in body
    assert ("(1, 0) + (3, 3) = (3, 4), third coordinate z \u2261 3 \u00b7 4 \u2261 5 (mod 7)."
            in body)
    assert "| 7A | 7A | (4, 3) | 5 |" in body

    go_to(app, "About")
    body = "\n".join(texts(app))
    assert ABOUT_TEXT in body
    assert "Sources: Edwards (2007);" in body
    assert "F. Jribi" in body
    assert "https://www.researchgate.net/publication/419957149" in body
    assert "Medium article \u2014 link forthcoming" in body

    go_to(app, "The ball")
    assert headlines(app) == ["### T + A = 3A"]


def test_doubling(app):
    choose(app, "A", "A")
    assert headlines(app) == ["### A + A = T"]
    assert MSG_REPEATED in [i.value for i in app.info]
    choose(app, "T", "T")
    assert headlines(app) == ["### T + T = S"]
    go_to(app, "Shadows")
    assert not warnings(app)


@pytest.mark.parametrize("p, q, total", [
    ("S", "O", "S"), ("O", "S", "S"), ("S", "S", "O"), ("O", "O", "O"),
    ("S", "T", "3T"), ("A", "O", "A"), ("3A", "5A", "O"),
])
def test_s_and_o_inputs(app, p, q, total):
    choose(app, p, q)
    assert headlines(app) == [f"### {p} + {q} = {total}"]
    assert not warnings(app)
    go_to(app, "Shadows")
    body = "\n".join(texts(app))
    assert not warnings(app)
    if (p, q) == ("O", "O"):
        assert "This plane is parallel to the screen: its image is the line at infinity." in body
        assert ("This cutting plane is parallel to the screen: its trace is the line at "
                "infinity.") in body
        assert "Cutting plane trace" not in trace_names(scene(app)[2])
    for setup in ("centre", "sensor"):
        set_up(app, setup)
        assert not warnings(app)
        if setup == "centre" and {p, q} == {"S", "O"}:
            assert MSG_RAYS in texts(app)
    go_to(app, "Modulo p")
    assert f"### {p} + {q} = {total}" in texts(app)


def test_all_mark_pairs_agree_with_the_walk(app):
    """The cut and half-turn reproduce kA + lA = (k + l mod 8)A for all 64 pairs."""
    for p in NAMES:
        app.selectbox(key="w_kP").set_value(K[p])
        run(app)
        for q in NAMES:
            app.selectbox(key="w_kQ").set_value(K[q])
            run(app)
            total = NAMES[(K[p] + K[q]) % 8]
            assert headlines(app) == [f"### {p} + {q} = {total}"]
            assert not warnings(app)


def test_free_mode(app):
    app.radio(key="w_mode").set_value("Free points")
    run(app)
    # the free parameters start from the current marks T and A
    assert app.slider(key="w_sP").value == pytest.approx(0.0)
    assert headlines(app) == ["### P + Q = 3A"]

    app.slider(key="w_sP").set_value(0.3)
    run(app)
    app.slider(key="w_sQ").set_value(1.1)
    run(app)
    assert len(headlines(app)) == 1 and headlines(app)[0].startswith("### P + Q = ")
    assert not warnings(app)

    # free points on either side of S, at parameter distance 0.001 pi
    app.slider(key="w_sP").set_value(1.499)
    run(app)
    app.slider(key="w_sQ").set_value(1.501)
    run(app)
    assert headlines(app) == ["### P + Q = O"]
    assert not warnings(app)

    # free doubling
    app.slider(key="w_sP").set_value(0.777)
    run(app)
    app.slider(key="w_sQ").set_value(0.777)
    run(app)
    assert MSG_REPEATED in [i.value for i in app.info]

    for section in ("Shadows", "Modulo p", "About", "The ball"):
        go_to(app, section)
        assert not warnings(app)
        if section == "Modulo p":
            assert CAP_FREE in texts(app)

    # the mark selection survives the excursion into free mode
    app.radio(key="w_mode").set_value("Eight marks")
    run(app)
    assert headlines(app) == ["### T + A = 3A"]


@pytest.mark.parametrize("p, count, root", [(7, 8, 3), (23, 24, 2), (31, 32, 10)])
def test_primes(app, p, count, root):
    go_to(app, "Modulo p")
    app.selectbox(key="w_prime").set_value(p)
    run(app)
    body = "\n".join(texts(app))
    assert f"#### Modulo {p}" in body
    assert f"Affine points: **{count}**" in body
    assert CAP_ROOT.format(r=root) in body
    if p == 7:
        assert "The eight marks exhaust the affine curve." in body
    else:
        assert f"The eight marks are 8 of the {count} affine points." in body
    assert "### T + A = 3A" in body
    for caption in CAP_MOD:
        assert caption in body


def test_all_display_primes(app):
    """No 41; for p = 3 (mod 4) the curve is supersingular, so the count is p + 1."""
    go_to(app, "Modulo p")
    assert app.selectbox(key="w_prime").options == [str(q) for q in (7, 23, 31, 47)]
    app.toggle(key="w_all_primes").set_value(True)
    run(app)
    assert app.selectbox(key="w_prime").options == [str(q) for q in DISPLAY_PRIMES]
    for q in DISPLAY_PRIMES:
        app.selectbox(key="w_prime").set_value(q)
        run(app)
        body = "\n".join(texts(app))
        assert f"Affine points: **{q + 1}**" in body
        assert "### T + A = 3A" in body
    # the prime and the toggle survive a visit to another section
    go_to(app, "About")
    go_to(app, "Modulo p")
    assert app.selectbox(key="w_prime").value == 199
    assert app.toggle(key="w_all_primes").value is True
    app.toggle(key="w_all_primes").set_value(False)
    run(app)
    assert app.selectbox(key="w_prime").value == 7


def test_selection_survives_section_changes(app):
    choose(app, "3A", "7A")
    for section in ("Shadows", "About", "Modulo p", "The ball"):
        go_to(app, section)
    assert headlines(app) == ["### 3A + 7A = T"]       # 10A = 2A = T


def test_reset_example(app):
    choose(app, "S", "5A")
    app.radio(key="w_mode").set_value("Free points")
    run(app)
    app.slider(key="w_sP").set_value(1.2)
    run(app)
    app.button(key="w_reset").click()
    run(app)
    assert app.radio(key="w_mode").value == "Eight marks"
    assert headlines(app) == ["### T + A = 3A"]


def test_display_toggles(app):
    app.toggle(key="w_circle").set_value(False)
    run(app)
    app.toggle(key="w_arc").set_value(False)
    run(app)
    app.button(key="w_reset_ball").click()
    run(app)
    app.checkbox(key="w_labels").uncheck()
    run(app)
    for section in ("Shadows", "Modulo p", "The ball"):
        go_to(app, section)
    assert headlines(app) == ["### T + A = 3A"]
    go_to(app, "Shadows")
    app.button(key="w_reset_scene").click()
    run(app)
    app.radio(key="w_view").set_value("2D")
    run(app)
    app.button(key="w_reset_plot").click()
    run(app)


def ball_chart(app):
    chart = app.get("bidi_component")[0].proto
    return chart.id, json.loads(json.loads(chart.json)["figure"])


def test_ball_identity_and_camera_revision(app):
    chart_id, initial = ball_chart(app)
    app.radio(key="w_mode").set_value("Free points")
    run(app)
    for slider in ("w_sP", "w_sQ"):
        app.slider(key=slider).set_value(0.6)
        run(app)
        current_id, figure = ball_chart(app)
        assert current_id == chart_id
        assert figure["data"] != initial["data"]
        assert figure["layout"]["scene"]["uirevision"] == "ball-0"

    app.button(key="w_reset_ball").click()
    run(app)
    current_id, figure = ball_chart(app)
    assert current_id == chart_id
    assert figure["layout"]["scene"]["uirevision"] == "ball-1"
    assert figure["layout"]["scene"]["camera"] == initial["layout"]["scene"]["camera"]


def test_ball_callouts_and_label_toggle(app):
    _, figure = ball_chart(app)
    annotations = figure["layout"]["scene"]["annotations"]
    assert {a["text"] for a in annotations} == {
        "O", "Q = A", "P = T", "P + Q = 3A", "S", "R = 5A", "3T", "7A",
    }
    for a in annotations:
        assert a["bgcolor"] == "rgba(14,17,23,0.88)"          # light text on a dark halo
        assert a["font"]["color"] == "#d5d9de"
        assert a["showarrow"] and a["ax"] ** 2 + a["ay"] ** 2 >= 30 ** 2
    app.checkbox(key="w_labels").uncheck()
    run(app)
    _, figure = ball_chart(app)
    assert {a["text"] for a in figure["layout"]["scene"]["annotations"]} == {
        "P", "Q", "R", "P + Q",
    }


SPHERE = "Sphere x\u00b2 + y\u00b2 + z\u00b2 = 1"
SADDLE = "Saddle z = xy"
CYLINDER_1 = "Cylinder 1: (x + y)\u00b2 + (z \u2212 1)\u00b2 = 2"
CYLINDER_2 = "Cylinder 2: (x \u2212 y)\u00b2 + (z + 1)\u00b2 = 2"
NOTE_SURFACES = ("Both cylinders are elliptic, with cross-section semi-axes 1 and \u221a2 and "
                 "centre lines one radius above (cylinder 1) and below (cylinder 2) the ball's "
                 "centre; only the part near the ball is drawn. Any two of these surfaces meet "
                 "exactly in the seam.")


def test_ball_zoom_and_surfaces(app):
    chart_id, figure = ball_chart(app)
    preset = figure["layout"]["meta"]["preset"]
    assert (preset["kind"], preset["fill"]) == ("orthographic", 0.675)  # ball ~ 2/3 of the frame
    names = {t.get("name") for t in figure["data"]}
    assert SPHERE in names and not names & {SADDLE, CYLINDER_1, CYLINDER_2}
    assert NOTE_SURFACES not in texts(app)
    for key in ("w_surf_saddle", "w_surf_cylinder1", "w_surf_cylinder2"):
        app.checkbox(key=key).check()
        run(app)
    app.checkbox(key="w_surf_sphere").uncheck()
    run(app)
    current_id, figure = ball_chart(app)
    assert current_id == chart_id
    assert figure["layout"]["scene"]["uirevision"] == "ball-0"        # the camera is kept
    names = [t.get("name") for t in figure["data"]]
    assert {SADDLE, CYLINDER_1, CYLINDER_2} <= set(names) and SPHERE not in names
    assert names.index("Seam") > max(names.index(n) for n in (SADDLE, CYLINDER_1, CYLINDER_2))
    assert NOTE_SURFACES in texts(app)
    go_to(app, "Shadows")                                    # the shadow scene is unaffected
    assert not {SADDLE, CYLINDER_1} & trace_names(scene(app)[2])
    go_to(app, "The ball")
    assert app.checkbox(key="w_surf_cylinder2").value is True
    assert app.checkbox(key="w_surf_sphere").value is False


def test_section_strip_keeps_a_section(app):
    go_to(app, "Shadows")
    section_strip(app).set_value([])          # a click on the selected segment
    run(app)
    assert section_strip(app).value == "Shadows"
    assert app.selectbox(key="w_setup").value == "cubic"


def test_sidebar_blocks_follow_the_section(app):
    def headers():
        return [h.value for h in app.sidebar.header]

    assert headers() == ["Points", "The ball"]
    assert app.toggle(key="w_circle").value is True
    go_to(app, "Shadows")
    assert headers() == ["Points", "Shadows"]
    assert not app.get("toggle") or "w_circle" not in [t.key for t in app.toggle]
    for key in ("w_face", "w_lamp", "w_free", "w_reset_scene"):
        app.button(key=key)
    go_to(app, "Modulo p")
    assert headers() == ["Points", "Modulo p"]
    assert app.selectbox(key="w_prime").value == 7
    assert app.slider(key="w_step").value == 0
    go_to(app, "About")
    assert headers() == ["Points"]


def test_shadow_controls_are_saved_and_separate_from_the_ball(app):
    app.toggle(key="w_circle").set_value(False)
    run(app)
    go_to(app, "Shadows")
    assert app.toggle(key="w_cut_plane").value is True      # not the ball's flag
    set_up(app, "sensor")
    app.radio(key="w_rays").set_value("Off")
    run(app)
    app.toggle(key="w_lamp_plane").set_value(True)
    run(app)
    app.toggle(key="w_forward_only").set_value(True)
    run(app)
    app.radio(key="w_view").set_value("2D")
    run(app)
    for section in ("About", "The ball", "Shadows"):
        go_to(app, section)
    assert app.selectbox(key="w_setup").value == "sensor"
    assert app.radio(key="w_view").value == "2D"
    app.radio(key="w_view").set_value("3D")
    run(app)
    assert app.radio(key="w_rays").value == "Off"
    assert app.toggle(key="w_lamp_plane").value is True
    assert app.toggle(key="w_forward_only").value is True
    names = trace_names(scene(app)[2])
    assert "Lamp's plane" in names and "Rays" not in names and "Generators" in names
    go_to(app, "The ball")
    assert app.toggle(key="w_circle").value is False


def test_reset_scope(app):
    go_to(app, "Shadows")
    set_up(app, "centre")
    app.button(key="w_face").click()
    run(app)
    app.toggle(key="w_cut_plane").set_value(False)
    run(app)
    choose(app, "S", "5A")
    app.button(key="w_reset").click()                     # Reset example: P and Q only
    run(app)
    assert app.selectbox(key="w_kP").value == 2 and app.selectbox(key="w_kQ").value == 1
    assert app.selectbox(key="w_setup").value == "centre"
    assert app.toggle(key="w_cut_plane").value is False
    _, data, figure = scene(app)
    assert figure["layout"]["scene"]["uirevision"] == "shadow-centre-1"
    assert figure["layout"]["scene"]["camera"]["projection"]["type"] == "orthographic"
    app.button(key="w_reset_scene").click()               # Reset view: this set-up only
    run(app)
    _, data, figure = scene(app)
    assert figure["layout"]["scene"]["uirevision"] == "shadow-centre-2"
    set_up(app, "cubic")
    assert scene(app)[2]["layout"]["scene"]["uirevision"] == "shadow-cubic-0"
    go_to(app, "The ball")
    assert ball_chart(app)[1]["layout"]["scene"]["uirevision"] == "ball-0"
    assert app.toggle(key="w_circle").value is True


def test_step_through_the_walk(app):
    go_to(app, "Modulo p")
    assert not any(t.startswith("Step ") for t in texts(app))
    for k in range(1, 4):
        app.button(key="w_step_next").click()
        run(app)
    assert app.slider(key="w_step").value == 3
    assert "Step 3: 3A = (3, 4), the mark 3A, after 3 additions of A from O." in texts(app)
    app.button(key="w_step_prev").click()
    run(app)
    assert "Step 2: 2A = (1, 0), the mark T, after 2 additions of A from O." in texts(app)
    for k, (x, y) in enumerate(WALK_7[1:8], start=1):
        app.slider(key="w_step").set_value(k)
        run(app)
        body = "\n".join(texts(app))
        assert f"= ({x}, {y})" in body
    app.slider(key="w_step").set_value(8)
    run(app)
    assert "Step 8: 8A = (0, 1) = O. Eight additions of A close the walk." in texts(app)
    assert app.button(key="w_step_next").disabled
    app.selectbox(key="w_prime").set_value(23)
    run(app)
    body = "\n".join(texts(app))
    assert "Eight additions of A close the walk." in body
    assert "The walk visits the eight marks only, not the other affine points." in body
    assert "### T + A = 3A" in body                        # P and Q are untouched


def test_scene_labels_for_finite_backward_and_missing_shadows(app):
    go_to(app, "Shadows")
    _, _, figure = scene(app)
    labels = labels_of(figure)
    for text in ("P = T", "Q = A", "R = 5A", "P + Q = 3A", "S (lamp)", "O",
                 "P\u2032", "Q\u2032", "R\u2032", "(P + Q)\u2032"):
        assert text in labels
    assert [a["text"] for a in figure["layout"]["annotations"]] == ["screen x \u2212 z = 1"]
    assert "limit at S" in labels
    assert not omitted_label(app)
    # forward projections only: R' = 5A' lies behind the lamp and is listed, not drawn;
    # the 2D reference stays complete and names it
    app.toggle(key="w_forward_only").set_value(True)
    run(app)
    labels = labels_of(scene(app)[2])
    assert "R\u2032" not in labels and "P\u2032" in labels
    assert any(t.startswith("Forward projections only: R\u2032") for t in texts(app))
    assert omitted_label(app) == ["omitted in 3D: R = 5A"]
    # a point of the lamp's plane has no finite image
    app.toggle(key="w_forward_only").set_value(False)
    run(app)
    choose(app, "O", "T")
    names = trace_names(scene(app)[2])
    assert "Rays to infinity" in names
    assert "P\u2032 is at infinity: its ray is parallel to the screen." in texts(app)
    # a finite shadow outside the crop is reported with its coordinates
    app.radio(key="w_mode").set_value("Free points")
    run(app)
    app.slider(key="w_sP").set_value(0.45)
    run(app)
    assert any(t.startswith("P\u2032 lies outside this screen at (X, Y) = (")
               for t in texts(app))
    # P = S on the cubic: the limit at (0, 0) and the tangent at S, no zero-length ray
    app.radio(key="w_mode").set_value("Eight marks")
    run(app)
    choose(app, "S", "T")
    _, _, figure = scene(app)
    assert "P\u2032: limit at S" in labels_of(figure)
    assert "Tangent at S" in trace_names(figure)
    for flat in flat_figures(app):
        assert next(t for t in flat["data"] if t.get("name") == "P")["marker"]["symbol"] == "circle-open"


def test_scene_trace_roles(app):
    go_to(app, "Shadows")
    names = trace_names(scene(app)[2])
    for name in ("Sphere", "Seam", "Screen x \u2212 z = 1", "Projected curve, forward",
                 "Projected curve, backward", "Limit at S", "Cutting plane",
                 "Cutting plane trace", "Axis SO", "Half-turn", "Half-turn on the screen",
                 "Reflection axis Y = 0", "Rays", "Rays behind the lamp", "Lamp S"):
        assert name in names
    set_up(app, "centre")
    _, _, figure = scene(app)
    names = trace_names(figure)
    assert "Crossings" in names and "Lamp C" in names
    assert not names & {"Half-turn", "Axis SO", "Half-turn on the screen"}
    assert all(not a["text"].startswith("R") for a in figure["layout"]["scene"]["annotations"])
    assert "w_flip" not in [t.key for t in app.toggle]
    app.button(key="w_lamp").click()
    run(app)
    names = trace_names(scene(app)[2])
    assert "Sphere" not in names and "Lamp C" not in names
    assert ("From the lamp each visible seam point covers its own image; a backward image "
            "has no visible partner. Click Eye at the lamp again to aim at a changed "
            "selection.") in texts(app)
    assert NOTE_DASHED in texts(app)


def test_scene_identity_and_camera_revisions(app):
    go_to(app, "Shadows")
    chart_id, data, initial = scene(app)
    assert data["view"] == "shadow-cubic"
    assert initial["layout"]["scene"]["uirevision"] == "shadow-cubic-0"
    for axis in ("xaxis", "yaxis", "zaxis"):
        assert initial["layout"]["scene"][axis]["range"] == [-10, 10]
    camera = initial["layout"]["scene"]["camera"]
    # P and Q edits, labels and display toggles keep the chart and its revision
    choose(app, "A", "3A")
    app.checkbox(key="w_labels").uncheck()
    run(app)
    app.toggle(key="w_screen_fill").set_value(False)
    run(app)
    current_id, _, figure = scene(app)
    assert current_id == chart_id
    assert figure["data"] != initial["data"]
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-0"
    assert figure["layout"]["scene"]["camera"] == camera
    for axis in ("xaxis", "yaxis", "zaxis"):
        assert figure["layout"]["scene"][axis]["range"] == [-10, 10]
    # presets are actions: each advances the revision and supplies its camera
    app.button(key="w_face").click()
    run(app)
    _, _, figure = scene(app)
    face = figure["layout"]["scene"]["camera"]
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-1"
    assert face["projection"]["type"] == "orthographic"
    assert face["up"] == {"x": 0, "y": 1, "z": 0}
    app.button(key="w_lamp").click()
    run(app)
    _, _, figure = scene(app)
    lamp = figure["layout"]["scene"]["camera"]
    scale = figure["layout"]["scene"]["aspectratio"]["x"]
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-2"
    assert lamp["projection"]["type"] == "perspective"
    assert lamp["eye"] == pytest.approx({"x": 0, "y": -scale / 20, "z": 0})   # k = 1/20
    # another set-up has its own chart and revision; the cubic's is kept
    set_up(app, "sensor")
    other_id, data, figure = scene(app)
    assert other_id != chart_id and data["view"] == "shadow-sensor"
    assert figure["layout"]["scene"]["uirevision"] == "shadow-sensor-0"
    set_up(app, "cubic")
    back_id, _, figure = scene(app)
    assert back_id == chart_id
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-2"
    app.button(key="w_free").click()
    run(app)
    _, _, figure = scene(app)
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-3"
    assert figure["layout"]["scene"]["camera"] == camera


FAR_NOTE = "Farther along the pane: Q\u2032. Whole pane shows the full rectangle."


def test_free_frames_the_construction_and_whole_pane_shows_all(app):
    go_to(app, "Shadows")
    _, _, figure = scene(app)
    preset = figure["layout"]["meta"]["preset"]
    assert (preset["kind"], preset["frame"]) == ("perspective", "construction")
    assert figure["layout"]["scene"]["camera"]["projection"]["type"] == "perspective"
    assert set(preset["rolls"]) == {"landscape", "portrait"}
    assert FAR_NOTE in texts(app)
    app.button(key="w_whole").click()
    run(app)
    _, _, figure = scene(app)
    assert figure["layout"]["scene"]["uirevision"] == "shadow-cubic-1"
    assert figure["layout"]["meta"]["preset"]["frame"] == "whole"
    assert FAR_NOTE not in texts(app)
    assert flat_figures(app)[0]["layout"]["yaxis"]["range"] == [-32, 32]   # still complete
    choose(app, "A", "T")                                    # selection edits keep the view
    assert scene(app)[2]["layout"]["scene"]["uirevision"] == "shadow-cubic-1"
    app.button(key="w_free").click()
    run(app)
    assert scene(app)[2]["layout"]["scene"]["uirevision"] == "shadow-cubic-2"
    for setup in ("centre", "sensor"):                       # the same actions everywhere
        set_up(app, setup)
        app.button(key="w_whole")
        assert scene(app)[2]["layout"]["meta"]["preset"]["frame"] == "construction"


def test_labels_near_the_right_edge_turn_left(app):
    go_to(app, "Shadows")

    def positions(fig: dict) -> dict:
        (labels,) = [t for t in fig["data"] if t.get("mode") == "text"]
        return dict(zip(labels["text"], labels["textposition"]))

    cubic = positions(flat_figures(app)[0])
    assert cubic["Q = A"] == "top left"            # X = 9.22, in the right fifth of [-0.6, 10.4]
    assert cubic["P = T"] == "top right"
    set_up(app, "sensor")
    sensor = positions(flat_figures(app)[0])
    assert sensor["P + Q = 3A"] == "top left"      # a = 1.81 > 2.3 - 0.2 * 4.6
    assert sensor["R = 5A"] == "top right"


def test_dark_charts_and_line_styles(app):
    theme = (APP.parent / ".streamlit" / "config.toml").read_text()
    assert 'base = "dark"' in theme and 'primaryColor = "#f2c14e"' in theme
    assert not (APP.parent / ".streamlit" / "secrets.toml").exists()
    _, ball = ball_chart(app)
    assert ball["layout"]["paper_bgcolor"] == "#0e1117"
    assert any(t.get("name") == "Seam" and t["line"]["color"] == "#f2c14e" for t in ball["data"])
    go_to(app, "Shadows")
    reference, near = flat_figures(app)
    for fig in (reference, near):
        assert fig["layout"]["paper_bgcolor"] == fig["layout"]["plot_bgcolor"] == "#0e1117"
    curves = {t["name"]: t for t in reference["data"] if t.get("legendgroup") in
              ("forward", "backward")}
    assert curves["forward"]["line"]["dash"] == "solid"
    assert curves["backward"]["line"]["dash"] == "dash"
    assert curves["forward"]["line"]["color"] == curves["backward"]["line"]["color"] == "#e4572e"
    assert [t["name"] for t in reference["data"] if t.get("showlegend", True)] == [
        "forward", "backward"]
    assert reference["layout"]["xaxis"]["range"] == [-0.6, 10.4]
    assert reference["layout"]["yaxis"]["range"] == [-32, 32]
    texts_2d = [t for t in reference["data"] if t.get("mode") == "text"]
    assert any("limit at S" in label for t in texts_2d for label in t["text"])
    go_to(app, "Modulo p")
    (grid,) = flat_figures(app)
    assert grid["layout"]["plot_bgcolor"] == "#0e1117"
    assert next(t for t in grid["data"] if t["name"] == "Solutions")["marker"]["color"] == (
        "#f2c14e")


# ---------------------------------------------------------------------------
# Opt-in Chromium checks against a running app (AppTest cannot run chart JavaScript)
# ---------------------------------------------------------------------------

BROWSER = pytest.mark.skipif(not os.environ.get("DEMO_BROWSER_URL"),
                             reason="Set DEMO_BROWSER_URL to a running demo for the Chromium check")
BALL = '.scene-plot[data-view="ball"]'
CUBIC = '.scene-plot[data-view="shadow-cubic"]'
CENTRE = '.scene-plot[data-view="shadow-centre"]'
PROJECT_JS = """([g, pts]) => {
    const sc = g._fullLayout.scene._scene, cp = sc.glplot.cameraParams, ds = sc.dataScale;
    const box = sc.container.getBoundingClientRect();
    const mul = (m, v) => [0, 1, 2, 3].map(
        r => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3]);
    return pts.map(p => {
        const v = mul(cp.projection, mul(cp.view, mul(cp.model,
            [p[0] * ds[0], p[1] * ds[1], p[2] * ds[2], 1])));
        return [(v[0] / v[3] + 1) / 2 * box.width, (1 - v[1] / v[3]) / 2 * box.height];
    });
}"""


class Browser:
    """A Chromium page on the running app, with waits and camera readers."""

    def __init__(self, page):
        self.page = page
        self.errors: list[str] = []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.goto(os.environ["DEMO_BROWSER_URL"])

    def ready(self, selector: str) -> None:
        self.page.wait_for_function("""s => {
            const g = document.querySelector(s);
            return g?._fullLayout?.scene?._scene?.glplot != null &&
                document.querySelector('[data-testid=stApp]')?.getAttribute(
                    'data-test-script-state') === 'notRunning';
        }""", arg=selector)
        self.page.wait_for_timeout(400)

    def camera(self, selector: str) -> list[float]:
        return self.page.locator(selector).evaluate("""g => {
            const c = g._fullLayout.scene._scene.getCamera();
            return ['eye', 'up', 'center'].flatMap(v => ['x', 'y', 'z'].map(k => c[v][k]));
        }""")

    def project(self, selector: str, pts) -> list[list[float]]:
        graph = self.page.locator(selector).element_handle()
        return self.page.evaluate(PROJECT_JS, [graph, [list(map(float, q)) for q in pts]])

    def drag(self, selector: str) -> None:
        box = self.page.locator(selector).bounding_box()
        self.page.mouse.move(box["x"] + box["width"] * .45, box["y"] + 250)
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + box["width"] * .7, box["y"] + 310, steps=12)
        # Let the 3D drag settle before releasing, so the final relayout
        # event and the rendered camera describe the same orientation.
        self.page.wait_for_timeout(500)
        self.page.mouse.up()
        self.page.wait_for_timeout(300)

    def button(self, name: str) -> None:
        self.page.get_by_role("button", name=name, exact=True).first.click()

    def choose(self, label: str, option: str) -> None:
        box = self.page.locator("[data-testid=stSelectbox]").filter(has_text=label).first
        box.locator("div[data-baseweb=select]").click()
        self.page.get_by_role("option", name=option, exact=True).click()


def chromium(p):
    """Chromium with software WebGL; DEMO_CHROMIUM may name an installed executable."""
    options = {"headless": True, "args": ["--no-sandbox", "--enable-unsafe-swiftshader",
                                          "--use-angle=swiftshader"]}
    if os.environ.get("DEMO_CHROMIUM"):
        options["executable_path"] = os.environ["DEMO_CHROMIUM"]
    return p.chromium.launch(**options)


@BROWSER
def test_camera_in_chromium():
    """Exercise real drags and keyboard input on the ball."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = chromium(p)
        try:
            b = Browser(browser.new_page(viewport={"width": 1440, "height": 1100}))
            page = b.page
            b.ready(BALL)
            default = b.camera(BALL)
            # The ball fills about two thirds of the scene's smaller side; labels stay inside.
            box = _box(b, BALL)
            outline = _ball_outline(b, BALL)
            assert 0.62 <= np.ptp(outline, axis=0).max() / min(box) <= 0.72
            anchors = np.array(page.locator(BALL).evaluate(
                "g => g._fullLayout.scene.annotations.map(a => [a.x, a.y, a.z])"))
            px = np.array(b.project(BALL, anchors))
            assert np.all(px >= 40) and np.all(px[:, 0] <= box[0] - 40)
            assert np.all(px[:, 1] <= box[1] - 40)
            page.get_by_text("Free points", exact=True).click()
            page.get_by_role("slider").first.wait_for()
            b.ready(BALL)
            b.drag(BALL)
            rotated = b.camera(BALL)
            assert rotated != pytest.approx(default, abs=1e-3)
            for index in (0, 1):
                slider = page.get_by_role("slider").nth(index)
                old_value = slider.get_attribute("aria-valuenow")
                role = ("P", "Q")[index]
                old_point = page.locator(BALL).evaluate(
                    "(g, role) => g.data.find(t => t.name === role).hovertext[0]", role)
                slider.press("ArrowRight")
                page.wait_for_function(
                    "([i, old]) => document.querySelectorAll('[role=slider]')[i]"
                    ".getAttribute('aria-valuenow') !== old", arg=[index, old_value])
                page.wait_for_function(
                    "([s, role, old]) => { const point = document.querySelector(s)"
                    "?.data?.find(t => t.name === role)?.hovertext[0];"
                    " return point != null && point !== old; }",
                    arg=[BALL, role, old_point])
                b.ready(BALL)
                assert b.camera(BALL) == pytest.approx(rotated, abs=1e-6)

            page.get_by_text("Show cutting circle", exact=True).click()
            page.wait_for_function("s => { const data = document.querySelector(s)?.data;"
                                   " return data && !data.some(t => t.name === 'Cutting circle'); }",
                                   arg=BALL)
            b.ready(BALL)
            assert b.camera(BALL) == pytest.approx(rotated, abs=1e-6)
            page.set_viewport_size({"width": 1080, "height": 1100})
            b.ready(BALL)
            assert b.camera(BALL) == pytest.approx(rotated, abs=1e-6)
            b.button("About")
            page.get_by_text("F. Jribi", exact=True).wait_for()
            b.button("The ball")
            b.ready(BALL)
            assert b.camera(BALL) == pytest.approx(rotated, abs=1e-6)
            b.button("Reset example")
            page.get_by_role("heading", name="T + A = 3A", exact=True).wait_for()
            b.ready(BALL)
            assert b.camera(BALL) == pytest.approx(rotated, abs=1e-6)
            # Reset view refits the preset to the scene's present size: compare at the start's.
            page.set_viewport_size({"width": 1440, "height": 1100})
            b.ready(BALL)
            b.button("Reset view")
            page.wait_for_function("s => document.querySelector(s)?.layout?.uirevision === 'ball-1'",
                                   arg=BALL)
            b.ready(BALL)
            assert b.camera(BALL) == pytest.approx(default, abs=1e-6)
            assert not b.errors
        finally:
            browser.close()


def _box(b, selector: str) -> tuple[float, float]:
    return tuple(b.page.locator(selector).evaluate(
        "g => { const r = g._fullLayout.scene._scene.container.getBoundingClientRect();"
        " return [r.width, r.height]; }"))


def _ball_outline(b, selector: str) -> np.ndarray:
    """Pixel outline of the unit ball: projections of its points along the view's edge."""
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    u, v = np.meshgrid(t, np.linspace(-np.pi / 2, np.pi / 2, 25))
    pts = np.c_[(np.cos(v) * np.cos(u)).ravel(), (np.cos(v) * np.sin(u)).ravel(),
                np.sin(v).ravel()]
    return np.array(b.project(selector, pts))


def _inside(px: np.ndarray, box, margin: float = 0.0) -> bool:
    w, h = box
    return bool(np.all(px[:, 0] >= margin * w) and np.all(px[:, 0] <= (1 - margin) * w)
                and np.all(px[:, 1] >= margin * h) and np.all(px[:, 1] <= (1 - margin) * h))


@BROWSER
def test_shadow_scene_in_chromium():
    """The worked example, the camera presets, Whole pane, Forward projections only,
    saved views and resizing of the 3D scene."""
    playwright = pytest.importorskip("playwright.sync_api")
    import seam_math as sm

    marks = {str(r.name): np.asarray(r.xyz, float) for r in sm.marks()}
    window = np.array([[-0.6, -32], [10.4, -32], [10.4, 32], [-0.6, 32]], float)
    corners = sm.chart_to_world(window, "cubic")
    lamp = np.array([0.0, -1.0, 0.0])
    with playwright.sync_playwright() as p:
        browser = chromium(p)
        try:
            b = Browser(browser.new_page(viewport={"width": 1440, "height": 1100}))
            page = b.page
            b.ready(BALL)
            ball = page.locator(BALL).evaluate(
                "g => g.layout.scene.annotations.map(a => a.text)")
            assert {"S", "P = T", "Q = A", "R = 5A"} <= set(ball)
            b.button("Shadows")
            b.ready(CUBIC)
            # T + A on the cubic pane: three finite chord images, 5A behind the lamp with a
            # dashed extension, and the flip ending at 3A on the ball and at (P + Q)'.
            figure = page.locator(CUBIC).evaluate(
                "g => g._fullData.map(t => ({name: t.name, x: Array.from(t.x ?? []),"
                " y: Array.from(t.y ?? []), z: Array.from(t.z ?? []), dash: t.line?.dash}))")
            by_name = {t["name"]: t for t in figure}
            for role in ("P", "Q", "R", "P + Q"):
                assert f"Image of {role}" in by_name
            assert by_name["Rays behind the lamp"]["dash"] == "dash"
            assert by_name["Projected curve, backward"]["dash"] == "dash"
            assert by_name["Projected curve, forward"]["dash"] == "solid"
            arc = by_name["Half-turn"]
            assert [arc["x"][-1], arc["y"][-1], arc["z"][-1]] == pytest.approx(
                marks["3A"], abs=1e-5)
            flip = by_name["Half-turn on the screen"]
            end = sm.world_to_chart(np.array([flip["x"][-1], flip["y"][-1], flip["z"][-1]]),
                                    "cubic")
            assert end == pytest.approx((0.433691, 1.347715), abs=1e-4)

            # Free (the opening view): inclined, perspective, framed on the construction;
            # the ball about 38 percent of the height in the upper-left half, the near-origin
            # images in view, the pane receding with its far end (positive Y) up and right.
            box = _box(b, CUBIC)
            assert box[0] > box[1]
            assert page.locator(CUBIC).evaluate(
                "g => g._fullLayout.scene.camera.projection.type") == "perspective"
            outline = _ball_outline(b, CUBIC)
            assert 0.33 <= np.ptp(outline[:, 1]) / box[1] <= 0.43
            centre = np.array(b.project(CUBIC, [[0.0, 0.0, 0.0]]))[0]
            assert centre[0] < box[0] / 2 and centre[1] < box[1] / 2
            near = sm.chart_to_world(np.array([[0, 0], [2, 4], [0.433691, 1.347715],
                                               [0.433691, -1.347715]], float), "cubic")
            assert _inside(np.array(b.project(CUBIC, near)), box, 0.02)
            ends = np.array(b.project(CUBIC, sm.chart_to_world(
                np.array([[5.0, 0.0], [5.0, 16.0]], float), "cubic")))
            assert ends[1, 0] > ends[0, 0] and ends[1, 1] < ends[0, 1]
            free = b.camera(CUBIC)
            b.drag(CUBIC)
            turned = b.camera(CUBIC)
            assert turned != pytest.approx(free, abs=1e-3)
            # P and Q edits, display toggles, navigation and another set-up keep the view
            b.choose("Q", "5A")
            page.wait_for_function("s => document.querySelector(s)?.layout?.scene?.annotations"
                                   "?.some(a => a.text === 'Q = 5A')", arg=CUBIC)
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)
            page.get_by_text("More display options", exact=True).click()
            page.get_by_text("Screen fill", exact=True).click()
            page.wait_for_function("s => !document.querySelector(s)?.data?.some("
                                   "t => t.name === 'Screen fill')", arg=CUBIC)
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)
            b.button("About")
            page.get_by_text("F. Jribi", exact=True).wait_for()
            b.button("Shadows")
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)
            b.choose("Set-up", "Centre lamp, quartic")
            b.ready(CENTRE)
            assert b.camera(CENTRE) != pytest.approx(turned, abs=1e-3)
            b.choose("Set-up", "Textbook cubic, lamp at S")
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)
            b.button("Reset example")
            page.wait_for_function("s => document.querySelector(s)?.layout?.scene?.annotations"
                                   "?.some(a => a.text === 'Q = A')", arg=CUBIC)
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)

            # Forward projections only: no backward parts in 3D; the 2D plot names R = 5A.
            toggle = page.get_by_text("Forward projections only", exact=True)
            if not toggle.is_visible():          # the expander closes on navigation
                page.get_by_text("More display options", exact=True).click()
            toggle.click()
            page.wait_for_function("s => !document.querySelector(s)?.data?.some("
                                   "t => t.name === 'Projected curve, backward')", arg=CUBIC)
            b.ready(CUBIC)
            names = page.locator(CUBIC).evaluate("g => g.data.map(t => t.name)")
            assert "Image of R" not in names and "Rays behind the lamp" not in names
            assert "Limit at S" in names
            page.get_by_text("omitted in 3D: R = 5A", exact=True).wait_for()
            assert b.camera(CUBIC) == pytest.approx(turned, abs=1e-6)
            toggle.click()
            page.wait_for_function("s => document.querySelector(s)?.data?.some("
                                   "t => t.name === 'Projected curve, backward')", arg=CUBIC)
            b.ready(CUBIC)

            # Face the screen: the crop is an upright rectangle, centred, true shape, in view.
            b.button("Face the screen")
            page.wait_for_function("s => document.querySelector(s)?.dataset.revision"
                                   " === 'shadow-cubic-1'", arg=CUBIC)
            b.ready(CUBIC)
            px = np.array(b.project(CUBIC, corners))
            assert abs(px[0, 1] - px[1, 1]) < 0.5 and abs(px[0, 0] - px[3, 0]) < 0.5
            assert px[1, 0] > px[0, 0] and px[3, 1] < px[0, 1]
            width, height = px[1, 0] - px[0, 0], px[0, 1] - px[3, 1]
            physical = np.linalg.norm(corners[1] - corners[0]) / np.linalg.norm(
                corners[3] - corners[0])
            assert width / height == pytest.approx(physical, rel=1e-6)
            box = _box(b, CUBIC)
            assert _inside(px, box, 0.03) and _inside(_ball_outline(b, CUBIC), box, 0.03)
            assert np.mean(px, axis=0) == pytest.approx(np.array(box) / 2, abs=1.0)

            # Whole pane: the same inclination, drawn back to the pane, the lamp and the ball.
            b.button("Whole pane")
            page.wait_for_function("s => document.querySelector(s)?.dataset.revision"
                                   " === 'shadow-cubic-2'", arg=CUBIC)
            b.ready(CUBIC)
            px = np.array(b.project(CUBIC, np.vstack([corners, lamp])))
            assert _inside(px, box, 0.03) and _inside(_ball_outline(b, CUBIC), box, 0.03)
            assert page.locator(CUBIC).evaluate(
                "g => g._fullLayout.scene.camera.projection.type") == "perspective"

            # Eye at the lamp: each visible forward seam point covers its image.
            b.button("Eye at the lamp")
            page.wait_for_function("s => document.querySelector(s)?.dataset.revision"
                                   " === 'shadow-cubic-3'", arg=CUBIC)
            b.ready(CUBIC)

            def overlap() -> tuple[float, int]:
                t = np.linspace(0, 2 * np.pi, 361)[:-1] + 1e-3
                sh = sm.screen_shadow(t, "cubic")
                seam = sm.seam(t)[sh["forward"]]
                a = np.array(b.project(CUBIC, seam))
                c = np.array(b.project(CUBIC, sh["H"][sh["forward"]]))
                w, h = _box(b, CUBIC)
                seen = (a[:, 0] >= 0) & (a[:, 0] <= w) & (a[:, 1] >= 0) & (a[:, 1] <= h)
                return float(np.linalg.norm(a - c, axis=1)[seen].max()), int(seen.sum())

            worst, seen = overlap()
            assert worst <= 1.0 and seen >= 10
            names = page.locator(CUBIC).evaluate("g => g.data.map(t => t.name)")
            assert "Sphere" not in names and "Lamp S" not in names
            page.set_viewport_size({"width": 1080, "height": 900})
            b.ready(CUBIC)
            worst, seen = overlap()
            assert worst <= 1.0 and seen >= 10
            lamp_view = b.camera(CUBIC)
            page.set_viewport_size({"width": 1440, "height": 1100})
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(lamp_view, abs=1e-6)

            # Reset view restores the Free preset of this set-up.
            b.button("Reset view")
            page.wait_for_function("s => document.querySelector(s)?.dataset.revision"
                                   " === 'shadow-cubic-4'", arg=CUBIC)
            b.ready(CUBIC)
            assert b.camera(CUBIC) == pytest.approx(free, abs=1e-6)
            assert not b.errors
        finally:
            browser.close()

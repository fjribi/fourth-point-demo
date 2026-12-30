"""Screen geometry, singularities and drawing fixtures. Author: F. Jribi."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import seam_math as sm


MARKS = sm.marks()
TAU = 2*np.pi
O, S = np.pi/2, 3*np.pi/2
PROJECTIONS = (sm.project_centre, sm.project_cubic, sm.project_sensor)
RECT = ((-1, 1), (-1, 1))
CUTS = ((2, 1), (1, 1), (4, 2), (0, 2), (4, 4), (0, 0))


def assert_plane(points, normal, offset):
    residual = np.abs(points @ normal-offset)
    scale = 1+np.linalg.norm(points, axis=-1)*np.linalg.norm(normal)+abs(offset)
    assert np.all(residual/scale < 1e-12)


def assert_line(points, line):
    homogeneous = np.concatenate((points, np.ones(points.shape[:-1]+(1,))), axis=-1)
    scale = np.linalg.norm(homogeneous, axis=-1)*np.linalg.norm(line)
    assert np.all(np.abs(homogeneous @ line)/scale < 1e-12)


def assert_boundary(points, rect):
    bounds = np.asarray(rect)
    assert np.all(points >= bounds[:, 0]-1e-12)
    assert np.all(points <= bounds[:, 1]+1e-12)
    distances = np.minimum(abs(points-bounds[:, 0]), abs(points-bounds[:, 1]))
    assert np.all(np.min(distances, axis=-1) < 1e-12)


@pytest.mark.parametrize("setup,lamp,origin,normal,e1,e2,scale,names,crop,label", [
    ("centre", [0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1],
     ("u", "v"), ((-4, 4), (-1.2, 1.2)), "x = 1"),
    ("cubic", [0, -1, 0], [.5, -1, -.5], np.array([1, 0, -1])/np.sqrt(2),
     np.array([1, 0, 1])/np.sqrt(2), [0, 1, 0], [2*np.sqrt(2), 4], ("X", "Y"),
     ((-.6, 10.4), (-4, 32)), "x − z = 1"),
    ("sensor", [0, -1, 0], [0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1],
     ("a", "b"), ((-2.3, 2.3), (-2.3, 2.3)), "y = 0"),
])
def test_frames(setup, lamp, origin, normal, e1, e2, scale, names, crop, label):
    assert sm.SETUPS == ("centre", "cubic", "sensor")
    assert sm.LAMP_PLANE_RADIUS == 2.25
    frame = sm.screen_frame(setup)
    for key, expected in (("lamp", lamp), ("origin", origin), ("normal", normal),
                          ("e1", e1), ("e2", e2), ("A", np.diag(scale)), ("b", [0, 0])):
        assert_array_equal(frame[key], expected)
        assert frame[key].dtype == np.float64
    basis = np.stack((frame["e1"], frame["e2"], frame["normal"]))
    assert_allclose(basis @ basis.T, np.eye(3), atol=3e-16, rtol=0)
    assert frame["h"] > 0
    assert_allclose(frame["origin"]-frame["lamp"], frame["h"]*frame["normal"], atol=2e-16)
    assert frame["chart_names"] == names and frame["crop"] == crop
    assert frame["lamp_name"] == ("C" if setup == "centre" else "S")
    assert frame["screen_label"] == label
    frame["A"][0, 0] = 123
    frame["lamp"][:] = 123
    assert_array_equal(sm.screen_frame(setup)["A"], np.diag(scale))
    assert_array_equal(sm.screen_frame(setup)["lamp"], lamp)


@pytest.mark.parametrize("setup", sm.SETUPS)
def test_conversions_and_leading_dimensions(setup):
    chart = np.array([[[0, 0], [2, 4]], [[-3, 7], [np.nan, np.nan]]])
    chart.setflags(write=False)
    world = sm.chart_to_world(chart, setup)
    assert world.shape == (2, 2, 3) and world.dtype == np.float64
    a, b = np.moveaxis(chart, -1, 0)
    expected = {"centre": np.stack((np.ones_like(a), a, b), axis=-1),
                "cubic": np.stack((.5+a/4, -1+b/4, -.5+a/4), axis=-1),
                "sensor": np.stack((a, np.zeros_like(a), b), axis=-1)}[setup]
    expected[1, 1] = np.nan
    assert_array_equal(world, expected)
    world.setflags(write=False)
    assert_allclose(sm.world_to_chart(world, setup), chart, atol=1e-15, rtol=0)
    frame = sm.screen_frame(setup)
    assert_plane(world.reshape(-1, 3)[:3]-frame["origin"], frame["normal"], 0)
    q = np.stack(((world-frame["origin"]) @ frame["e1"],
                  (world-frame["origin"]) @ frame["e2"]), axis=-1)
    assert_allclose(q @ frame["A"].T+frame["b"], chart, atol=2e-15, rtol=0)
    assert sm.chart_to_world([0, 0], setup).shape == (3,)
    assert sm.world_to_chart(frame["origin"], setup).shape == (2,)
    assert sm.chart_to_world(np.empty((0, 2)), setup).shape == (0, 3)
    assert sm.world_to_chart(np.empty((0, 3)), setup).shape == (0, 2)


def test_raw_full_line_intersections_and_masks():
    lamp = np.array([0., -1, 0])
    origin, normal = np.zeros(3), np.array([0., 1, 0])
    directions = np.array([[1, 2, 3], [1, -2, 3], [1, 0, 3], [0, 0, 0],
                           [1, 5e-13, 0], [1, -5e-13, 0], [1, 1, 0], [1, -1, 0]])
    points = (lamp+directions).reshape(2, 4, 3)
    points.setflags(write=False)
    H, d = sm.ray_screen(points, lamp, origin, normal)
    assert H.shape == (2, 4, 3) and d.shape == (2, 4)
    assert H.dtype == d.dtype == np.float64
    valid = abs(d) > 1e-12
    assert_array_equal(valid.ravel(), [True, True, False, False, False, False, True, True])
    assert np.all(np.isnan(H[~valid]))
    expected = lamp+(points[valid]-lamp)/d[valid, None]
    assert_array_equal(H[valid], expected)
    assert_plane(H[valid], normal, 0)
    assert np.all(d[valid][[0, 2]] > 0) and np.all(d[valid][[1, 3]] < 0)
    assert_array_equal(sm.ray_screen([0, 1, 0], lamp, origin, normal)[0], origin)
    assert sm.ray_screen(np.empty((0, 3)), lamp, origin, normal)[0].shape == (0, 3)
    assert np.all(np.isfinite(sm.ray_screen(points, lamp, origin, normal, eps=1e-14)[0][1, :2]))


@pytest.mark.parametrize("setup,projection", tuple(zip(sm.SETUPS, PROJECTIONS)))
def test_ordinary_finite_images(setup, projection):
    rng = np.random.default_rng(20261229)
    ordinary = rng.uniform(0, TAU, 48)
    ordinary = ordinary[abs(np.cos(ordinary)) > .2]
    t = np.r_[MARKS.t, ordinary]
    before = t.copy()
    shadow = sm.screen_shadow(t, setup)
    chart, finite = projection(sm.seam(t))
    assert_array_equal(t, before)
    assert_array_equal(shadow["chart"], chart)
    assert_array_equal(shadow["finite"], finite)
    assert_array_equal(shadow["pole"], ~finite)
    active = finite & ~shadow["limit"]
    frame = sm.screen_frame(setup)
    P, H = sm.seam(t)[active], shadow["H"][active]
    assert_plane(H-frame["origin"], frame["normal"], 0)
    cross = np.linalg.norm(np.cross(H-frame["lamp"], P-frame["lamp"]), axis=-1)
    scale = np.linalg.norm(H-frame["lamp"], axis=-1)*np.linalg.norm(P-frame["lamp"], axis=-1)
    assert np.all(cross/scale < 1e-12)
    assert_allclose(sm.world_to_chart(H, setup), chart[active], atol=1e-12, rtol=1e-12)
    raw, d = sm.ray_screen(P, frame["lamp"], frame["origin"], frame["normal"])
    assert_allclose(shadow["d"][active], d, atol=2e-16, rtol=1e-12)
    assert_allclose(H, raw, atol=1e-12, rtol=1e-12)
    assert np.any(shadow["forward"])
    assert bool(np.any(shadow["backward"])) == (setup != "sensor")


def test_mark_statuses_shapes_and_nan_rows():
    expected_signs = ([0, 1, 1, 1, 0, -1, -1, -1],
                      [0, 1, 1, 1, 0, -1, -1, -1], [1, 1, 1, 1, 0, 1, 1, 1])
    for setup, poles, signs in zip(sm.SETUPS, ([0, 4], [0], [4]), expected_signs):
        shadow = sm.screen_shadow(MARKS.t.reshape(2, 4), setup)
        assert shadow["H"].shape == (2, 4, 3)
        assert shadow["chart"].shape == (2, 4, 2)
        for key in ("finite", "forward", "backward", "limit", "pole", "d"):
            assert shadow[key].shape == (2, 4)
            assert shadow[key].dtype == (np.float64 if key == "d" else np.bool_)
        expected = np.zeros(8, dtype=bool)
        expected[poles] = True
        assert_array_equal(shadow["pole"].ravel(), expected)
        assert_array_equal(np.sign(shadow["d"]).ravel(), signs)
        assert_array_equal(shadow["forward"], shadow["finite"] & (shadow["d"] > 1e-12))
        assert_array_equal(shadow["backward"], shadow["finite"] & (shadow["d"] < -1e-12))
        assert np.all(np.isnan(shadow["H"][shadow["pole"]]))
        assert np.all(np.isnan(shadow["chart"][shadow["pole"]]))
        assert np.all(np.isfinite(shadow["H"][shadow["finite"]]))
        scalar = sm.screen_shadow(0., setup)
        assert scalar["chart"].shape == (2,) and scalar["d"].shape == ()
        assert scalar["finite"].shape == ()
        assert_array_equal(sm.screen_shadow(MARKS.t+4*TAU, setup)["pole"], expected)
        assert sm.screen_shadow(np.empty((0, 2)), setup)["H"].shape == (0, 2, 3)


def test_cubic_base_point_continuity_and_tangent():
    shadow = sm.screen_shadow(S, "cubic")
    assert shadow["finite"] and shadow["limit"] and not shadow["pole"]
    assert not shadow["forward"] and not shadow["backward"] and shadow["d"] == 0
    assert_array_equal(shadow["chart"], [0, 0])
    frame = sm.screen_frame("cubic")
    assert_array_equal(shadow["H"], frame["origin"])
    assert np.all(np.isnan(sm.ray_screen(sm.seam(S), frame["lamp"], frame["origin"], frame["normal"])[0]))
    t = S+np.array([-1, 1])[:, None]*10.**(-np.arange(3, 13))
    near = sm.screen_shadow(t, "cubic")
    x = sm.seam(t)[..., 0]
    assert np.all(near["finite"]) and not np.any(near["limit"] | near["pole"])
    assert_allclose(near["chart"][..., 0]/x**2, 1, rtol=2e-6, atol=0)
    assert_allclose(near["chart"][..., 1]/(2*x), 1, rtol=2e-6, atol=0)
    assert np.all(np.diff(np.linalg.norm(near["H"]-frame["origin"], axis=-1), axis=-1) < 0)
    tangent = sm.seam(S, derivative=1)
    assert_allclose(tangent/np.linalg.norm(tangent), frame["normal"], atol=2e-16, rtol=0)


@pytest.mark.parametrize("pole", [O, S])
def test_near_pole_status_relative_limits_and_stable_d(pole):
    t = pole+np.array([-1, 1])[:, None]*10.**(-np.arange(3, 14))
    P = sm.seam(t)
    x, y, _ = np.moveaxis(P, -1, 0)
    shadows = {setup: sm.screen_shadow(t, setup) for setup in sm.SETUPS}
    for setup, projection in zip(sm.SETUPS, PROJECTIONS):
        shadow = shadows[setup]
        assert np.all(shadow["finite"])
        assert not np.any(shadow["limit"] | shadow["pole"])
        assert np.all(np.isfinite(shadow["chart"]))
        assert_array_equal(shadow["chart"], projection(P)[0])
    assert_allclose(shadows["centre"]["chart"][..., 0]*x, y, atol=0, rtol=3e-16)
    assert_allclose(shadows["centre"]["d"]/x, 1, atol=0, rtol=0)
    if pole == O:
        cubic = shadows["cubic"]
        assert_allclose(cubic["chart"][..., 0]*x*x/4, 1, rtol=2e-6, atol=0)
        assert_allclose(cubic["chart"][..., 1]*x**3/8, 1, rtol=2e-6, atol=0)
        assert_allclose(cubic["d"]/(x**3/np.sqrt(2)), 1, rtol=2e-6, atol=0)
        assert not np.any(cubic["forward"][:, 1:] | cubic["backward"][:, 1:])
        assert np.all(np.sign(cubic["d"]) == np.sign(x))
    else:
        sensor = shadows["sensor"]
        assert_allclose(sensor["chart"][..., 0]*x, 1, rtol=2e-6, atol=0)
        assert_allclose(sensor["chart"][..., 1]/sensor["chart"][..., 0], -1, rtol=2e-6, atol=0)
        assert_allclose(sensor["d"]/x**2, 1, rtol=2e-6, atol=0)
        assert not np.any(sensor["backward"])
        assert not np.any(sensor["forward"][:, 4:])
        assert np.all(sensor["d"] > 0)
    assert not np.any(shadows["centre"]["forward"][:, -1] | shadows["centre"]["backward"][:, -1])


def test_negation_on_charts_and_physical_screen():
    points = sm.seam(np.r_[MARKS.t, np.linspace(.13, 6.1, 32)])
    negated = sm.negate(points)
    for setup, projection, signs in (("cubic", sm.project_cubic, [1, -1]),
                                      ("sensor", sm.project_sensor, [-1, -1])):
        chart, finite = projection(points)
        other, other_finite = projection(negated)
        assert_array_equal(other_finite, finite)
        assert_array_equal(other[finite], chart[finite]*signs)
        frame = sm.screen_frame(setup)
        world, flipped = sm.chart_to_world(chart[finite], setup), sm.chart_to_world(other[finite], setup)
        axis = frame["e2"]
        reflected = world-2*((world-frame["origin"]) @ axis)[:, None]*axis
        if setup == "sensor":
            reflected = 2*frame["origin"]-world
        assert_allclose(flipped, reflected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("setup", ["cubic", "sensor"])
def test_s_cut_traces_and_inherited_contacts(setup):
    frame = sm.screen_frame(setup)
    for i, j in CUTS:
        result = sm.add_geometric(MARKS[i].t, MARKS[j].t)
        normal, offset = result[2]
        parameters, counts = result[3]
        trace = sm.screen_trace(normal, offset, setup)
        assert_allclose(trace["chart_line"], sm.project_plane(result[2], setup)/(4 if setup == "cubic" else 1),
                        atol=2e-16, rtol=1e-14)
        inherited = counts-(parameters == S)
        assert np.sum(inherited) == 3
        shadow = sm.screen_shadow(parameters, setup)
        finite = shadow["finite"] & (inherited > 0)
        assert_line(shadow["chart"][finite], trace["chart_line"])
        for t in parameters[(inherited > 0) & shadow["pole"]]:
            direction = [0, 1, 0] if setup == "cubic" else [1, -1, 0]
            assert_allclose(np.dot(trace["chart_line"], direction), 0, atol=1e-12, rtol=0)
        assert trace["parallel"] == (setup == "cubic" and i == j == 0)
        if trace["segment"] is not None:
            segment = trace["segment"]
            assert segment.shape == (2, 3)
            assert_plane(segment, normal, offset)
            assert_plane(segment-frame["origin"], frame["normal"], 0)
            assert_boundary(sm.world_to_chart(segment, setup), frame["crop"])
        else:
            assert trace["parallel"]
        for t, multiplicity in zip(parameters, inherited):
            if multiplicity < 2 or not sm.screen_shadow(t, setup)["finite"]:
                continue
            if t == S:
                assert setup == "cubic" and multiplicity == 2
                assert_allclose(trace["chart_line"][1:], 0, atol=1e-15)
                continue
            P = sm.seam(t)-frame["lamp"]
            v, w = sm.seam(t, derivative=1), sm.seam(t, derivative=2)
            d, dp, ddp = (a @ frame["normal"] for a in (P, v, w))
            first = frame["h"]*(v/d-P*dp/d**2)
            second = frame["h"]*(w/d-2*v*dp/d**2-P*ddp/d**2+2*P*dp**2/d**3)
            for derivative in (first, second)[:multiplicity-1]:
                q = np.array([derivative @ frame["e1"], derivative @ frame["e2"]])
                dc = frame["A"] @ q
                residual = abs(trace["chart_line"][:2] @ dc)
                assert residual/(1+np.linalg.norm(dc)*np.linalg.norm(trace["chart_line"][:2])) < 1e-12


def test_worked_trace_fixture_and_both_d_signs():
    trace = sm.screen_trace(*sm.cut_plane(MARKS[2].t, MARKS[1].t), "cubic")
    line = trace["chart_line"]/(-trace["chart_line"][1])
    assert_allclose(line, [2+np.sqrt(2), -1, -2*np.sqrt(2)], atol=2e-15, rtol=0)
    shadow = sm.screen_shadow(MARKS.t[[2, 1, 5]], "cubic")
    assert_line(shadow["chart"], line)
    assert_array_equal(np.sign(shadow["d"]), [1, 1, -1])
    assert_array_equal(shadow["backward"], [False, False, True])


def test_centre_sections_use_their_own_hits_and_antipodal_convention():
    for i, j in (*CUTS, (2, 6), (0, 4)):
        plane, (parameters, _) = sm.centre_section(MARKS[i].t, MARKS[j].t)
        trace = sm.screen_trace(*plane, "centre")
        shadow = sm.screen_shadow(parameters, "centre")
        assert_line(shadow["chart"][shadow["finite"]], trace["chart_line"])
        if np.any(shadow["pole"]):
            assert_allclose(trace["chart_line"] @ [1, 0, 0], 0, atol=1e-12, rtol=0)
        assert_allclose(trace["chart_line"], sm.project_plane(plane, "centre"), atol=0, rtol=0)
        if (i, j) in ((2, 6), (0, 4)):
            assert_array_equal(plane[0], [0, 0, 1])
            assert_array_equal(parameters, [0, O, np.pi, S])
            assert_array_equal(trace["chart_line"], [0, 1, 0])
        if trace["segment"] is not None:
            assert_plane(trace["segment"], *plane)
    shared = sm.screen_shadow(MARKS.t[[2, 6]], "centre")["chart"]
    assert_array_equal(shared, [[0, 0], [0, 0]])
    centre_plane, _ = sm.centre_section(MARKS[2].t, MARKS[1].t)
    R = sm.add_geometric(MARKS[2].t, MARKS[1].t)[1]
    assert abs(R @ centre_plane[0]) > .1


@pytest.mark.parametrize("setup", sm.SETUPS)
def test_general_traces_parallel_miss_and_rectangle_contact(setup):
    frame = sm.screen_frame(setup)
    normal = frame["normal"]
    for shift in (0, 1):
        trace = sm.screen_trace(normal, normal @ frame["origin"]+shift, setup)
        assert trace["parallel"] and trace["segment"] is None
        assert_allclose(trace["q_line"][:2], 0, atol=2e-17)
        assert_allclose(trace["chart_line"][:2], 0, atol=2e-17)
    m = frame["e1"]
    trace = sm.screen_trace(m, m @ frame["origin"]+100, setup, rect=RECT)
    assert not trace["parallel"] and trace["segment"] is None
    for desired in ([1., 0, -1], [1., 1, -2], [1., -1, 0]):
        coefficients = frame["A"].T @ np.asarray(desired[:2])
        m = coefficients[0]*frame["e1"]+coefficients[1]*frame["e2"]
        offset = m @ frame["origin"]-desired[2]
        length = np.linalg.norm(m)
        trace = sm.screen_trace(m/length, offset/length, setup, rect=RECT)
        segment = trace["segment"]
        assert segment is not None
        assert_plane(segment, m/length, offset/length)
        chart = sm.world_to_chart(segment, setup)
        assert_boundary(chart, RECT)
        assert_line(chart, np.asarray(desired))


def test_lamp_plane_metadata_and_real_contact_completeness():
    expected = (("centre", ("O", "S"), (1, 1), (False, False)),
                ("cubic", ("O", "S"), (3, 1), (False, True)),
                ("sensor", ("S",), (2,), (True,)))
    for setup, names, multiplicities, lamps in expected:
        contacts = sm.lamp_plane_contacts(setup)
        assert isinstance(contacts, tuple)
        assert tuple(c["name"] for c in contacts) == names
        assert tuple(c["multiplicity"] for c in contacts) == multiplicities
        assert tuple(c["is_lamp"] for c in contacts) == lamps
        t = np.array([c["t"] for c in contacts])
        assert_array_equal(t, [O, S] if setup != "sensor" else [S])
        frame = sm.screen_frame(setup)
        points = sm.seam(t)
        assert_plane(points-frame["lamp"], frame["normal"], 0)
        assert np.all(np.linalg.norm(points-frame["lamp"], axis=-1) <= sm.LAMP_PLANE_RADIUS)
        contacts[0]["multiplicity"] = 123
        assert sm.lamp_plane_contacts(setup)[0]["multiplicity"] == multiplicities[0]
    # x=0 implies z=xy=0 and y²=1, exhausting the centre contacts.
    assert_array_equal(sm.seam([O, S]), [[0, 1, 0], [0, -1, 0]])
    # x(1-y)=0 adds y=1, where x²+z²=0 forces the same real point O.
    assert_array_equal(sm.seam(O), [0, 1, 0])
    # y=-1 similarly forces x=z=0, so S is the sole real sensor contact.
    assert_array_equal(sm.seam(S), [0, -1, 0])
    for t in (O, S):
        assert abs(sm.seam(t, derivative=1)[0]) == 1
    cubic = sm.screen_frame("cubic")["normal"]
    assert_allclose([sm.seam(O, derivative=k) @ cubic for k in (1, 2)], 0, atol=0)
    assert abs(sm.seam(O, derivative=3) @ cubic) > 1
    assert abs(sm.seam(S, derivative=1) @ cubic) > 1
    # The sensor plane y = -1 touches the seam at S with order 2: the parameter zero of
    # 1 + y is double. The two remaining intersections are non-real points at infinity.
    assert sm.seam(S, derivative=1)[1] == 0
    assert sm.seam(S, derivative=2)[1] == 2


@pytest.mark.parametrize("points,expected", [
    ([[-2, 0], [2, 0]], [[[-1, 0], [1, 0]]]),
    ([[-2, -2], [2, 2]], [[[-1, -1], [1, 1]]]),
    ([[-2, 1], [2, 1]], [[[-1, 1], [1, 1]]]),
    ([[-2, 0], [0, 2]], [[[-1, 1], [-1, 1]]]),
    ([[-2, 2], [2, 2]], []),
    ([[-1e30, -1e30], [0, 0]], [[[-1, -1], [0, 0]]]),
    ([[1e30, 1e30], [2, 2]], []),
    ([[0, 0], [0, 0]], [[[0, 0], [0, 0]]]),
    ([[0, 0]], []),
])
def test_rectangle_crossings_corners_tangencies_and_misses(points, expected):
    xy = np.asarray(points, dtype=float)
    xy.setflags(write=False)
    pieces = sm.clip_polyline(xy, RECT)
    assert len(pieces) == len(expected)
    for actual, wanted in zip(pieces, expected):
        assert_array_equal(actual, wanted)
        assert actual.dtype == np.float64
    if pieces:
        for endpoint, original in zip(pieces[0][[0, -1]], xy[[0, -1]]):
            if np.any(np.abs(original) > 1):
                assert_boundary(endpoint, RECT)


def test_clipping_preserves_nan_breaks_and_hidden_intervals():
    xy = np.array([[-2, 0], [0, 0], [2, 0], [np.nan, np.nan],
                   [-2, .5], [2, .5], [2, -.5], [-2, -.5]])
    before = xy.copy()
    pieces = sm.clip_polyline(xy, RECT)
    assert_array_equal(xy, before)
    assert len(pieces) == 3
    for actual, expected in zip(pieces, ([[-1, 0], [0, 0], [1, 0]],
                                         [[-1, .5], [1, .5]], [[1, -.5], [-1, -.5]])):
        assert_array_equal(actual, expected)
        assert_boundary(actual[[0, -1]], RECT)
    assert sm.clip_polyline(np.empty((0, 2)), RECT) == []
    assert sm.clip_polyline([[np.nan, np.nan], [0, 0]], RECT) == []


@pytest.mark.parametrize("setup", sm.SETUPS)
def test_sampled_segments_marks_extra_parameters_closure_and_viewport(setup):
    extra = np.array([.37, .37+TAU, -.21, 4.1])
    before = extra.copy()
    rect = ((-1e8, 1e8), (-1e8, 1e8))
    pieces = sm.seam_shadow_segments(setup, n=31, extra_t=extra, rect=rect)
    assert_array_equal(extra, before)
    parameters = np.unique(np.r_[np.linspace(0, TAU, 31, endpoint=False), MARKS.t, extra % TAU, TAU])
    shadow = sm.screen_shadow(parameters, setup)
    finite_chart = shadow["chart"][shadow["finite"]]
    world = np.concatenate(pieces)
    for point in sm.chart_to_world(finite_chart, setup):
        assert np.any(np.all(world == point, axis=-1))
    assert_array_equal(pieces[0][0], pieces[-1][-1])
    for piece in pieces:
        assert piece.ndim == 2 and piece.shape[1] == 3 and len(piece) >= 2
        assert np.all(np.isfinite(piece))
    ordinary = sm.screen_shadow(MARKS.t, setup)
    default = sm.seam_shadow_segments(setup, n=31)
    tiny = sm.seam_shadow_segments(setup, n=31, rect=((-1e-3, 1e-3), (-1e-3, 1e-3)))
    assert sum(map(len, default)) != sum(map(len, tiny))
    after = sm.screen_shadow(MARKS.t, setup)
    for key in ordinary:
        assert_array_equal(after[key], ordinary[key])
    frame = sm.screen_frame(setup)
    for piece in default:
        assert_plane(piece-frame["origin"], frame["normal"], 0)
        chart = sm.world_to_chart(piece, setup)
        assert np.all(chart >= np.array(frame["crop"])[:, 0]-1e-12)
        assert np.all(chart <= np.array(frame["crop"])[:, 1]+1e-12)


def test_poles_split_before_clipping_but_cubic_base_point_continues():
    for setup, pole, column in (("centre", O, 0), ("centre", S, 0),
                                ("cubic", O, 1), ("sensor", S, 0)):
        sides = sm.screen_shadow([pole-1e-3, pole+1e-3], setup)["chart"]
        other = sides[:, 1-column]
        small_rect = np.array([[-1., 1], [min(other)-1e-4, max(other)+1e-4]])
        if column == 1:
            small_rect = small_rect[::-1]
        # Connecting across the pole fabricates an outside-to-outside crossing.
        assert len(sm.clip_polyline(sides, small_rect)) == 1
        split = sm.screen_shadow([pole-1e-3, pole, pole+1e-3], setup)["chart"]
        assert sm.clip_polyline(split, small_rect) == []
        pieces = sm.seam_shadow_segments(setup, n=31, extra_t=[pole-1e-3, pole+1e-3])
        for piece in pieces:
            chart = sm.world_to_chart(piece, setup)
            assert np.all(chart[:-1, column]*chart[1:, column] >= 0)
    pieces = sm.seam_shadow_segments("cubic", n=31)
    base = sm.screen_frame("cubic")["origin"]
    containing = [p for p in pieces if np.any(np.all(p == base, axis=-1))]
    assert len(containing) == 1
    piece = containing[0]
    k = np.flatnonzero(np.all(piece == base, axis=-1))[0]
    assert 0 < k < len(piece)-1
    assert (piece[k-1, 1]+1)*(piece[k+1, 1]+1) < 0


def test_clipping_with_large_finite_extra_samples():
    extra = np.array([O, S])[:, None]+np.array([-1e-12, 1e-12])
    for setup in sm.SETUPS:
        rect = np.asarray(sm.screen_frame(setup)["crop"])
        pieces = sm.seam_shadow_segments(setup, n=31, extra_t=extra)
        chart = sm.world_to_chart(np.concatenate(pieces), setup)
        assert np.all(chart >= rect[:, 0]-1e-12)
        assert np.all(chart <= rect[:, 1]+1e-12)


def test_invalid_screen_inputs():
    for function, args in ((sm.screen_frame, ("unknown",)),
                           (sm.screen_shadow, (0, "unknown")),
                           (sm.chart_to_world, ([0, 0], "unknown")),
                           (sm.world_to_chart, ([0, 0, 0], "unknown")),
                           (sm.seam_shadow_segments, ("unknown",)),
                           (sm.screen_trace, ([1, 0, 0], 0, "unknown")),
                           (sm.lamp_plane_contacts, ("unknown",))):
        with pytest.raises(ValueError):
            function(*args)
    for bad in ([0], [0, 0, 0], [np.inf, 0], [1j, 0]):
        with pytest.raises(ValueError):
            sm.chart_to_world(bad, "cubic")
    for bad in ([0, 0], [0, np.inf, 0], [0, 1j, 0]):
        with pytest.raises(ValueError):
            sm.world_to_chart(bad, "centre")
    for rect in (((1, -1), (-1, 1)), ((0, 1),), ((0, np.inf), (0, 1))):
        with pytest.raises(ValueError):
            sm.clip_polyline([[0, 0], [1, 1]], rect)
        with pytest.raises(ValueError):
            sm.screen_trace([0, 1, 0], 0, "centre", rect=rect)
    for bad in ([0, 0], np.zeros((2, 2, 2)), [[0, 0], [np.inf, 1]]):
        with pytest.raises(ValueError):
            sm.clip_polyline(bad, RECT)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            sm.seam_shadow_segments("cubic", n=bad)
    with pytest.raises(ValueError):
        sm.seam_shadow_segments("cubic", extra_t=[np.nan])


def test_invalid_raw_ray_inputs():
    valid = ([0, 1, 0], [0, -1, 0], [0, 0, 0], [0, 1, 0])
    for index, bad in ((0, [0, 1]), (0, [0, np.nan, 0]), (1, [0, np.inf, 0]),
                       (1, [[0, -1, 0]]), (2, [0, -2, 0]), (2, [0, -1, 0]),
                       (3, [0, 2, 0]), (3, [0, 1+2e-12, 0]), (3, [0, 1])):
        arguments = list(valid)
        arguments[index] = bad
        with pytest.raises(ValueError):
            sm.ray_screen(*arguments)
    for bad in (0, -1, np.nan, np.inf, [1e-12]):
        with pytest.raises(ValueError):
            sm.ray_screen(*valid, eps=bad)


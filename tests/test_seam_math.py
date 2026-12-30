"""Regression fixtures and properties for the sphere–saddle seam.

Exact fixtures use 5e−12, rounded prose 1e−4, ordinary pairs 5e−12,
and near-S stress cases 1e−9. Author: F. Jribi
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import seam_math as sm

TAU = 2*np.pi
S_T = 3*np.pi/2
ALPHA = np.sqrt(np.sqrt(2.0)-1)
MARKS = sm.marks()
EXACT = 5e-12
DISPLAY_PRIMES = (7, 23, 31, 47, 71, 79, 103, 127, 151, 167, 191, 199)


def distance(a, b):
    return abs((a-b+np.pi) % TAU-np.pi)


def random_pairs():
    rng = np.random.default_rng(20261229)
    pairs = []
    while len(pairs) < 500:
        p, q = rng.uniform(0, TAU, 2)
        if min(distance(p, S_T), distance(q, S_T), distance(p, q)) >= 1e-3:
            pairs.append((p, q))
    return pairs


RANDOM_PAIRS = random_pairs()


def assert_curve(points, tolerance=5e-15):
    assert_allclose(np.sum(points*points, axis=-1), 1, atol=tolerance, rtol=0)
    assert_allclose(points[..., 2], points[..., 0]*points[..., 1], atol=tolerance, rtol=0)


def assert_cut(result):
    total, fourth, (normal, offset), (parameters, multiplicities), error, residual = result
    assert total.shape == fourth.shape == normal.shape == (3,)
    assert total.dtype == fourth.dtype == normal.dtype == np.float64
    assert parameters.dtype == np.float64
    assert multiplicities.dtype == np.int64
    assert np.sum(multiplicities) == 4
    assert np.all(multiplicities > 0)
    assert np.all(np.diff(parameters) > 0)
    assert np.all((parameters >= 0) & (parameters < TAU))
    assert 0 <= error <= 1e-12
    assert 0 <= residual <= 5e-13
    assert_allclose(np.linalg.norm(normal), 1, atol=1e-15, rtol=0)
    assert_allclose(sm.seam(parameters) @ normal, offset, atol=EXACT, rtol=0)
    assert_allclose(fourth @ normal, offset, atol=5e-13, rtol=0)
    assert_allclose(total, sm.negate(fourth), atol=0, rtol=0)
    assert_curve(total)


def test_seam_equations_and_sampling():
    parameters, points = sm.sample_seam()
    assert parameters.shape == (2048,)
    assert points.shape == (2048, 3)
    assert parameters.dtype == points.dtype == np.float64
    assert parameters[0] == 0
    assert parameters[-1] < TAU
    assert_allclose(np.diff(parameters), TAU/2048, atol=1e-15, rtol=0)
    assert_curve(points)
    assert not np.array_equal(points[0], points[-1])
    assert sm.sample_seam(16)[1].shape == (16, 3)
    assert sm.seam(np.zeros((2, 4))).shape == (2, 4, 3)
    assert sm.seam(0.3).shape == (3,)


def test_exact_quarter_turns_and_periodicity():
    t = np.arange(4)*np.pi/2
    axes = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=float)
    assert_array_equal(sm.seam(t), axes)
    assert_array_equal(sm.seam(t+4*TAU), axes)
    assert_allclose(sm.seam([-0.7, 0.4]), sm.seam(np.array([-0.7, 0.4])+TAU), atol=2e-15, rtol=0)


@pytest.mark.parametrize("order", range(13))
def test_analytic_derivatives(order):
    """Differentiate x=cos t, z=xy and Γ·Γ=1 through order twelve."""
    t = np.array([0, 0.31, np.pi/2, 2.4, S_T])
    derivatives = [sm.seam(t, derivative=j) for j in range(order+1)]
    assert derivatives[-1].dtype == np.float64
    assert_allclose(derivatives[-1][:, 0], np.cos(t+order*np.pi/2), atol=2e-14, rtol=2e-14)
    choose = 1
    z, sphere = np.zeros(len(t)), np.zeros(len(t))
    for j in range(order+1):
        z += choose*derivatives[j][:, 0]*derivatives[order-j][:, 1]
        sphere += choose*np.sum(derivatives[j]*derivatives[order-j], axis=-1)
        choose = choose*(order-j)//(j+1)
    assert_allclose(derivatives[-1][:, 2], z, atol=2e-8, rtol=2e-13)
    assert_allclose(sphere, 1 if order == 0 else 0, atol=2e-7, rtol=0)
    if order == 1:
        h = 2e-5
        numerical = (sm.seam(t-2*h)-8*sm.seam(t-h)+8*sm.seam(t+h)-sm.seam(t+2*h))/(12*h)
        assert_allclose(derivatives[-1], numerical, atol=2e-11, rtol=0)


def test_marks_and_fresh_records():
    expected = ((0, 1, 0), (ALPHA, ALPHA, ALPHA**2), (1, 0, 0),
                (ALPHA, -ALPHA, -ALPHA**2), (0, -1, 0),
                (-ALPHA, -ALPHA, ALPHA**2), (-1, 0, 0), (-ALPHA, ALPHA, -ALPHA**2))
    for k, point in enumerate(expected):
        assert MARKS[k].k == k
        assert MARKS[k].name == ("O", "A", "T", "3A", "S", "5A", "3T", "7A")[k]
        assert_allclose(MARKS[k].xyz, point, atol=EXACT, rtol=0)
        assert_allclose(sm.seam(MARKS[k].t), point, atol=EXACT, rtol=0)
    fresh = sm.marks()
    fresh[0].xyz[0] = 123
    assert_array_equal(sm.marks()[0].xyz, [0, 1, 0])


def test_worked_plane():
    n, d = sm.cut_plane(MARKS[2].t, MARKS[1].t)
    expected = np.array([ALPHA**2, -ALPHA**2, 1])
    scale = np.linalg.norm(expected)
    assert_allclose(n, expected/scale, atol=1e-12, rtol=0)
    assert_allclose(d, ALPHA**2/scale, atol=1e-12, rtol=0)


@pytest.mark.parametrize("i,j", [(i, j) for i in range(8) for j in range(8)])
def test_marked_addition(i, j):
    """A1 uses analytic quotient limits so exact repeated crossings stay bracketed."""
    result = sm.add_geometric(MARKS[i].t, MARKS[j].t)
    assert_cut(result)
    expected = MARKS[(i+j) % 8].xyz
    assert_allclose(result[0], expected, atol=EXACT, rtol=0)
    assert_allclose(sm.add_edwards(MARKS[i].xyz, MARKS[j].xyz), expected, atol=EXACT, rtol=0)
    assert_allclose(sm.add_geometric(MARKS[j].t, MARKS[i].t)[0], result[0], atol=EXACT, rtol=0)


@pytest.mark.parametrize("i,j,expected", [(2, 1, 5), (1, 1, 6), (4, 4, 0), (0, 0, 0)])
def test_fourth_intersection(i, j, expected):
    point, root, error = sm.fourth_intersection(MARKS[i].t, MARKS[j].t)
    assert_allclose(point, MARKS[expected].xyz, atol=EXACT, rtol=0)
    assert_allclose(point, sm.seam(root), atol=0, rtol=0)
    assert 0 <= root < TAU
    assert 0 <= error <= 1e-12


@pytest.mark.parametrize("k,multiplicities", [(0, [3, 1]), (4, [1, 3])])
def test_os_triple_contacts(k, multiplicities):
    result = sm.add_geometric(MARKS[k].t, MARKS[k].t)
    t, counts = result[3]
    assert_array_equal(t, [np.pi/2, S_T])
    assert_array_equal(counts, multiplicities)
    n, d = result[2]
    expected = np.array([1, 0, -1 if k == 0 else 1])/np.sqrt(2)
    assert_allclose(n, expected, atol=1e-15, rtol=0)
    assert d == 0


def test_doubling_threshold_and_distinct_secants():
    p = 1.1
    tangent = sm.cut_plane(p, p)
    near = sm.cut_plane(p, p+5e-10)
    assert_array_equal(near[0], tangent[0])
    assert near[1] == tangent[1]
    q = p+2e-8
    n, d = sm.cut_plane(p, q)
    assert_allclose(sm.seam([p, q, S_T]) @ n, d, atol=5e-15, rtol=0)
    assert np.linalg.norm(n-tangent[0]) > 1e-10
    parameters, counts = sm.add_geometric(p, q)[3]
    assert p in parameters and q in parameters
    assert np.all(counts == 1)


@pytest.mark.parametrize("p,q", RANDOM_PAIRS)
def test_random_pair_properties(p, q):
    P, Q = sm.seam(p), sm.seam(q)
    formula = sm.add_edwards(P, Q)
    result = sm.add_geometric(p, q)
    assert_cut(result)
    assert_allclose(result[0], formula, atol=EXACT, rtol=0)
    assert_allclose(sm.add_geometric(q, p)[0], result[0], atol=EXACT, rtol=0)
    assert_allclose(sm.add_edwards(Q, P), formula, atol=EXACT, rtol=0)
    assert_curve(formula)
    assert_allclose(sm.add_edwards(P, MARKS[0].xyz), P, atol=EXACT, rtol=0)
    assert_allclose(sm.add_geometric(p, MARKS[0].t)[0], P, atol=EXACT, rtol=0)
    assert_allclose(sm.add_edwards(P, sm.negate(P)), MARKS[0].xyz, atol=EXACT, rtol=0)
    assert_allclose(sm.add_geometric(p, (np.pi-p) % TAU)[0], MARKS[0].xyz, atol=EXACT, rtol=0)


@pytest.mark.parametrize("exponent,side,partner", [
    (e, side, partner) for e in range(2, 13) for side in (-1, 1) for partner in range(9)
])
def test_near_s_stress(exponent, side, partner):
    """Keep A9's 1e−9 bound; A1's broad snap/fixed nudge is corrected as documented."""
    delta = 10.0**(-exponent)
    p = S_T+side*delta
    q = (0, np.pi/2, MARKS[1].t, S_T, p, p+delta/3,
         p+5e-10, S_T-side*delta, 1.2)[partner]
    result = sm.add_geometric(p, q)
    assert_cut(result)
    assert_allclose(result[0], sm.add_edwards(sm.seam(p), sm.seam(q)), atol=1e-9, rtol=0)


@pytest.mark.parametrize("side", [-1, 1])
def test_close_distinct_fourth_crossing(side):
    """A 1e−6 snap would discard this distinct crossing and violate A9 (API-CHANGES.md)."""
    p, q = S_T+side*1e-7, 0.0
    result = sm.add_geometric(p, q)
    expected = sm.add_edwards(sm.seam(p), sm.seam(q))
    assert_allclose(result[0], expected, atol=EXACT, rtol=0)
    assert np.linalg.norm(result[1]-MARKS[2].xyz) > 1e-8
    assert len(result[3][0]) == 4
    assert np.all(result[3][1] == 1)


@pytest.mark.parametrize("side", [-1, 1])
def test_unresolved_close_crossings_remain_separate(side):
    """Bracket-scale proximity alone must not invent a repeated crossing (A1 adjustment)."""
    result = sm.add_geometric(S_T+side*2e-13, 0)
    parameters, multiplicities = result[3]
    assert len(parameters) == 4
    assert_array_equal(multiplicities, [1, 1, 1, 1])
    assert_allclose(result[0], sm.add_edwards(sm.seam(S_T+side*2e-13), sm.seam(0)), atol=EXACT, rtol=0)


def test_eight_forward_additions_and_negation():
    current = MARKS[0].xyz.copy()
    for k in range(1, 9):
        current = sm.add_edwards(current, MARKS[1].xyz)
        assert_allclose(current, MARKS[k % 8].xyz, atol=EXACT, rtol=0)
    original = MARKS.xyz.copy().reshape(2, 4, 3)
    saved = original.copy()
    negative = sm.negate(original)
    assert negative.shape == original.shape
    assert_array_equal(original, saved)
    assert_array_equal(sm.negate(negative), original)
    assert_array_equal(negative.reshape(8, 3), MARKS.xyz[(-np.arange(8)) % 8])


def assert_centre_section(p, q):
    plane, (t, multiplicities) = sm.centre_section(p, q)
    n, d = plane
    assert d == 0
    assert np.sum(multiplicities) in (2, 4)
    assert_allclose(np.linalg.norm(n), 1, atol=1e-15, rtol=0)
    assert_allclose(sm.seam(t) @ n, 0, atol=5e-13, rtol=0)
    assert np.min(distance(t, p)) < 1e-9
    assert np.min(distance(t, q)) < 1e-9
    assert p % TAU in t and q % TAU in t
    assert t.dtype == np.float64 and multiplicities.dtype == np.int64
    assert np.all(np.diff(t) > 0) and np.all(multiplicities > 0)
    assert np.all((t >= 0) & (t < TAU))
    assert_curve(sm.seam(t))
    return t, multiplicities


def test_centre_worked_section():
    t, counts = assert_centre_section(MARKS[2].t, MARKS[1].t)
    expected = np.sort(MARKS.t[[2, 6, 1, 3]])
    assert_allclose(t, expected, atol=1e-10, rtol=0)
    assert_array_equal(counts, [1, 1, 1, 1])


@pytest.mark.parametrize("delta", [0.001, 0.0001, 1e-8, 1e-12])
def test_centre_close_crossings_are_complete(delta):
    t, counts = assert_centre_section(delta, np.pi)
    assert_array_equal(t, [0, delta, np.pi, TAU-delta])
    assert_array_equal(counts, [1, 1, 1, 1])


@pytest.mark.parametrize("i,j,expected,counts", [
    (2, 0, [0, 2, 4, 6], [1, 1, 1, 1]),
    (0, 4, [0, 2, 4, 6], [1, 1, 1, 1]),
    (2, 2, [2, 6], [3, 1]),
    (6, 6, [2, 6], [1, 3]),
    (0, 0, [0, 4], [3, 1]),
    (4, 4, [0, 4], [1, 3]),
    (0, 1, [0, 1, 4, 7], [1, 1, 1, 1]),
    (4, 5, [0, 3, 4, 5], [1, 1, 1, 1]),
])
def test_centre_axis_completeness(i, j, expected, counts):
    t, multiplicities = assert_centre_section(MARKS[i].t, MARKS[j].t)
    order = np.argsort(MARKS.t[expected])
    assert_allclose(t, MARKS.t[expected][order], atol=EXACT, rtol=0)
    assert_array_equal(multiplicities, np.asarray(counts)[order])


def test_centre_doubling_a_is_complete():
    k = ALPHA/2
    # On xy=k(x+y), the remaining x+y is the negative root of
    # (1+k²)(x+y)²-2k(x+y)-1=0; xy=k(x+y).
    total = (k-np.sqrt(1+2*k*k))/(1+k*k)
    x = (total+np.sqrt(total*total-4*k*total))/2
    y = total-x
    remaining = [np.arctan2(y*np.sqrt(1+x*x), x) % TAU,
                 np.arctan2(x*np.sqrt(1+y*y), y) % TAU]
    t, counts = assert_centre_section(MARKS[1].t, MARKS[1].t)
    assert_allclose(t, np.sort([MARKS[1].t]+remaining), atol=EXACT, rtol=0)
    assert_array_equal(counts, [2, 1, 1])


@pytest.mark.parametrize("axis", np.arange(4)*np.pi/2)
@pytest.mark.parametrize("delta", [1e-3, 1e-5, 1e-12])
def test_centre_near_antipodal_is_an_ordinary_plane(axis, delta):
    p, q = (axis+delta) % TAU, (axis+np.pi) % TAU
    plane, _ = sm.centre_section(p, q)
    assert np.linalg.norm(plane[0][:2]) > 0.1
    t, counts = assert_centre_section(p, q)
    partner = (-p if axis % np.pi == 0 else np.pi-p) % TAU
    expected = np.sort([axis, p, q, partner])
    assert_allclose(t, expected, atol=EXACT, rtol=0)
    assert_array_equal(counts, [1, 1, 1, 1])


def test_centre_close_distinct_inputs_remain_secants():
    p, q = 0.2, 0.2+1e-10
    t, counts = assert_centre_section(p, q)
    assert len(t) == 4 and np.all(counts == 1)


@pytest.mark.parametrize("axis", np.arange(4)*np.pi/2)
def test_centre_small_slopes_do_not_invent_multiplicity(axis):
    delta = 1e-8
    p, q = (axis+delta) % TAU, (axis+2*delta) % TAU
    t, counts = assert_centre_section(p, q)
    assert len(t) == 4
    assert_array_equal(counts, [1, 1, 1, 1])
    expected = np.sort(np.array([p, q, axis+np.pi, axis-3*delta]) % TAU)
    assert_allclose(t, expected, atol=1e-9, rtol=0)


def test_centre_unresolved_quartic_raises(monkeypatch):
    def failed_roots(*args, **kwargs):
        raise np.linalg.LinAlgError("The companion solve failed.")
    monkeypatch.setattr(np.polynomial.polynomial, "polyroots", failed_roots)
    with pytest.raises(ArithmeticError):
        sm.centre_section(0.2, 1.1)


def test_centre_nonfinite_quartic_roots_raise(monkeypatch):
    monkeypatch.setattr(np.polynomial.polynomial, "polyroots",
                        lambda *args: np.array([np.nan, np.nan]))
    with pytest.raises(ArithmeticError):
        sm.centre_section(0.2, 1.1)


def test_centre_unrepresentable_crossing_raises():
    # 2π-1e-16 rounds to 2π in float64; it must not become a double point at zero.
    with pytest.raises(ArithmeticError):
        sm.centre_section(1e-16, np.pi)


@pytest.mark.parametrize("i,j", [(i, j) for i in range(8) for j in range(8)])
def test_centre_marked_sections(i, j):
    assert_centre_section(MARKS[i].t, MARKS[j].t)


def test_centre_two_crossings_and_tangent():
    t, counts = assert_centre_section(np.pi/4, 5*np.pi/4)
    assert len(t) == 2
    assert_array_equal(counts, [1, 1])
    for k in (0, 2, 4, 6):
        t, counts = assert_centre_section(MARKS[k].t, MARKS[k].t)
        assert counts.max() == 3


def test_centre_residual_double_root_between_samples():
    """The plane xy=(α/2)(x+y) is tangent at A; polish its stationary crossing."""
    k = ALPHA/2
    s = (k-np.sqrt(1+2*k*k))/(1+k*k)
    x = (s+np.sqrt(s*s-4*k*s))/2
    y = s-x
    p = np.arctan2(y*np.sqrt(1+x*x), x) % TAU
    q = np.arctan2(x*np.sqrt(1+y*y), y) % TAU
    t, multiplicities = assert_centre_section(p, q)
    assert_allclose(t, [MARKS[1].t, q, p], atol=1e-10, rtol=0)
    assert_array_equal(multiplicities, [2, 1, 1])


@pytest.mark.parametrize("pair", [(2, 6), (0, 4)])
def test_antipodal_centre_convention(pair):
    i, j = pair
    plane, hits = sm.centre_section(MARKS[i].t, MARKS[j].t)
    assert_array_equal(plane[0], [0, 0, 1])
    assert plane[1] == 0
    assert_array_equal(hits[0], np.arange(4)*np.pi/2)
    assert_array_equal(hits[1], [1, 1, 1, 1])


@pytest.mark.parametrize("p,q", RANDOM_PAIRS[:30])
def test_centre_random_sections(p, q):
    assert_centre_section(p, q)


def centre_completeness_pairs():
    rng = np.random.default_rng(20261230)
    pairs = list(rng.uniform(0, TAU, (800, 2)))
    for bound in (1e-3, 1e-5):
        axes = rng.integers(0, 4, (400, 2))*np.pi/2
        offsets = rng.choice([-1, 1], (400, 2))*rng.uniform(bound/10, bound, (400, 2))
        pairs.extend((axes+offsets) % TAU)
    axes = rng.integers(0, 4, 200)*np.pi/2
    offsets = rng.uniform(1e-6, 1e-5, (200, 2))*rng.choice([-1, 1], (200, 2))
    pairs.extend(np.column_stack((axes+offsets[:, 0], axes+np.pi+offsets[:, 1])) % TAU)
    parameters = rng.uniform(0, TAU, 200)
    pairs.extend(zip(parameters, parameters))
    assert len(pairs) == 2000
    return pairs


def centre_reference_values(t):
    """Independent coordinates and first derivatives, evaluated in long double."""
    angle = np.asarray(t, dtype=np.longdouble) % np.longdouble(TAU)
    x, s = np.cos(angle), np.sin(angle)
    for k, (cx, sy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        x = np.where(angle == k*np.pi/2, cx, x)
        s = np.where(angle == k*np.pi/2, sy, s)
    h = 1/np.sqrt(1+x*x)
    points = np.stack((x, s*h, x*s*h), axis=-1)
    derivatives = np.stack((-s, 2*x*h**3, (x**4+2*x*x-1)*h**3), axis=-1)
    return points, derivatives


@pytest.fixture(scope="module")
def centre_dense_grid():
    grid = np.linspace(0, TAU, 200001, dtype=np.longdouble)
    points, derivatives = centre_reference_values(grid)
    return grid, points, derivatives


def centre_reference_bisect(normal, left, right, derivative=False):
    """Vectorised bisection independent of the quartic and the production solver."""
    lo, hi = np.asarray(left).copy(), np.asarray(right).copy()
    def value(t):
        return np.sum(centre_reference_values(t)[int(derivative)]*normal, axis=-1)
    flo = value(lo)
    for _ in range(48):
        mid = (lo+hi)/2
        fm = value(mid)
        same = np.signbit(fm) == np.signbit(flo)
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        flo = np.where(same, fm, flo)
    return (lo+hi)/2


def centre_dense_roots(p, q, grid_data):
    # Reconstruct the same geometric plane in long double: rounding a tangent
    # normal to float64 can split its double root by O(√eps) in this oracle.
    inputs, derivatives = centre_reference_values([p, q])
    normal = np.cross(inputs[0], derivatives[0] if p == q else inputs[1])
    normal /= np.sqrt(np.sum(normal*normal))
    grid, points, slopes = grid_data
    # Supplement the 200,000 cells near axes and known crossings. Several roots
    # can share a dense cell; derivative partitions isolate them independently.
    offsets = np.geomspace(1e-12, 1e-3, 45)
    centres = np.r_[np.arange(4)*np.pi/2, p, q]
    local = np.unique(np.r_[0, TAU, centres,
                           ((centres[:, None]+offsets) % TAU).ravel(),
                           ((centres[:, None]-offsets) % TAU).ravel()])
    local_points, local_slopes = centre_reference_values(local)
    roots, stationary = [], []
    for angles, xyz, dxyz in ((grid, points, slopes), (local, local_points, local_slopes)):
        for derivative, values in ((False, np.sum(xyz*normal, axis=-1)),
                                   (True, np.sum(dxyz*normal, axis=-1))):
            changes = np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:]))
            found = centre_reference_bisect(normal, angles[changes], angles[changes+1], derivative)
            found = np.r_[found, angles[values == 0]] % TAU
            (stationary if derivative else roots).extend(found)
    stationary = np.asarray(stationary)
    partitions = np.unique(np.r_[0, stationary, TAU])
    xyz, _ = centre_reference_values(partitions)
    values = np.sum(xyz*normal, axis=-1)
    changes = np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:]))
    roots.extend(centre_reference_bisect(normal, partitions[changes], partitions[changes+1]))
    xyz, _ = centre_reference_values(stationary)
    values = np.sum(xyz*normal, axis=-1)
    scale = np.sum(np.abs(xyz*normal), axis=-1)
    tangent = np.abs(values) <= 64*np.finfo(np.longdouble).eps*scale
    roots.extend(stationary[tangent])
    return normal, np.asarray(roots, dtype=float)


@pytest.mark.parametrize("p,q", centre_completeness_pairs())
def test_centre_dense_completeness(p, q, centre_dense_grid):
    plane, (reported, multiplicities) = sm.centre_section(p, q)
    normal, dense = centre_dense_roots(p, q, centre_dense_grid)
    assert abs(abs(np.dot(normal, plane[0]))-1) < 5e-15
    assert len(dense) > 0
    separations = distance(dense[:, None], reported)
    assert np.all(np.min(separations, axis=1) < 1e-9)
    assert np.all(np.min(separations, axis=0) < 1e-9)
    assert np.sum(multiplicities) in (2, 4)
    assert p in reported and q in reported
    assert_allclose(sm.seam(reported) @ plane[0], 0, atol=5e-13, rtol=0)
    assert_curve(sm.seam(reported))


@pytest.mark.parametrize("k,centre,cubic,sensor", [
    (2, (0, 0), (2, 4), (1, 0)),
    (1, (1, ALPHA), (2*(1+ALPHA)/(1-ALPHA), 4*(1+ALPHA)/(ALPHA*(1-ALPHA))),
     (ALPHA/(1+ALPHA), ALPHA**2/(1+ALPHA))),
    (5, (1, -ALPHA), (2*(1-ALPHA)/(1+ALPHA), -4*(1-ALPHA)/(ALPHA*(1+ALPHA))),
     (-ALPHA/(1-ALPHA), ALPHA**2/(1-ALPHA))),
])
def test_projection_radical_fixtures(k, centre, cubic, sensor):
    for projection, expected in ((sm.project_centre, centre), (sm.project_cubic, cubic),
                                  (sm.project_sensor, sensor)):
        coordinates, finite = projection(MARKS[k].xyz)
        assert coordinates.shape == (2,)
        assert coordinates.dtype == np.float64
        assert finite
        assert_allclose(coordinates, expected, atol=EXACT, rtol=0)


def test_projection_rounded_prose():
    cubic, _ = sm.project_cubic(MARKS.xyz[[1, 5]])
    sensor, _ = sm.project_sensor(MARKS.xyz[[1, 5]])
    assert_allclose(cubic, [[9.2232, 28.6614], [0.4337, -1.3477]], atol=1e-4, rtol=0)
    assert_allclose(sensor, [[0.3916, 0.2520], [-1.8058, 1.1622]], atol=1e-4, rtol=0)


def test_projection_masks_shapes_and_symmetries():
    points = MARKS.xyz.reshape(2, 4, 3)
    for projection, infinite in ((sm.project_centre, [0, 4]), (sm.project_cubic, [0]),
                                  (sm.project_sensor, [4])):
        coordinates, finite = projection(points)
        assert coordinates.shape == (2, 4, 2)
        assert finite.shape == (2, 4) and finite.dtype == np.bool_
        expected = np.ones(8, dtype=bool)
        expected[infinite] = False
        assert_array_equal(finite.ravel(), expected)
        assert np.all(np.isnan(coordinates[~finite]))
        assert np.all(np.isfinite(coordinates[finite]))
    assert_array_equal(sm.project_cubic(MARKS[4].xyz)[0], [0, 0])
    assert_array_equal(sm.project_sensor(MARKS[0].xyz)[0], [0, 0])
    assert_array_equal(sm.project_centre(MARKS.xyz[[2, 6]])[0], [[0, 0], [0, 0]])
    assert_allclose(sm.project_cubic(sm.negate(MARKS[1].xyz))[0],
                    sm.project_cubic(MARKS[1].xyz)[0]*[1, -1], atol=EXACT, rtol=0)
    assert_allclose(sm.project_sensor(sm.negate(MARKS[1].xyz))[0],
                    -sm.project_sensor(MARKS[1].xyz)[0], atol=EXACT, rtol=0)


@pytest.mark.parametrize("pole", [np.pi/2, S_T])
@pytest.mark.parametrize("side", [-1, 1])
def test_projections_near_poles(pole, side):
    t = pole+side*10.0**(-np.arange(2, 13))
    points = sm.seam(t)
    for projection in (sm.project_centre, sm.project_cubic, sm.project_sensor):
        coordinates, finite = projection(points)
        assert np.all(finite)
        assert np.all(np.isfinite(coordinates))
    x, y, _ = points.T
    centre, _ = sm.project_centre(points)
    assert_allclose(centre[:, 0]*x, y, atol=2e-16, rtol=2e-16)
    if pole == S_T:
        cubic, _ = sm.project_cubic(points)
        sensor, _ = sm.project_sensor(points)
        assert_allclose(cubic[:, 1]/(2*x), 1, atol=3e-4, rtol=0)
        assert_allclose(sensor[:, 0]*x, 1, atol=2e-4, rtol=0)
        assert abs(sensor[-1, 0]) > 1e11
    else:
        cubic, _ = sm.project_cubic(points)
        assert np.max(np.abs(cubic)) > 1e35


def test_large_finite_projections_and_range_failure():
    """Finite coordinates remain finite within float64 range; overflow is explicit."""
    top = np.array([1e-100, 1, 1e-100])
    cubic, finite = sm.project_cubic(top)
    assert isinstance(finite, np.ndarray) and finite.shape == ()
    assert finite and np.all(np.isfinite(cubic))
    assert_allclose(cubic/[4e200, 8e300], 1, atol=2e-15, rtol=0)
    bottom = np.array([1e-308, -1, -1e-308])
    for projection in (sm.project_centre, sm.project_sensor):
        coordinates, finite = projection(bottom)
        assert finite and np.all(np.isfinite(coordinates))
        assert abs(coordinates[0]) > 1e307
    for projection in (sm.project_centre, sm.project_sensor):
        with pytest.raises(ArithmeticError):
            projection([1e-320, -1, -1e-320])
    with pytest.raises(ArithmeticError):
        sm.project_cubic([1e-110, 1, 1e-110])


def test_projection_curve_and_chord_equations():
    points = MARKS.xyz[[2, 1, 5]]
    cubic, _ = sm.project_cubic(points)
    x, y = cubic.T
    assert_allclose(y*y, x*x*x+4*x, atol=5e-12, rtol=2e-15)
    assert_allclose(y, (2+np.sqrt(2))*x-2*np.sqrt(2), atol=5e-12, rtol=0)
    sensor, _ = sm.project_sensor(points)
    a, b = sensor.T
    assert_allclose((a+b)*(a*a+b*b), a-b, atol=EXACT, rtol=0)
    assert_allclose(ALPHA**2*a+b, ALPHA**2, atol=EXACT, rtol=0)
    plane = sm.cut_plane(MARKS[2].t, MARKS[1].t)
    for screen, coordinates in (("cubic", cubic), ("sensor", sensor)):
        line = sm.project_plane(plane, screen)
        assert line.shape == (3,)
        assert_allclose(np.column_stack((coordinates, np.ones(3))) @ line, 0, atol=EXACT, rtol=0)
    centre_plane, hits = sm.centre_section(MARKS[2].t, MARKS[1].t)
    coordinates, finite = sm.project_centre(sm.seam(hits[0]))
    assert np.all(finite)
    line = sm.project_plane(centre_plane, "centre")
    assert_allclose(np.column_stack((coordinates, np.ones(4))) @ line, 0, atol=EXACT, rtol=0)


def test_vertical_lines_and_line_at_infinity():
    assert_array_equal(sm.project_plane((np.array([1., 0, 0]), 0), "centre"), [0, 0, 1])
    assert_array_equal(sm.project_plane((np.array([0., 1, 0]), -1), "sensor"), [0, 0, 1])
    assert_array_equal(sm.project_plane((np.array([1., 0, 0]), 0), "sensor"), [1, 0, 0])


def test_drawing_coordinates():
    x, y, z = sm.sphere_mesh()
    assert x.shape == y.shape == z.shape == (33, 65)
    assert_allclose(x*x+y*y+z*z, 1, atol=5e-15, rtol=0)
    for array in (x, y, z):
        assert array.dtype == np.float64
        assert_array_equal(array[:, 0], array[:, -1])
    plane = sm.cut_plane(MARKS[2].t, MARKS[1].t)
    normal, offset = plane
    circle = sm.section_circle(plane)
    assert circle.shape == (256, 3)
    assert_allclose(circle @ normal, offset, atol=1e-15, rtol=0)
    assert_allclose(np.sum(circle*circle, axis=1), 1, atol=2e-15, rtol=0)
    assert_allclose(np.mean(circle, axis=0), offset*normal, atol=2e-15, rtol=0)
    assert not np.array_equal(circle[0], circle[-1])
    for d in (-1, 1, 1+1e-15):
        tangent = sm.section_circle((np.array([0., 0, 1]), d), 3)
        assert_allclose(tangent, np.tile([0, 0, np.clip(d, -1, 1)], (3, 1)), atol=0, rtol=0)
    arc = sm.half_turn_arc(MARKS[1].xyz)
    assert arc.shape == (96, 3)
    assert_array_equal(arc[0], MARKS[1].xyz)
    assert_array_equal(arc[-1], sm.negate(MARKS[1].xyz))
    assert_allclose(arc[:, 1], ALPHA, atol=0, rtol=0)
    assert_allclose(np.sum(arc*arc, axis=1), 1, atol=1e-15, rtol=0)
    assert_allclose(sm.half_turn_arc(MARKS[2].xyz, 3)[1], [0, 0, 1], atol=1e-15, rtol=0)
    for k in (0, 4):
        assert_array_equal(sm.half_turn_arc(MARKS[k].xyz), np.tile(MARKS[k].xyz, (96, 1)))


@pytest.mark.parametrize("p,root,count", [(7, 3, 8), (23, 2, 24), (31, 10, 32)])
def test_finite_field_fixtures(p, root, count):
    assert sm.smallest_root(p) == root
    points = sm.affine_points(p)
    assert points.shape == (count, 3)
    assert points.dtype == np.int64
    assert_array_equal(points, np.array(sorted(map(tuple, points)), dtype=np.int64))
    x, y, z = points.T
    assert_array_equal((x*x+y*y+x*x*y*y) % p, np.ones(count, dtype=np.int64))
    assert_array_equal(x*y % p, z)
    independent = [(x, y, x*y % p) for x in range(p) for y in range(p)
                   if (x*x+y*y+x*x*y*y-1) % p == 0]
    assert_array_equal(points, independent)


def test_modulo_seven_sequence():
    rows = sm.marks_mod(7)
    expected = [(0, 1), (3, 3), (1, 0), (3, 4), (0, 6), (4, 4), (6, 0), (4, 3)]
    assert_array_equal(rows.xyz[:, :2], expected)
    assert sm.add_edwards_mod((1, 0), (3, 3), 7) == (3, 4, 5)
    assert sm.add_edwards_mod((8, -7), (10, -4), 7) == (3, 4, 5)
    assert_array_equal(sm.affine_points(7), np.array(sorted(map(tuple, rows.xyz))))
    rows[0].xyz[0] = 123
    assert_array_equal(sm.marks_mod(7)[0].xyz, [0, 1, 0])


@pytest.mark.parametrize("p", DISPLAY_PRIMES)
def test_residue_marks_and_forward_law(p):
    rows = sm.marks_mod(p)
    r = sm.smallest_root(p)
    assert (r**4+2*r*r-1) % p == 0
    assert all((q**4+2*q*q-1) % p for q in range(r))
    current = (0, 1, 0)
    for k, row in enumerate(rows):
        assert row.k == k and row.name == MARKS[k].name
        assert tuple(row.xyz) == current
        current = sm.add_edwards_mod(current[:2], (r, r), p)
    assert current == (0, 1, 0)
    assert rows.xyz.dtype == np.int64
    assert len(set(map(tuple, rows.xyz))) == 8
    assert (len(sm.affine_points(p)) == 8) == (p == 7)
    for i in range(8):
        for j in range(8):
            assert sm.add_edwards_mod(tuple(rows[i].xyz[:2]), tuple(rows[j].xyz[:2]), p) == tuple(rows[(i+j) % 8].xyz)


@pytest.mark.parametrize("p", [7, 23, 31])
def test_complete_affine_forward_addition(p):
    points = sm.affine_points(p)
    solutions = set(map(tuple, points))
    for P in points:
        xy = tuple(P[:2])
        assert sm.add_edwards_mod(xy, (0, 1), p) == tuple(P)
        assert sm.add_edwards_mod(xy, (-int(P[0]), int(P[1])), p) == (0, 1, 0)
        for Q in points:
            result = sm.add_edwards_mod(xy, tuple(Q[:2]), p)
            assert result in solutions
            assert result == sm.add_edwards_mod(tuple(Q[:2]), xy, p)


def test_display_primes_and_incomplete_chart():
    assert sm.display_primes() == DISPLAY_PRIMES
    assert sm.display_primes(32) == (7, 23, 31)
    assert sm.display_primes(7) == ()
    assert sm.display_primes(0) == ()
    assert 41 not in sm.display_primes()
    assert sm.smallest_root(3) is None
    with pytest.raises(ValueError):
        sm.marks_mod(3)
    with pytest.raises(ArithmeticError):
        sm.add_edwards_mod((2, 8), (2, 8), 17)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, [0, np.nan], [1j], "0"])
def test_invalid_seam_inputs(bad):
    with pytest.raises(ValueError):
        sm.seam(bad)


@pytest.mark.parametrize("order", [-1, 13, 1.5, True])
def test_invalid_derivatives(order):
    with pytest.raises(ValueError):
        sm.seam(0, derivative=order)


@pytest.mark.parametrize("function,args", [
    (sm.sample_seam, (15,)), (sm.sample_seam, (16.5,)), (sm.sample_seam, (True,)),
    (sm.sphere_mesh, (7, 4)), (sm.sphere_mesh, (8, 3)),
    (sm.half_turn_arc, ((1, 0, 0), 1)),
    (sm.section_circle, ((np.array([0., 0, 1]), 0), 0)),
    (sm.section_circle, ((np.array([0., 0, 1]), 1.01),)),
    (sm.section_circle, ((np.array([0., 0, 2]), 0),)),
    (sm.section_circle, ((np.array([0., 0]), 0),)),
    (sm.section_circle, ((np.array([0., 0, 1]), np.nan),)),
    (sm.project_plane, ((np.array([0., 0, 1]), 1), "centre")),
    (sm.project_plane, ((np.array([0., 0, 1]), 1), "cubic")),
    (sm.project_plane, ((np.array([0., 0, 1]), 0), "unknown")),
    (sm.display_primes, (201,)), (sm.display_primes, (-1,)),
    (sm.display_primes, (199.5,)),
])
def test_invalid_shapes_sizes_and_planes(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("function", [sm.negate, sm.project_centre, sm.project_cubic, sm.project_sensor])
@pytest.mark.parametrize("point", [[], [0, 1], [0, 0, 0], [1, 1, 1], [1, np.inf, 0], [0, 1, 1e-10]])
def test_invalid_curve_point_arrays(function, point):
    with pytest.raises(ValueError):
        function(point)


@pytest.mark.parametrize("function", [sm.cut_plane, sm.fourth_intersection, sm.add_geometric, sm.centre_section])
@pytest.mark.parametrize("p,q", [(np.nan, 0), (0, np.inf), ([0], 1), (0, [1, 2])])
def test_invalid_cut_angles(function, p, q):
    with pytest.raises(ValueError):
        function(p, q)


@pytest.mark.parametrize("function", [sm.fourth_intersection, sm.add_geometric, sm.centre_section])
@pytest.mark.parametrize("atol", [0, -1, np.inf, np.nan, [1e-12]])
def test_invalid_tolerances(function, atol):
    with pytest.raises(ValueError):
        function(0.2, 1.1, atol=atol)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_iteration_limit(bad):
    with pytest.raises(ValueError):
        sm.fourth_intersection(0.2, 1.1, max_iter=bad)


def test_iteration_failure_is_explicit_and_no_formula_fallback(monkeypatch):
    with pytest.raises(ArithmeticError):
        sm.fourth_intersection(0.2, 1.1, max_iter=1)
    def forbidden(*args, **kwargs):
        raise AssertionError("Intersection solving must be independent of Edwards fractions.")
    monkeypatch.setattr(sm, "add_edwards", forbidden)
    assert_allclose(sm.add_geometric(MARKS[2].t, MARKS[1].t)[0], MARKS[3].xyz, atol=EXACT, rtol=0)


@pytest.mark.parametrize("p", [0, 1, 2, 4, 9, 25, 200, 211, 7.0, True])
@pytest.mark.parametrize("function", [sm.affine_points, sm.smallest_root, sm.marks_mod])
def test_invalid_primes(function, p):
    with pytest.raises(ValueError):
        function(p)


@pytest.mark.parametrize("P,Q,p", [
    ((0, 0), (0, 1), 7), ((1, 1), (0, 1), 7), ((0, 1), (1, 1), 7),
    ((0., 1), (0, 1), 7), ((True, 0), (0, 1), 7),
    ((0, 1, 0), (0, 1), 7), ((0, 1), (0, 1), 9),
])
def test_invalid_residue_points(P, Q, p):
    with pytest.raises(ValueError):
        sm.add_edwards_mod(P, Q, p)


@pytest.mark.parametrize("function", [sm.add_edwards, sm.half_turn_arc])
def test_scalar_point_required(function):
    with pytest.raises(ValueError):
        if function is sm.add_edwards:
            function(MARKS.xyz, MARKS[0].xyz)
        else:
            function(MARKS.xyz)

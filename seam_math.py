"""Geometry and forward arithmetic of the sphere–saddle seam.

Angles are radians modulo 2π; planes use unit normals and n·X = d.
Author: F. Jribi
"""

import numpy as np

Array = np.ndarray
Point = tuple[float, float, float] | Array
Plane = tuple[Array, float]
Hits = tuple[Array, Array]
Projection = tuple[Array, Array]

_TAU = 2 * np.pi
_S_T = 3 * np.pi / 2
_S = np.array([0.0, -1.0, 0.0])
_LD = np.longdouble
_CURVE_TOL = 5e-12
_NAMES = ("O", "A", "T", "3A", "S", "5A", "3T", "7A")
SETUPS = ("centre", "cubic", "sensor")
LAMP_PLANE_RADIUS = 2.25


def _real(value: object) -> Array:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError("Expected finite real numbers.")
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Expected finite real numbers.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("Expected finite real numbers.")
    return result


def _integer(value: int, minimum: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return int(value)


def _angle(t: float) -> float:
    a = _real(t)
    if a.ndim:
        raise ValueError("Expected a scalar angle.")
    return float(_reduced(a))


def _reduced(t: Array) -> Array:
    quarter = np.rint(t / (np.pi/2))
    canonical = (np.abs(quarter) < 2**26) & (t == quarter*(np.pi/2))
    return np.where(canonical, (quarter % 4)*(np.pi/2), t % _TAU)


def _tolerance(atol: float) -> float:
    a = _real(atol)
    if a.ndim or a <= 0:
        raise ValueError("atol must be a positive finite scalar.")
    return float(a)


def _distance(a: float | Array, b: float | Array) -> Array:
    return np.abs((np.asarray(a) - b + np.pi) % _TAU - np.pi)


def _trig(t: Array, dtype: type = np.float64) -> tuple[Array, Array]:
    angle = np.asarray(t, dtype=dtype) % dtype(_TAU)
    c, s = np.cos(angle), np.sin(angle)
    for k, (cv, sv) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        at_axis = angle == dtype(k * np.pi / 2)
        c, s = np.where(at_axis, cv, c), np.where(at_axis, sv, s)
    return c, s


def _gamma(t: float | Array, dtype: type = np.float64) -> Array:
    c, s = _trig(np.asarray(t), dtype)
    y = s / np.sqrt(1 + c * c)
    return np.stack((c, y, c * y), axis=-1)


def _jets(t: float | Array, order: int) -> Array:
    """Taylor coefficients from h²(1 + cos² t) = 1 and Γ = (c, sh, csh)."""
    c0, s0 = _trig(np.asarray(t), _LD)
    c = np.empty((order + 1,) + c0.shape, dtype=_LD)
    s = np.empty_like(c)
    c[0], s[0] = c0, s0
    for j in range(1, order + 1):
        c[j], s[j] = -s[j - 1] / j, c[j - 1] / j
    a, h = np.zeros_like(c), np.zeros_like(c)
    for j in range(order + 1):
        a[j] = sum(c[k] * c[j - k] for k in range(j + 1))
    a[0] += 1
    h[0] = 1 / np.sqrt(a[0])
    # From 2 a h' + a' h = 0, avoiding symbolic expression growth.
    for j in range(1, order + 1):
        h[j] = -sum((2 * j - k) * a[k] * h[j - k]
                    for k in range(1, j + 1)) / (2 * j * a[0])
    y, z = np.zeros_like(c), np.zeros_like(c)
    for j in range(order + 1):
        y[j] = sum(s[k] * h[j - k] for k in range(j + 1))
        z[j] = sum(c[k] * y[j - k] for k in range(j + 1))
    return np.stack((c, y, z), axis=-1)


def seam(t: float | Array, *, derivative: int = 0) -> Array:
    """Return Γ=(cos t, sin t/√(1+cos²t), xy), or analytic derivative 0…12."""
    derivative = _integer(derivative, 0, "derivative")
    if derivative > 12:
        raise ValueError("derivative must lie between 0 and 12.")
    angle = _reduced(_real(t))
    if derivative == 0:
        return _gamma(angle)
    factorial = int(np.prod(np.arange(1, derivative + 1)))
    return np.asarray(_jets(angle, derivative)[derivative] * factorial, dtype=np.float64)


def sample_seam(n: int = 2048) -> tuple[Array, Array]:
    """Sample n≥16 uniformly spaced parameters in [0,2π), without closure."""
    n = _integer(n, 16, "n")
    t = np.linspace(0, _TAU, n, endpoint=False)
    return t, seam(t)


def marks() -> Array:
    """Return fresh records (k,name,t,xyz) for kA, with α=√(√2−1)."""
    a = np.sqrt(np.sqrt(2.0) - 1)
    b = np.arccos(a)
    t = (np.pi / 2, b, 0, _TAU - b, _S_T, np.pi + b, np.pi, np.pi - b)
    xyz = ((0, 1, 0), (a, a, a*a), (1, 0, 0), (a, -a, -a*a),
           (0, -1, 0), (-a, -a, a*a), (-1, 0, 0), (-a, a, -a*a))
    rows = np.recarray(8, dtype=[("k", "i8"), ("name", "U3"),
                                  ("t", "f8"), ("xyz", "f8", (3,))])
    rows.k, rows.name, rows.t, rows.xyz = np.arange(8), _NAMES, t, xyz
    return rows


def _points(points: Point | Array, *, scalar: bool = False) -> Array:
    p = _real(points)
    if p.ndim < 1 or p.shape[-1] != 3 or (scalar and p.shape != (3,)):
        raise ValueError("Expected points with final dimension 3.")
    if (np.any(np.abs(np.sum(p * p, axis=-1) - 1) > _CURVE_TOL)
            or np.any(np.abs(p[..., 2] - p[..., 0] * p[..., 1]) > _CURVE_TOL)):
        raise ValueError("Points must lie on the sphere and saddle z=xy.")
    return p


def _plane(plane: Plane) -> tuple[Array, float]:
    try:
        normal, offset = plane
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a plane (unit normal, offset).") from exc
    n, d = _real(normal), _real(offset)
    if n.shape != (3,) or d.ndim or abs(np.linalg.norm(n) - 1) > _CURVE_TOL:
        raise ValueError("A plane needs a unit normal of shape (3,) and scalar offset.")
    return n, float(d)


def _unit(n: Array) -> Array:
    size = np.sqrt(np.sum(n * n))
    if not np.isfinite(size) or size == 0:
        raise ArithmeticError("The cutting plane is unresolved.")
    n = n / size
    if n[np.argmax(np.abs(n))] < 0:
        n = -n
    return n


def _from_s(t: float) -> Array:
    p = _gamma(t, _LD)
    x, y, z = p
    # Rationalise 1+y on the lower half, including distances below √eps.
    plus = 2*x*x / ((1+x*x)*(1-y)) if y < 0 else 1+y
    return np.array((x, plus, z), dtype=_LD)


def _cut(tP: float, tQ: float) -> tuple[Array, float, float]:
    p, q = _angle(tP), _angle(tQ)
    if _distance(p, q) < 1e-9:
        q = p
    if p == _S_T and q == _S_T:
        n = np.array([1, 0, 1], dtype=_LD)
    elif p == _S_T or q == _S_T:
        other = q if p == _S_T else p
        x, plus, _ = _from_s(other)
        n = np.array([-plus, x*plus, -plus], dtype=_LD)
    elif p == q:
        x, plus, _ = _from_s(p)
        y = _gamma(p, _LD)[1]
        dx, dy, _ = _jets(p, 1)[1]
        n = np.array([plus*dx*y+x*dy, -x*x*dy, x*dy-plus*dx], dtype=_LD)
    else:
        P, Q = _from_s(p), _from_s(q)
        yp, yq = _gamma(p, _LD)[1], _gamma(q, _LD)[1]
        xp, xq = P[0], Q[0]
        mid, half = (_LD(p)+_LD(q))/2, (_LD(q)-_LD(p))/2
        dx = -2*np.sin(mid)*np.sin(half)
        if xp == 0 or xq == 0:
            dx = xq-xp
        if yp*yq > 0:
            dy = -2*dx*(xp+xq)/((1+xp*xp)*(1+xq*xq)*(yp+yq))
        else:
            _, sp = _trig(np.asarray(p), _LD)
            dp, dq = np.sqrt(1+xp*xp), np.sqrt(1+xq*xq)
            ds = 2*np.cos(mid)*np.sin(half)
            dy = ds/dq-sp*dx*(xp+xq)/(dp*dq*(dp+dq))
        n = np.array([P[1]*dx*yq+xp*dy, -xp*xq*dy, xp*dy-P[1]*dx], dtype=_LD)
    return _unit(n), p, q


def cut_plane(tP: float, tQ: float) -> Plane:
    """Plane through S,P,Q; gaps <1e−9 use P's tangent, and S uses its tangent."""
    n, _, _ = _cut(tP, tQ)
    return np.asarray(n, dtype=np.float64), float(-n[1])


def _plane_value(t: float | Array, n: Array, d: float | _LD) -> Array:
    x, y, _ = np.moveaxis(_gamma(t, _LD), -1, 0)
    bottom = y < 0
    # Compute only the safe rationalisation on each half of the seam.
    denom = (1+x*x) * np.where(bottom, 1-y, 1+y)
    small = 2*x*x / denom
    return np.where(bottom,
                    x*(n[0]-n[2]) + (n[1]+n[2]*x)*small - (n[1]+d),
                    x*(n[0]+n[2]) - (n[1]+n[2]*x)*small + (n[1]-d))


class _Deflated:
    """Sine deflation with analytic polynomial quotients at known-root clusters."""

    def __init__(self, n: Array, d: float | _LD, known: list[float]):
        self.n, self.d = n, d
        self.known = np.asarray(known, dtype=_LD)
        self.local = []
        pending = list(known)
        while pending:
            cluster = [pending.pop(0)]
            changed = True
            while changed:
                changed = False
                for k in pending.copy():
                    if any(_distance(k, r) < 1e-4 for r in cluster):
                        cluster.append(k)
                        pending.remove(k)
                        changed = True
            root = cluster[0]
            others = [k for k in known if k not in cluster]
            gap = min((float(_distance(k, r)) for k in others for r in cluster), default=_TAU)
            radius = min(1e-5, gap / 8)
            offsets = (np.asarray(cluster, dtype=_LD)-_LD(root)+_LD(np.pi)) % _LD(_TAU)-_LD(np.pi)
            coeff = _jets(root, len(cluster)+4) @ n
            divisor = np.polynomial.polynomial.polyfromroots(offsets)
            quotient, _ = np.polynomial.polynomial.polydiv(coeff, divisor)
            self.local.append((root, cluster, offsets, others, radius, quotient))

    def __call__(self, t: float | Array) -> Array:
        a = np.asarray(t, dtype=_LD)
        factors = 2 * np.sin((a[..., None] - self.known) / 2)
        denominator = np.prod(factors, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = _plane_value(a, self.n, self.d) / denominator
        for k, cluster, offsets, others, radius, coeff in self.local:
            delta = (a - _LD(k) + _LD(np.pi)) % _LD(_TAU) - _LD(np.pi)
            shifts = delta[..., None]-offsets
            close = np.min(np.abs(shifts), axis=-1) < radius
            if not np.any(close):
                continue
            polynomial = np.polynomial.polynomial.polyval(delta, coeff)
            ratio = np.prod(np.sinc(shifts/(2*_LD(np.pi))), axis=-1)
            remaining = np.prod(2*np.sin((a[..., None] - np.asarray(others, dtype=_LD))/2), axis=-1)
            # Each removed sine changes sign after an unwrapped turn.
            turns = np.rint((a[..., None]-np.asarray(cluster, dtype=_LD)-shifts)/_LD(_TAU)).astype(np.int64)
            with np.errstate(divide="ignore", invalid="ignore"):
                local = polynomial/(ratio*remaining)*np.where(np.sum(turns, axis=-1) % 2, -1, 1)
            value = np.where(close, local, value)
        return value


def _start(known: list[float]) -> float:
    nodes = np.sort(np.unique(known))
    gaps = np.diff(np.append(nodes, nodes[0] + _TAU))
    index = int(np.argmax(gaps))
    return float(nodes[index] + gaps[index] / 2)


def _bisect(function: object, left: float, right: float,
            tolerance: float, max_iter: int = 80) -> tuple[float, float]:
    lo, hi = _LD(left), _LD(right)
    flo, fhi = function(lo), function(hi)
    if not np.isfinite(flo) or not np.isfinite(fhi):
        raise ArithmeticError("Nonfinite deflated intersection value.")
    if flo == 0:
        return float(lo), 0.0
    if fhi == 0:
        return float(hi), 0.0
    if np.signbit(flo) == np.signbit(fhi):
        raise ArithmeticError("The residual crossing is not bracketed.")
    for _ in range(max_iter):
        if hi - lo <= tolerance:
            return float((lo + hi) / 2), float(hi - lo)
        mid = (lo + hi) / 2
        fm = function(mid)
        if not np.isfinite(fm):
            raise ArithmeticError("Nonfinite deflated intersection value.")
        if fm == 0:
            return float(mid), 0.0
        if np.signbit(fm) == np.signbit(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    raise ArithmeticError("The intersection did not converge within max_iter.")


def _fourth(tP: float, tQ: float, atol: float, max_iter: int) -> tuple[Array, float, float, Array, list[float]]:
    target = min(_tolerance(atol), 5e-13)
    max_iter = _integer(max_iter, 1, "max_iter")
    n, p, q = _cut(tP, tQ)
    known = [_S_T, p, q]
    g = _Deflated(n, -n[1], known)
    start = _start(known)
    root, error = _bisect(g, start, start + _TAU, target, max_iter)
    root %= _TAU
    # Preserve close distinct crossings; only bracket-scale coincidences are snapped.
    for k in known:
        if _distance(root, k) <= max(error, 4e-15):
            if abs(g(_LD(k))) <= 5e-16:
                root = k
                break
    point = seam(root)
    residual = abs(np.dot(n, np.asarray(point, dtype=_LD) - _S))
    if residual > 5e-13:
        raise ArithmeticError("The fourth crossing fails the plane residual tolerance.")
    return point, root, error, n, known


def fourth_intersection(tP: float, tQ: float, *, atol: float = 1e-12,
                        max_iter: int = 80) -> tuple[Array, float, float]:
    """Bisect the sine-deflated plane cut; return (R,tR,final bracket width)."""
    point, root, error, _, _ = _fourth(tP, tQ, atol, max_iter)
    return point, root, error


def negate(points: Array) -> Array:
    """Half-turn (x,y,z)↦(−x,y,−z), preserving shape and the input array."""
    return _points(points) * np.array([-1.0, 1.0, -1.0])


def _hits(parameters: list[float]) -> Hits:
    unique, counts = np.unique(np.asarray(parameters, dtype=np.float64) % _TAU,
                               return_counts=True)
    return unique, counts.astype(np.int64)


def add_geometric(tP: float, tQ: float, *, atol: float = 1e-12
                  ) -> tuple[Array, Array, Plane, Hits, float, float]:
    """Cut through S,P,Q and half-turn R; return sum,R,plane,hits,error,residual."""
    point, root, error, n, known = _fourth(tP, tQ, atol, 80)
    plane = np.asarray(n, dtype=np.float64), float(-n[1])
    residual = float(abs(np.dot(plane[0], point - _S)))
    return negate(point), point, plane, _hits(known + [root]), error, residual


def add_edwards(P: Point, Q: Point) -> Array:
    """Lift Edwards fractions x₃=(x₁y₂+y₁x₂)/(1−w), y₃=(y₁y₂−x₁x₂)/(1+w)."""
    x1, y1, _ = _points(P, scalar=True)
    x2, y2, _ = _points(Q, scalar=True)
    w = x1*x2*y1*y2
    x = (x1*y2+y1*x2) / (1-w)
    y = (y1*y2-x1*x2) / (1+w)
    return np.array([x, y, x*y], dtype=np.float64)


def _centre_normal(p: float, q: float, P: Array, Q: Array) -> Array:
    if p == q:
        return _unit(np.cross(P, _jets(p, 1)[1]))
    xp, yp, _ = P
    xq, yq, _ = Q
    if _distance(p, q) < 1e-3:
        # A secant remains a secant even below the usual tangent tolerance.
        dx = -2*np.sin((_LD(p)+q)/2)*np.sin((_LD(q)-p)/2)
        if xp == 0 or xq == 0:
            dx = xq-xp
        if yp*yq > 0:
            dy = -2*dx*(xp+xq)/((1+xp*xp)*(1+xq*xq)*(yp+yq))
        else:
            dy = yq-yp
        nz = xp*dy-yp*dx
    else:
        dx, dy = xq-xp, yq-yp
        nz = xp*yq-yp*xq
    return _unit(np.array([yp*yq*dx, -xp*xq*dy, nz], dtype=_LD))


def _centre_axis_roots(n: Array, p: float, q: float) -> list[float]:
    """Recover both branches of a vanishing denominator in the factored quartic."""
    nx, ny, nz = n
    x_axis = nx == 0
    roots = [0.0, np.pi] if x_axis else [np.pi/2, _S_T]
    if nz == 0:
        return roots
    # n_x=0: (1-x²)(n_y+n_z x)². n_y=0: x² times a quadratic.
    # Use a known non-axis crossing to avoid subtracting 1-cos²(t) near an axis.
    for t in (p, q):
        x, y, _ = _gamma(t, _LD)
        if (y if x_axis else x) != 0:
            partner = (-t if x_axis else np.pi-t) % _TAU
            if partner % _TAU in roots or partner == t:
                raise ArithmeticError("Distinct centre crossings exceed parameter resolution.")
            return roots + [t, partner]
    coordinate = -(ny if x_axis else nx)/nz
    if abs(coordinate) == 1:
        root = (0.0 if coordinate > 0 else np.pi) if x_axis else (
            np.pi/2 if coordinate > 0 else _S_T)
        roots += [root, root]
    elif abs(coordinate) < 1:
        if x_axis:
            t = float(np.arccos(coordinate))
            roots += [t, (-t) % _TAU]
        else:
            x = np.sqrt((1-coordinate*coordinate)/(1+coordinate*coordinate))
            roots += [float(np.arctan2(coordinate*np.sqrt(1+x*x), sign*x) % _TAU)
                      for sign in (-1, 1)]
    return roots


def _centre_polish(t: float, multiplicity: int, n: Array,
                   radius: float, target: float) -> float:
    """Newton on f (or its repeated-root derivative), confined to this crossing."""
    angle = _LD(t)
    left, right = angle-radius, angle+radius
    for _ in range(16):
        jets = _jets(angle, multiplicity) @ n
        if multiplicity == 1:
            x, y, _ = _gamma(angle, _LD)
            if abs(x) > abs(y):
                _, sine = _trig(np.asarray(angle), _LD)
                sign = np.copysign(_LD(1), x)
                difference = -sign*sine*sine/(1+abs(x))
                jets[0] = n[0]*x+y*((n[1]+sign*n[2])+n[2]*difference)
            else:
                jets[0] = _plane_value(angle, n, _LD(0))
        value, slope = jets[multiplicity-1], multiplicity*jets[multiplicity]
        if slope == 0:
            if value == 0:
                break
            raise ArithmeticError("A centre crossing has an unresolved derivative.")
        step = value/slope
        if abs(step) <= target:
            break
        trial = angle-step
        if not left < trial < right:
            trial = (angle+(left if step > 0 else right))/2
        angle = trial
    else:
        raise ArithmeticError("A centre crossing did not converge.")
    return float(angle % _TAU)


def _centre_quartic_roots(n: Array, p: float, q: float,
                          P: Array, Q: Array, target: float) -> list[float]:
    nx, ny, nz = n
    coefficients = np.array([-ny*ny, -2*ny*nz, nx*nx+ny*ny-nz*nz,
                             2*ny*nz, nx*nx+nz*nz], dtype=_LD)
    # Impose the two known factors before the companion solve. A direct quartic
    # eigensolve loses several digits when three x-roots approach an endpoint.
    remainder = coefficients.copy()
    for x in (P[0], Q[0]):
        for j in range(len(remainder)-2, -1, -1):
            remainder[j] += x*remainder[j+1]
        remainder = remainder[1:]
    product = P[0]*Q[0]
    # The constant-term identity avoids catastrophic subtraction when all three
    # roots near O or S have tiny x-coordinates.
    remainder[0] = coefficients[0]/product
    total = P[0]+Q[0]
    low_error = (abs(coefficients[1])+abs(remainder[0])*(abs(P[0])+abs(Q[0])))/abs(product)
    high_error = abs(coefficients[3])+abs(coefficients[4])*(abs(P[0])+abs(Q[0]))
    if low_error < high_error:
        remainder[1] = (coefficients[1]+remainder[0]*total)/product
    scale = np.max(np.abs(remainder))
    try:
        eigenvalues = np.polynomial.polynomial.polyroots(
            np.asarray(remainder/scale, dtype=np.float64))
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("The centre quartic could not be resolved.") from exc
    if len(eigenvalues) != 2 or not np.all(np.isfinite(eigenvalues)):
        raise ArithmeticError("The centre quartic has unresolved roots.")
    c, b, a = remainder
    discriminant = b*b-4*a*c
    # The companion solver uses float64. Its repeated-root uncertainty is O(√eps),
    # even with long-double coefficients; require both f=0 and f'=0 below as well.
    uncertainty = 16*np.finfo(float).eps*(b*b+abs(4*a*c))
    double = False
    if abs(discriminant) <= uncertainty:
        x = -b/(2*a)
        denominator = ny+nz*x
        if abs(x) <= 1 and denominator != 0:
            y = -nx*x/denominator
            t = np.arctan2(y*np.sqrt(1+x*x), x) % _TAU
            double = (abs(y*y*(1+x*x)-(1-x*x)) <= 5e-13
                      and abs(_jets(t, 1)[1] @ n) <= 16*np.finfo(float).eps)
    if double:
        xs = [(-b/(2*a), 2)]
        if np.max(np.abs(np.imag(eigenvalues))) > 8*np.sqrt(np.finfo(float).eps):
            raise ArithmeticError("The centre quartic has an unresolved complex cluster.")
    elif discriminant < 0:
        return [p, q]
    else:
        if discriminant == 0:
            raise ArithmeticError("A centre-quartic cluster could not be verified.")
        # Refine the two companion roots in long double without cancellation.
        u = -(b+np.copysign(np.sqrt(discriminant), b))/2
        xs = [(u/a, 1), (c/u, 1)]
    candidates = []
    for x, count in xs:
        if not -1-8*np.finfo(float).eps <= x <= 1+8*np.finfo(float).eps:
            raise ArithmeticError("A real centre-quartic root is outside the seam.")
        x = np.clip(x, -1, 1)
        denominator = ny+nz*x
        if denominator == 0:
            raise ArithmeticError("A centre-quartic branch could not be recovered.")
        y = -nx*x/denominator
        t = float(np.arctan2(y*np.sqrt(1+x*x), x) % _TAU)
        candidates.append((t, count))
    roots = [p, q]
    for t, count in candidates:
        neighbours = [float(_distance(t, k)) for k in (p, q)]
        neighbours += [float(_distance(t, k)) for k, _ in candidates if k != t]
        radius = min(neighbours)/3
        # Only a quartic cluster with a vanishing seam derivative can raise a
        # known crossing's multiplicity. Mere proximity never suffices.
        snapped = False
        for k in (p, q):
            axis_gap = float(np.min(_distance(k, np.arange(4)*np.pi/2)))
            snap = min(target, axis_gap/64)
            if p != q:
                snap = min(snap, float(_distance(p, q))/64)
            contact = _jets(k, 2) @ n
            derivative_error = 16*np.finfo(float).eps*min(1, abs(contact[2]))
            if (_distance(t, k) <= snap and abs(contact[1]) <= derivative_error):
                roots.extend([k]*count)
                snapped = True
                break
        if snapped:
            continue
        t = _centre_polish(t, count, n, max(radius, 8e-15), target)
        if count == 2 and abs(_jets(t, 1)[1] @ n) > 16*np.finfo(float).eps:
            raise ArithmeticError("A centre-quartic cluster is not a double crossing.")
        if t in roots:
            raise ArithmeticError("Distinct centre crossings exceed parameter resolution.")
        roots.extend([t]*count)
    return roots


def centre_section(tP: float, tQ: float, *, atol: float = 1e-10) -> tuple[Plane, Hits]:
    """All real crossings of the algebraic plane C,P,Q; exact opposite axes use z=0."""
    target = min(_tolerance(atol), 5e-13)
    p, q = _angle(tP), _angle(tQ)
    if (p, q) in ((0, np.pi), (np.pi, 0), (np.pi/2, _S_T), (_S_T, np.pi/2)):
        return (np.array([0.0, 0.0, 1.0]), 0.0), _hits([0, np.pi/2, np.pi, _S_T])
    P, Q = _gamma(p, _LD), _gamma(q, _LD)
    n = _centre_normal(p, q, P, Q)
    if n[0] == 0 or n[1] == 0:
        roots = _centre_axis_roots(n, p, q)
        # Snap the known crossings individually, preserving distinct parameters.
        for k in (p, q):
            if k in roots:
                continue
            index = int(np.argmin(_distance(np.asarray(roots), k)))
            roots[index] = k
    else:
        roots = _centre_quartic_roots(n, p, q, P, Q, target)
    parameters, counts = _hits(roots)
    points = seam(parameters)
    if (np.sum(counts) not in (2, 4) or p not in parameters or q not in parameters
            or np.any(np.abs(points @ n) > 5e-13)
            or np.any(np.abs(np.sum(points*points, axis=-1)-1) > 5e-13)
            or np.any(np.abs(points[:, 2]-points[:, 0]*points[:, 1]) > 5e-13)):
        raise ArithmeticError("The centre-section crossings could not be verified.")
    for t, count in zip(parameters, counts):
        if count > 1 and np.any(np.abs((_jets(t, count-1) @ n)[1:]) > 5e-13):
            raise ArithmeticError("A centre crossing's multiplicity could not be verified.")
    return (np.asarray(n, dtype=np.float64), 0.0), (parameters, counts)


def _projection_result(coordinates: Array, finite: Array) -> Projection:
    mask = np.asarray(finite, dtype=np.bool_)
    if not np.all(np.isfinite(coordinates[mask])):
        raise ArithmeticError("Finite projection coordinates exceed floating-point range.")
    return coordinates, mask


def project_centre(points: Array) -> Projection:
    """Centre lamp: (u,v)=(y/x,y); x=0 is infinite, with NaN coordinates."""
    p = _points(points)
    x, y, _ = np.moveaxis(p, -1, 0)
    finite = x != 0
    out = np.full(p.shape[:-1] + (2,), np.nan, dtype=np.float64)
    with np.errstate(over="ignore"):
        np.divide(y, x, out=out[..., 0], where=finite)
    out[..., 1] = np.where(finite, y, np.nan)
    return _projection_result(out, finite)


def project_cubic(points: Array) -> Projection:
    """S lamp: X=2(x+z)/(x−z), Y=4(1+y)/(x−z); extend S to (0,0)."""
    p = _points(points)
    x, y, _ = np.moveaxis(p, -1, 0)
    finite = (x != 0) | (y < 0)
    south = (x == 0) & (y < 0)
    active = finite & ~south
    minus = np.where(y > 0, 2*x*x / ((1+x*x)*np.where(y > 0, 1+y, 1)), 1-y)
    out = np.full(p.shape[:-1] + (2,), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        bottom_x = 4*x*x / ((1+x*x)*minus*minus)
        bottom_y = 8*x / ((1+x*x)*minus*minus)
        top_x = 2*(1+y)/minus
        top_y = 4*(1+y)/(x*minus)
    out[..., 0] = np.where(active, np.where(y < 0, bottom_x, top_x), np.nan)
    out[..., 1] = np.where(active, np.where(y < 0, bottom_y, top_y), np.nan)
    out = np.where(south[..., None], 0.0, out)
    return _projection_result(out, finite)


def project_sensor(points: Array) -> Projection:
    """S pinhole: (a,b)=(x,z)/(1+y), rationalised near S; S is infinite."""
    p = _points(points)
    x, y, _ = np.moveaxis(p, -1, 0)
    finite = (x != 0) | (y >= 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = np.where(y < 0, (1+x*x)*(1-y)/(2*x), x/(1+y))
        coordinates = np.stack((a, y*a), axis=-1)
    return _projection_result(np.where(finite[..., None], coordinates, np.nan), finite)


def project_plane(plane: Plane, screen: str) -> Array:
    """Homogeneous line coefficients on centre, cubic or sensor screen; validate lamp."""
    n, d = _plane(plane)
    x, y, z = n
    if screen == "centre":
        if abs(d) > _CURVE_TOL:
            raise ValueError("A centre screen requires a plane through C.")
        return np.array([y, z, x])
    if screen not in ("cubic", "sensor"):
        raise ValueError("Unknown screen.")
    if abs(d+y) > _CURVE_TOL:
        raise ValueError("This screen requires a plane through S.")
    return np.array([x+z, y, 2*(x-z)]) if screen == "cubic" else np.array([x, z, y])


def screen_frame(setup: str) -> dict:
    """Return a fresh orthonormal screen frame and its affine chart."""
    if not isinstance(setup, str) or setup not in SETUPS:
        raise ValueError("Unknown screen set-up.")
    root2 = np.sqrt(2.0)
    if setup == "centre":
        lamp, origin, normal = (0, 0, 0), (1, 0, 0), (1, 0, 0)
        e1, e2, scale = (0, 1, 0), (0, 0, 1), (1, 1)
        names, crop = ("u", "v"), ((-4, 4), (-1.2, 1.2))
        lamp_name, label = "C", "x = 1"
    elif setup == "cubic":
        lamp, origin = (0, -1, 0), (0.5, -1, -0.5)
        normal, e1 = (1/root2, 0, -1/root2), (1/root2, 0, 1/root2)
        e2, scale = (0, 1, 0), (2*root2, 4)
        names, crop = ("X", "Y"), ((-0.6, 10.4), (-4, 32))
        lamp_name, label = "S", "x − z = 1"
    else:
        lamp, origin, normal = (0, -1, 0), (0, 0, 0), (0, 1, 0)
        e1, e2, scale = (1, 0, 0), (0, 0, 1), (1, 1)
        names, crop = ("a", "b"), ((-2.3, 2.3), (-2.3, 2.3))
        lamp_name, label = "S", "y = 0"
    frame = {key: np.array(value, dtype=np.float64) for key, value in
             (("lamp", lamp), ("origin", origin), ("normal", normal), ("e1", e1), ("e2", e2))}
    frame.update(A=np.diag(np.asarray(scale, dtype=np.float64)), b=np.zeros(2),
                 h=float(np.dot(frame["origin"]-frame["lamp"], frame["normal"])),
                 chart_names=names, crop=crop, lamp_name=lamp_name, screen_label=label)
    return frame


def _coordinates(value: object, dimension: int) -> Array:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Expected real coordinates, with NaN for missing points.")
    result = np.asarray(raw, dtype=np.float64)
    if result.ndim < 1 or result.shape[-1] != dimension or np.any(np.isinf(result)):
        raise ValueError(f"Expected coordinates with final dimension {dimension} and no infinity.")
    return result


def ray_screen(points, lamp, origin, normal, eps: float = 1e-12) -> tuple[Array, Array]:
    """Intersect complete lamp-to-point lines with a screen, masking small denominators."""
    p, lamp, origin, normal = map(_real, (points, lamp, origin, normal))
    if (p.ndim < 1 or p.shape[-1] != 3
            or any(v.shape != (3,) for v in (lamp, origin, normal))):
        raise ValueError("Expected points with final dimension 3 and frame vectors of shape (3,).")
    eps = _tolerance(eps)
    h = float(np.dot(origin-lamp, normal))
    if abs(np.linalg.norm(normal)-1) > 1e-12 or not np.isfinite(h) or h <= 0:
        raise ValueError("The screen needs a unit normal and positive lamp-to-screen distance.")
    direction = p-lamp
    d = np.sum(direction*normal, axis=-1)
    scale = np.full(d.shape, np.nan, dtype=np.float64)
    np.divide(h, d, out=scale, where=np.abs(d) > eps)
    return lamp + scale[..., None]*direction, d


def chart_to_world(chart, setup: str) -> Array:
    """Embed chart coordinates on the screen, preserving NaN breaks and leading dimensions."""
    screen_frame(setup)
    c = _coordinates(chart, 2)
    a, b = np.moveaxis(c, -1, 0)
    if setup == "centre":
        out = np.stack((np.ones_like(a), a, b), axis=-1)
    elif setup == "cubic":
        out = np.stack((0.5+a/4, -1+b/4, -0.5+a/4), axis=-1)
    else:
        out = np.stack((a, np.zeros_like(a), b), axis=-1)
    return np.where(np.any(np.isnan(c), axis=-1)[..., None], np.nan, out)


def world_to_chart(H, setup: str) -> Array:
    """Read screen chart coordinates from world points, preserving NaN breaks."""
    screen_frame(setup)
    p = _coordinates(H, 3)
    x, y, z = np.moveaxis(p, -1, 0)
    if setup == "centre":
        out = np.stack((y, z), axis=-1)
    elif setup == "cubic":
        out = np.stack((2*(x+z), 4*(y+1)), axis=-1)
    else:
        out = np.stack((x, z), axis=-1)
    return np.where(np.any(np.isnan(p), axis=-1)[..., None], np.nan, out)


def screen_shadow(t, setup: str) -> dict:
    """Return stable seam images with separate finite, ray-direction, limit and pole masks."""
    screen_frame(setup)
    points = seam(t)
    projection = {"centre": project_centre, "cubic": project_cubic, "sensor": project_sensor}
    chart, finite = projection[setup](points)
    x, y, _ = np.moveaxis(points, -1, 0)
    limit = np.zeros(x.shape, dtype=np.bool_)
    if setup == "centre":
        d = x.copy()
    elif setup == "cubic":
        minus = np.where(y > 0, 2*x*x/((1+x*x)*np.where(y > 0, 1+y, 1)), 1-y)
        d = x*minus/np.sqrt(2.0)
        limit = (x == 0) & (y < 0)
    else:
        plus = 2*x*x/((1+x*x)*np.where(y < 0, 1-y, 1))
        d = np.where(y < 0, plus, 1+y)
    return {"H": chart_to_world(chart, setup), "chart": chart, "d": np.asarray(d),
            "finite": finite, "forward": finite & (d > 1e-12),
            "backward": finite & (d < -1e-12), "limit": limit, "pole": ~finite}


def _rectangle(rect) -> Array:
    bounds = _real(rect)
    if bounds.shape != (2, 2) or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Expected rectangle bounds ((xmin, xmax), (ymin, ymax)).")
    return bounds


def clip_polyline(xy, rect) -> list[Array]:
    """Clip a polyline to a closed rectangle, inserting crossings and retaining NaN breaks."""
    points, bounds = _coordinates(xy, 2), _rectangle(rect)
    if points.ndim != 2:
        raise ValueError("Expected a polyline of shape (n, 2).")
    if len(points) < 2:
        return []
    finite = np.all(np.isfinite(points), axis=-1)
    clean = np.where(finite[:, None], points, 0.0)
    start, end = clean[:-1], clean[1:]
    inside = finite & np.all((clean >= bounds[:, 0]) & (clean <= bounds[:, 1]), axis=-1)
    direction = end-start
    moving = direction != 0
    near, far = np.full_like(start, -np.inf), np.full_like(start, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = (bounds[:, 0]-start)/direction
        last = (bounds[:, 1]-start)/direction
    np.minimum(first, last, out=near, where=moving)
    np.maximum(first, last, out=far, where=moving)
    enter = np.maximum(0, np.max(near, axis=-1))
    leave = np.minimum(1, np.min(far, axis=-1))
    parallel_outside = np.any(~moving & ((start < bounds[:, 0]) | (start > bounds[:, 1])), axis=-1)
    same_side = np.any(((start < bounds[:, 0]) & (end < bounds[:, 0]))
                       | ((start > bounds[:, 1]) & (end > bounds[:, 1])), axis=-1)
    keep = finite[:-1] & finite[1:] & ~parallel_outside & ~same_side & (enter <= leave)
    indices = np.flatnonzero(keep)
    left, right = start[keep].copy(), end[keep].copy()
    for clipped, outside, axes, entering in (
            (left, ~inside[:-1][keep], np.argmax(near[keep], axis=-1), True),
            (right, ~inside[1:][keep], np.argmin(far[keep], axis=-1), False)):
        rows = np.flatnonzero(outside)
        axis = axes[rows]
        delta = direction[keep][rows]
        first, last = start[keep][rows], end[keep][rows]
        local = np.arange(len(rows))
        upper = (delta[local, axis] < 0) if entering else (delta[local, axis] > 0)
        edge = bounds[axis, upper.astype(int)]
        # Anchor at the closer endpoint rather than subtracting two enormous values.
        closer = abs(edge-last[local, axis]) < abs(edge-first[local, axis])
        base = np.where(closer[:, None], last, first)
        other = 1-axis
        clipped[rows, axis] = edge
        clipped[rows, other] = (base[local, other] + (edge-base[local, axis])
                                * (delta[local, other]/delta[local, axis]))
        np.clip(clipped, bounds[:, 0], bounds[:, 1], out=clipped)
    pieces, current, previous = [], [], -2
    for k, i in enumerate(indices):
        if i != previous+1 or not inside[i]:
            if current:
                pieces.append(np.asarray(current))
            current = [left[k]]
        current.append(right[k])
        previous = i
    if current:
        pieces.append(np.asarray(current))
    return pieces


def seam_shadow_segments(setup: str, n: int = 4096, extra_t=(), rect=None) -> list[Array]:
    """Sample, split at exact poles, clip and embed the complete closed seam image."""
    frame = screen_frame(setup)
    n = _integer(n, 1, "n")
    extra = _reduced(_real(extra_t)).ravel()
    parameters = np.unique(np.concatenate((np.linspace(0, _TAU, n, endpoint=False),
                                           marks().t, extra, [_TAU])))
    chart = screen_shadow(parameters, setup)["chart"]
    pieces = clip_polyline(chart, frame["crop"] if rect is None else rect)
    return [chart_to_world(piece, setup) for piece in pieces]


def _line_rectangle(line: Array, bounds: Array) -> Array | None:
    a, b, c = line
    middle = np.mean(bounds, axis=-1)
    if abs(a) >= abs(b):
        point = np.array([-(b*middle[1]+c)/a, middle[1]])
    else:
        point = np.array([middle[0], -(a*middle[0]+c)/b])
    direction = np.array([-b, a])/max(abs(a), abs(b))
    enter, leave = -np.inf, np.inf
    for j in range(2):
        if direction[j] == 0:
            rounding = 8*np.finfo(np.float64).eps*max(1, abs(point[j]), np.max(abs(bounds[j])))
            if not bounds[j, 0]-rounding <= point[j] <= bounds[j, 1]+rounding:
                return None
        else:
            ends = (bounds[j]-point[j])/direction[j]
            enter, leave = max(enter, np.min(ends)), min(leave, np.max(ends))
    if enter > leave:
        rounding = 8*np.finfo(np.float64).eps*max(1, abs(enter), abs(leave))
        if enter-leave > rounding:
            return None
        enter = leave = (enter+leave)/2
    return np.clip(point + np.array([enter, leave])[:, None]*direction,
                   bounds[:, 0], bounds[:, 1])


def screen_trace(normal, offset, setup: str, rect=None) -> dict:
    """Return the cutting plane's trace in screen coordinates and clipped world endpoints."""
    frame = screen_frame(setup)
    normal, offset = _plane((normal, offset))
    bounds = _rectangle(frame["crop"] if rect is None else rect)
    q_line = np.array([normal @ frame["e1"], normal @ frame["e2"],
                       normal @ frame["origin"]-offset])
    coefficients = np.linalg.solve(frame["A"].T, q_line[:2])
    chart_line = np.r_[coefficients, q_line[2]-coefficients @ frame["b"]]
    parallel = bool(np.all(np.abs(q_line[:2]) <= 1e-12))
    clipped = None if parallel else _line_rectangle(chart_line, bounds)
    segment = None if clipped is None else chart_to_world(clipped, setup)
    return {"q_line": q_line, "chart_line": chart_line, "parallel": parallel, "segment": segment}


def lamp_plane_contacts(setup: str) -> tuple[dict, ...]:
    """Return the real contacts of the lamp's plane with the seam and their local orders.

    The sensor plane y = -1 touches the seam at S with order 2; its other two
    intersections with the complex curve are non-real points at infinity.
    """
    screen_frame(setup)
    if setup == "sensor":
        return ({"name": "S", "t": _S_T, "multiplicity": 2, "is_lamp": True},)
    return ({"name": "O", "t": np.pi/2, "multiplicity": 3 if setup == "cubic" else 1,
             "is_lamp": False},
            {"name": "S", "t": _S_T, "multiplicity": 1, "is_lamp": setup == "cubic"})


def sphere_mesh(n_lon: int = 64, n_lat: int = 32) -> tuple[Array, Array, Array]:
    """Unit sphere mesh of shape (n_lat+1,n_lon+1), with longitude closure."""
    n_lon = _integer(n_lon, 8, "n_lon")
    n_lat = _integer(n_lat, 4, "n_lat")
    lon, lat = np.meshgrid(np.linspace(0, _TAU, n_lon+1),
                           np.linspace(-np.pi/2, np.pi/2, n_lat+1))
    x, y, z = np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)
    x[:, -1], y[:, -1], z[:, -1] = x[:, 0], y[:, 0], z[:, 0]
    return x, y, z


def section_circle(plane: Plane, n: int = 256) -> Array:
    """n≥1 points centred at dn, radius √(1−d²), without a duplicate endpoint."""
    normal, d = _plane(plane)
    n = _integer(n, 1, "n")
    if abs(d) > 1 + _CURVE_TOL:
        raise ValueError("The plane misses the unit sphere.")
    d = float(np.clip(d, -1, 1))
    basis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, basis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angles = np.linspace(0, _TAU, n, endpoint=False)
    return d*normal + np.sqrt(max(0.0, 1-d*d)) * (np.cos(angles)[:, None]*u
                                                + np.sin(angles)[:, None]*v)


def half_turn_arc(P: Point, n: int = 96) -> Array:
    """Rotate P about the y-axis from 0 to −π, including both endpoints; n≥2."""
    p = _points(P, scalar=True)
    n = _integer(n, 2, "n")
    theta = np.linspace(0, -np.pi, n)
    c, s = np.cos(theta), np.sin(theta)
    out = np.column_stack((c*p[0]+s*p[2], np.full(n, p[1]), -s*p[0]+c*p[2]))
    out[0], out[-1] = p, negate(p)
    return out


def _prime(p: int) -> int:
    p = _integer(p, 3, "p")
    if p >= 200 or p % 2 == 0 or any(p % d == 0 for d in range(3, int(np.sqrt(p))+1, 2)):
        raise ValueError("p must be an odd prime below 200.")
    return p


def affine_points(p: int) -> Array:
    """Lexicographic int64 rows (x,y,xy mod p) satisfying x²+y²+x²y²=1."""
    p = _prime(p)
    x, y = np.meshgrid(np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij")
    valid = (x*x+y*y+x*x*y*y-1) % p == 0
    return np.column_stack((x[valid], y[valid], (x[valid]*y[valid]) % p))


def _residue_point(P: tuple[int, int], p: int) -> tuple[int, int]:
    raw = np.asarray(P, dtype=object)
    if raw.shape != (2,) or any(isinstance(v, (bool, np.bool_))
                                or not isinstance(v, (int, np.integer)) for v in raw):
        raise ValueError("Expected two integer representatives.")
    x, y = (int(v) % p for v in raw)
    if (x*x+y*y+x*x*y*y-1) % p:
        raise ValueError("The residue point is off the curve.")
    return x, y


def add_edwards_mod(P: tuple[int, int], Q: tuple[int, int], p: int) -> tuple[int, int, int]:
    """Exact forward Edwards fractions modulo p; zero denominators raise ArithmeticError."""
    p = _prime(p)
    x1, y1 = _residue_point(P, p)
    x2, y2 = _residue_point(Q, p)
    w = x1*x2*y1*y2
    denx, deny = (1-w) % p, (1+w) % p
    if denx == 0 or deny == 0:
        raise ArithmeticError("An Edwards denominator vanishes in this affine chart.")
    x = (x1*y2+y1*x2) * pow(denx, -1, p) % p
    y = (y1*y2-x1*x2) * pow(deny, -1, p) % p
    return x, y, x*y % p


def smallest_root(p: int) -> int | None:
    """Smallest residue root of r⁴+2r²−1, or None, by exhaustive enumeration."""
    p = _prime(p)
    return next((r for r in range(p) if (r**4+2*r*r-1) % p == 0), None)


def marks_mod(p: int) -> Array:
    """Fresh (k,name,xyz) records from α↦r, verified against eight forward additions."""
    p = _prime(p)
    r = smallest_root(p)
    if r is None:
        raise ValueError("The marking polynomial has no root modulo p.")
    xy = ((0, 1), (r, r), (1, 0), (r, -r), (0, -1), (-r, -r), (-1, 0), (-r, r))
    xyz = np.array([(x % p, y % p, x*y % p) for x, y in xy], dtype=np.int64)
    current = (0, 1, 0)
    for expected in xyz:
        if current != tuple(expected):
            raise ArithmeticError("The residue marks disagree with the forward walk.")
        current = add_edwards_mod(current[:2], (r, r), p)
    if current != (0, 1, 0):
        raise ArithmeticError("The residue walk does not close after eight additions.")
    rows = np.recarray(8, dtype=[("k", "i8"), ("name", "U3"), ("xyz", "i8", (3,))])
    rows.k, rows.name, rows.xyz = np.arange(8), _NAMES, xyz
    return rows


def display_primes(limit: int = 200) -> tuple[int, ...]:
    """Primes p<limit≤200 with p≡3 mod 4 and a root of r⁴+2r²−1."""
    limit = _integer(limit, 0, "limit")
    if limit > 200:
        raise ValueError("limit must not exceed 200.")
    return tuple(p for p in range(3, limit, 4)
                 if all(p % d for d in range(3, int(np.sqrt(p))+1, 2))
                 and smallest_root(p) is not None)

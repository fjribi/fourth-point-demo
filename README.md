# The Fourth Point — Interactive Companion

Streamlit app for adding points on the tennis-ball seam, the intersection of the unit sphere
with the saddle z = xy, read as an elliptic curve.
Companion to: *Where Did the Fourth Point Go? A tennis ball for the elliptic-curve group law,
from the real seam to the curve modulo p* (F. Jribi, 2026).

## What it does

- Draws the seam (gold) on a translucent sphere with its eight marks kA, k = 0, …, 7
  (O, A, T = 2A, 3A, S = 4A, 5A, 3T = 6A, 7A), O the identity and S the pinhole
- Adds two points P and Q by one plane cut and one half-turn: the plane through S, P and Q
  meets the seam in a fourth point R, and the half-turn about the axis SO,
  (x, y, z) ↦ (−x, y, −z), sends R to P + Q
- Checks every sum against the Edwards formula in the top-view coordinates
  (x² + y² = 1 − x²y²) and prints the distance between the two results
- Shows three central projections ("shadows") for the same selected pair, one set-up at a
  time: a rotatable 3D scene with the lamp, the ball and the pane, beside the flat 2D
  plot of the same set-up in the same chart window. The centre set-up uses its own plane
  through C, P and Q:
  - **Textbook cubic, lamp at S**, screen x − z = 1: the cubic Y² = X³ + 4X; the plane
    becomes the chord through P, Q and R, and the half-turn becomes the reflection Y ↦ −Y
  - **Centre lamp, quartic**, screen x = 1: a sheet of light through C, P and Q meets the
    seam in two or four points
  - **Pinhole at S, upright image**, screen y = 0: the cubic (a + b)(a² + b²) = a − b with O
    at the centre; the half-turn is the half-turn of the picture
- Reads the same integer equations modulo a prime p ≡ 3 (mod 4): the affine points of the
  p × p grid, the eight marks kA (α sent to the smallest root of t⁴ + 2t² − 1), the
  forward addition P + Q with its third coordinate z ≡ xy, and a step-by-step walk
  O, A, 2A, …, 8A = O

It simulates the forward group law on one toy curve. It is not a key-recovery device.

## Quick start

In a virtual environment (recommended, so the pinned versions do not touch your system Python):

```bash
python3 -m venv ~/.venvs/fourth-point
source ~/.venvs/fourth-point/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Leave the environment with `deactivate`.

Tests (computation module and interface):

```bash
pip install pytest
python -m pytest -q
```

The optional Chromium checks (the ball's camera, and the shadow scene's presets, saved
views and resizing) run against a local app:

```bash
pip install playwright
python -m playwright install chromium
# With the app running in another terminal:
DEMO_BROWSER_URL=http://localhost:8501 python -m pytest -q tests/test_app.py -k chromium
```

Set `DEMO_CHROMIUM` to the path of a Chromium executable to use one that is already installed.

## Files

- `app.py`: the interface (sections, sidebar blocks, captions, the ball and the 2D plots)
- `seam_math.py`: all curve arithmetic, projections, screen frames and clipping (NumPy only)
- `shadow_scene.py`: the 3D shadow scene and its camera presets, built from `seam_math`
- `tests/`: the computation tests (`test_seam_math.py`, `test_screen.py`), the scene tests
  (`test_shadow_scene.py`) and the interface tests (`test_app.py`)
- `.streamlit/config.toml`: the dark theme (`base = "dark"`, gold primary colour); every chart
  uses the same dark background. The app needs no secrets.

## Controls

The section strip at the top selects The ball, Shadows, Modulo p or About. The sidebar holds
the shared choice of P and Q, then the parameters of the selected section.

| Control | Range | Default |
|---------|-------|---------|
| Point selection | Eight marks / Free points | Eight marks |
| P, Q | O, A, T, 3A, S, 5A, 3T, 7A | T, A |
| Free parameters t / π of P and Q | 0–2, step 0.001 | the current marks |
| Show labels | on / off | on |
| Reset example | restores P = T, Q = A (nothing else) | — |
| *The ball:* Show cutting circle, Show half-turn | on / off | on |
| *The ball:* Surfaces | Sphere, Saddle z = xy, Cylinder 1, Cylinder 2 (translucent) | Sphere |
| *The ball:* Reset view | restores the default camera | — |
| *Shadows:* Set-up | Textbook cubic, lamp at S / Centre lamp, quartic / Pinhole at S, upright image | Textbook cubic |
| *Shadows:* View | 3D (scene and 2D plot) / 2D (the plot only) | 3D |
| *Shadows, 3D:* Free, Whole pane, Face the screen, Eye at the lamp | camera presets for the selected set-up | Free |
| *Shadows, 3D:* Reset view; *2D:* Reset plot | restore the Free view, or the plot window | — |
| *Shadows, more options:* Rays | Off / Selected (P, Q, R, P + Q) / Marks + samples | Selected |
| *Shadows, more options:* Lamp's plane, Screen fill | on / off | off, on |
| *Shadows, more options:* Cutting plane, Half-turn (S set-ups) | on / off | on |
| *Shadows, more options:* Forward projections only | on / off (3D only; the 2D plot stays complete) | off |
| *Modulo p:* Prime p | 7, 23, 31, 47; all twelve display primes below 200 with the toggle | 7 |
| *Modulo p:* Step through kA | k = 0, …, 8 with Previous and Next | 0 |

**The surfaces.** The seam is the base curve of the pencil of quadrics spanned by the sphere and
the saddle, so any two distinct members meet exactly in it. The ball can show the sphere, the
saddle z = xy and two cylinders of the pencil, (x + y)² + (z − 1)² = 2 and
(x − y)² + (z + 1)² = 2. Both cylinders are elliptic, with cross-section semi-axes 1 and √2 and
centre lines one radius above (cylinder 1) and below (cylinder 2) the ball's centre. The saddle
and cylinders are shown as finite patches near the ball, containing the complete seam.

Every section keeps its settings while another section is shown. Turning the ball or a
shadow scene is kept when P or Q change, when display options change and when you visit
another section; each set-up keeps its own view. **Reset view** restores the default camera.
Labels are light text on a dark halo, with short leader lines, so they stay readable over the
seam.

**The pane and the full lines.** The 3D pane is a transparent slice of projection lines: a
seam point and its image lie on one full line through the lamp, and crossing the ball loses no
images. The rectangle only crops the picture; its edge is not infinity, and small arrows show
where a branch leaves it. The pane and the 2D plot share one chart window (on the cubic,
X from −0.6 to 10.4 and Y from −32 to 32). Forward portions, met on the screen-facing side of
the lamp, are solid; backward extensions, met behind the lamp, are dashed in the same red and
supply the lower half of the cubic. S, the lamp, has only a limiting image at (0, 0), drawn
hollow on the cubic pane; on the pinhole screen S is at infinity. A seam point other than
the lamp in the lamp's plane, parallel to the pane, has no finite image: its ray is parallel
to the pane and ends in an arrow. Any parallel pane not through the lamp shows the same
picture, scaled about the lamp; this one gives the textbook coordinates.

**Free**, the opening view, is an inclined perspective: the eye is on the lamp's side, about
27° above the pane and 30° off its long axis, so the pane recedes diagonally like a floor (on
the cubic its far end is positive Y). It is framed on the construction: the ball fills about
two fifths of the height, upper left, with the images near the origin; the far end of the
pane may leave the frame, and a caption names selected images that lie farther along it.
**Whole pane** draws the same view back to show the whole pane, the lamp and the ball.
**Face the screen** looks along the pane's normal without perspective, so the rectangle keeps
its true shape; on the cubic X and Y have different unit lengths, so it does not reproduce the
2D aspect. **Eye at the lamp** puts a
perspective camera exactly at the lamp, turned towards the forward selected points: each
visible seam point then covers its own image. A camera cannot see behind itself, so backward
images have no visible partner there; the 2D plot keeps the complete picture.
The direction is chosen when you click; later point edits keep the view. Click **Eye at the
lamp** again to re-aim. With no forward selected point, it aims at T on the cubic pane and
at the pane centre in the other set-ups.

The ball and the shadow scenes use Streamlit's supported v2 component API to retain Plotly's
camera between updates. Its JavaScript bundle comes from the installed Plotly package; no
extra package or external script service is needed. The 2D charts use `st.plotly_chart`.

## What to look for

1. **The worked example, T + A = 3A.** With α = √(√2 − 1), the plane through S, T and A is
   z + α²(x − y − 1) = 0. Its fourth crossing is R = 5A; the half-turn about SO carries 5A to
   3A. The Edwards formula gives the same point up to rounding; the app prints the distance
   between the two results.
2. **Doubling, A + A = T.** With P = Q the plane contains the tangent at A, so A is a double
   crossing; the fourth crossing is 3T and the half-turn gives T.
3. **The identity.** Choose Q = O: the plane through S, P and O meets the seam again at −P,
   and the half-turn returns P. Choose P = Q = S: the plane x + z = 0 meets the seam three
   times at S and once at O, so S + S = O.
4. **Lamp at S.** On the cubic the same cut is the chord through P = T at (2, 4),
   Q = A at about (9.2232, 28.6614) and R = 5A at about (0.4337, −1.3477); reflecting R across
   the X-axis gives 3A. The crossing at S, the lamp itself, is removed from every section, so
   three crossings remain: that is where the fourth point goes. O, by contrast, leaves the
   screen and survives at infinity.
5. **Lamp at C.** The sheet of light through C, T and A meets the seam at T, 3T, A and 3A;
   T and 3T share the origin of the screen.
6. **Modulo 7.** The eight marks exhaust the curve: (0,1), (3,3), (1,0), (3,4), (0,6), (4,4),
   (6,0), (4,3) for k = 0, …, 7. The addition T + A = 3A reads (1, 0) + (3, 3) = (3, 4), with
   third coordinate 3 · 4 ≡ 5. Modulo 23 and 31 the affine curve has 24 and 32 points. The
   labels kA record the walk; they are displayed, not measured. **Step through kA** adds A
   once per click; the eighth addition returns to O.
7. **In 3D.** With T + A on the textbook cubic, R = 5A lies on the far side of the lamp's plane:
   its line through S meets the pane behind the lamp, shown dashed, and its image still lies
   on the chord, in the lower half. T lies on the pane and is its own image. O's ray runs
   parallel to the pane, which is why O has no finite image. **Forward projections only**
   hides the backward extensions in 3D; the 2D plot then names R = 5A as omitted.

## Dependencies

- Python 3.10+ (deployed with 3.12)
- streamlit, numpy, plotly (versions pinned in `requirements.txt`)
- pytest, for the tests only

## Links

- Technical note: <https://www.researchgate.net/publication/419957149_Where_Did_the_Fourth_Point_Go_A_tennis_ball_for_the_elliptic-curve_group_law_from_the_real_seam_to_the_curve_modulo_p>
- Medium article: link forthcoming

## Author and licence

F. Jribi. MIT licence; see `LICENSE`.

# Technical Investigation Report: Mathematical Structure, Boundary Continuity, and Empirical Behavior of the TransDatRO Bicubic Grid-Shift Interpolation

**Document Type:** Independent Geodetic & Numerical-Analysis Investigation  
**Subject:** 2D Horizontal Grid-Shift Interpolation in Romania's `TransDatRO` / `RomGEO` Transformation (`ETRS89 <-> Stereo 70`)  
**Reference Grid:** `rom_grid3d_25.09.spg` (`53 x 72` nodes, `11,000 m` spacing, `2,689` valid nodes, release `25.09` / `2025-10-20`)  
**Primary Specifications:** ANCPI `Help_TransDatRO_code_source_EN.pdf` (13 pp.); Avramiuc, Dragomir, & Rus (2009), *RevCAD* pp. 105–114; `pytransdat/trans_grid.py` (`Grid.BiInterp`)  
**Reproducibility Script:** [`generate_figures.py`](generate_figures.py)

---

## 1. Executive Summary

This report documents an independent mathematical and empirical investigation of the 16-node bicubic interpolation formula used to evaluate horizontal grid-shift corrections $(\Delta N, \Delta E)$ in Romania's official coordinate transformation software `TransDatRO` (`ETRS89 <-> Stereo 70`). The investigation was motivated by a close reading of the published `TransDatRO` algorithm specification and reference implementation, and is intended both as a technical brief for an independent coordinate-transformation specialist and as a basis for collegial consultation with the algorithm's principal author, Dr. Neculai Avramiuc.

**Key Findings:**

1. **Exact Specification-to-Code Parity:** The reference implementation (`pytransdat/trans_grid.py`, `Grid.BiInterp`) matches the official ANCPI developer specification (`articles/Help_TransDatRO_code_source_EN.pdf`) to floating-point machine precision (`2.22e-15 m`), with one documented editorial subscript typo in the printed mixed-derivative formula $f_{xy}^m$ where the code uses the intended interior corner `(i+1, j+1)`.
2. **One-Sided Parabolic Derivative Stencil ($C^0$ Globally, Not $C^1$):** Although the interpolant uses a $4 \times 4$ (16-node) cubic Hermite polynomial on each `11 km x 11 km` cell, it estimates the boundary partial derivatives using **three-node one-sided finite differences** oriented inward toward the cell interior—rather than centered differences across the cell wall. Equivalently, at every shared cell wall, the left cell arrives tangent to the parabola through `(k-2, k-1, k)`, whereas the right cell departs tangent to the parabola through `(k, k+1, k+2)`.
3. **Exact Algebraic Consequence at Cell Boundaries:** Because the arrival and departure tangents at a shared wall $k$ come from different three-node parabolas, the first derivative jumps across every cell boundary by exactly $-\frac{1}{2}\Delta^4 g_k$ (minus one-half of the fourth central difference). Across the `1,977` interior onshore East walls and `1,977` interior onshore North walls of `rom_grid3d_25.09.spg`, the mean 2D slope discontinuity is **`18.81 ppm`** (East walls, max **`71.04 ppm`**) and **`18.27 ppm`** (North walls, max **`79.10 ppm`**)—exceeding even simple Bilinear interpolation (`15.22 ppm` and `15.32 ppm` mean; `65.01 ppm` and `62.16 ppm` max).
4. **Midpoint Agreement vs. Quarter-Point Divergence:** Algebraically, `TransDatRO` and standard $C^1$ Catmull-Rom bicubic interpolation produce **identical values at all grid nodes and at every cell midpoint ($x = 0.5$)**, but diverge inside the cell near the quarter-points ($x \approx 0.2113$ and $0.7887$), reaching up to **`57.37 mm`** (`14.28 mm` RMS) across onshore Romania. On a pure cubic $f(x)=x^3$, `TransDatRO` exhibits twice the truncation error of Catmull-Rom with opposite sign (`-2x(x-1)(2x-1)` vs. `+x(x-1)(2x-1)`) and can produce non-monotonic undershoots (`-0.189` at $x=0.195$).
5. **Sub-Millimeter Round-Trip Closure & Open Context:** Across `13,900` onshore test points, `Stereo 70 -> ETRS89 -> Stereo 70` round-trip closure remains sub-millimeter (`mean = 0.137 mm`, `p99 = 0.155 mm`, `max = 0.188 mm`), because round-trip iteration tests local invertibility rather than cross-wall derivative continuity. Without access to the original 894 control points, the Least-Squares Prediction (LSP) covariance model, and the 306 Class B validation residuals, an external review cannot determine whether this one-sided stencil was an intentional design choice paired with grid generation or an unintended artifact of assembling one-sided finite-difference formulas.

---

## 2. Plain-English Explanation of the Findings

When a geodetic grid provides distortion shifts $(\Delta N, \Delta E)$ only at discrete `11 km x 11 km` corners, transforming a survey point inside a cell requires a smooth rule for blending those corner values. A standard **bicubic Hermite** interpolator builds a smooth cubic surface inside each square cell by specifying four pieces of information at each of the four corners: the shift value itself, the East-West slope, the North-South slope, and the corner twist.

To make adjacent cells join seamlessly without a crease (a property mathematicians call **$C^1$ continuity**), the slope at which you *leave* the left cell at a shared border must equal the slope at which you *enter* the right cell at that same border. Standard bicubic schemes (such as Catmull-Rom or Akima) guarantee this by computing the slope at any grid node $k$ using its symmetric left and right neighbors, $k-1$ and $k+1$. Because both the left cell $[k-1, k]$ and the right cell $[k, k+1]$ look up the exact same neighbors around node $k$, they automatically agree on the slope at the shared wall.

In `TransDatRO`, however, each cell computes its corner slopes using **only nodes on its own side plus one step outward in the opposite direction**:
- At the **left wall** of a cell ($x=0$), the algorithm fits a parabola through the cell's own left node, right node, and one node further right—`(0, 1, 2)`—and uses that parabola's starting slope.
- At the **right wall** of a cell ($x=1$), the algorithm fits a parabola through one node to the left, the left node, and the right node—`(-1, 0, 1)`—and uses that parabola's ending slope.

Think of two road engineers paving adjacent `11 km` highway segments that meet at a bridge (`node k`). The left engineer aligns the bridge approach to match the curve of the three milestones behind them (`k-2, k-1, k`). The right engineer aligns the bridge exit to match the curve of the three milestones ahead of them (`k, k+1, k+2`). Neither engineer uses the centered milestones `(k-1, k, k+1)` straddling the bridge. The two pavements meet at the exact same elevation at the bridge (`node k`), so there is no step drop—but their slopes do not match, creating a subtle **kink (hinge)** right at the cell border.

Two practical nuances follow from this geometry:
- **Why standard checks rarely notice it:** At every grid node *and* at the exact center of every cell ($x = 0.5$), `TransDatRO` gives the exact same numerical shift as a smooth centered Catmull-Rom interpolator. Differences only appear in the off-center interiors of cells (peaking near `21%` and `79%` across a cell), and slope kinks only appear in differential quantities (like baseline scale or strain) across cell walls—never in single-point round-trip closure tests.
- **How large the effect is in everyday surveying:** An average slope change of `18.3–18.8 ppm` (`~0.018 mm/m`) across a cell border means a `100 m` cadastral baseline straddling that wall experiences about **`1.8 mm`** of differential distortion (`~7.9 mm` per `100 m` at the onshore maximum of `79.1 ppm`), while a `1 km` baseline experiences **`18–19 mm`** on average (`79 mm` worst case). For single-point centimeter GNSS positioning this is imperceptible; it matters primarily when comparing precision baselines across cell borders or expecting smooth surface derivatives.
- **Why we frame this as an open question:** Because we do not have the original 894 control points or the Least-Squares Prediction parameters used to build the grid, external analysis cannot rule out that the grid values or validation tests were paired with this exact formula.

> **Visual Reading Guide:** If you only have time for one figure in this report, see **Figure 2** in Section 4.1: the orange and purple dashed parabolas show the exact two curves whose tangents collide at the shared cell wall (`col 37`), creating the kink in the red `TransDatRO` curve.

---

## 3. Complete Mathematical Formulation & Exact Proofs

All algebraic identities in this section were independently verified symbolically using `SymPy` ([`data/symbolic_proofs.json`](data/symbolic_proofs.json)) and numerically against `pytransdat/trans_grid.py` (`Grid.BiInterp`).

### 3.1 Exact 16-Node Stencil and `Grid.BiInterp` Indexing

In `pytransdat/trans_grid.py`, a target point $(N, E)$ inside cell $(i, j)$ has normalized coordinates $u = (N - N_i)/\Delta N_{\text{step}} \in [0, 1]$ and $v = (E - E_j)/\Delta E_{\text{step}} \in [0, 1]$. The 16 stencil nodes $g_0, \dots, g_{15}$ are indexed row-major around the target cell:
$$g_{4a + b} = f(i - 1 + a,\; j - 1 + b), \qquad a, b \in \{0, 1, 2, 3\}.$$
The target cell corners are $g_5 = (i, j)$, $g_6 = (i, j+1)$, $g_9 = (i+1, j)$, and $g_{10} = (i+1, j+1)$ (**Figure 1A**). Along any horizontal slice ($u = 0$, local coordinate $x = v \in [0, 1]$, stencil nodes $g_{-1}, g_0, g_1, g_2$), `Grid.BiInterp` sets the end derivatives to:
$$f'(0) = \frac{-g_2 + 4g_1 - 3g_0}{2}, \qquad f'(1) = \frac{3g_1 - 4g_0 + g_{-1}}{2}.$$
Substituting these into the standard cubic Hermite basis $H_{00}(x), H_{10}(x), H_{01}(x), H_{11}(x)$ yields the exact 1D node-weight kernels (**Figure 1B**):
$$P_{\text{TD}}(x) = w_{-1}(x)g_{-1} + w_0(x)g_0 + w_1(x)g_1 + w_2(x)g_2,$$
where:
$$w_{-1}(x) = \frac{x^2(x - 1)}{2}, \qquad w_0(x) = -\frac{(x - 1)(3x^2 - x + 2)}{2},$$
$$w_1(x) = \frac{x(3x^2 - 5x + 4)}{2}, \qquad w_2(x) = -\frac{x(x - 1)^2}{2}, \qquad \sum_{m=-1}^{2} w_m(x) \equiv 1.$$

![16-Node Stencil and 1D Impulse-Response Basis Kernel](figures/fig1_stencil_and_kernel.png)
*Figure 1: (A) Exact 16-node stencil indexing in `Grid.BiInterp`, showing the one-sided three-node derivative stencils at $x=0$ and $x=1$. (B) 1D impulse-response kernel $W_{\text{TD}}(t)$ for a unit perturbation at $t=0$, showing the sharp V-cusp at $t=0$ ($\Delta W' = -3.0$), slope kinks at $t=\pm 1$, and non-tangential landing at $t=\pm 2$, contrasted with $C^1$ Catmull-Rom and $C^0$ Bilinear.*

### 3.2 Parabolic-Arc Equivalence and Tangent Geometry

The one-sided finite differences $f'(0)$ and $f'(1)$ have an exact geometric meaning. Let $Q_{\text{right}}(x)$ be the unique quadratic parabola passing through $(0, g_0)$, $(1, g_1)$, and $(2, g_2)$, and let $Q_{\text{left}}(x)$ be the unique quadratic parabola passing through $(-1, g_{-1})$, $(0, g_0)$, and $(1, g_1)$:
$$Q_{\text{right}}(x) = \frac{g_0(x-1)(x-2)}{2} - g_1 x(x-2) + \frac{g_2 x(x-1)}{2},$$
$$Q_{\text{left}}(x) = \frac{g_{-1} x(x-1)}{2} - g_0 (x+1)(x-1) + \frac{g_1 (x+1)x}{2}.$$
Symbolic verification (`SymPy`) confirms three exact identities:
1. $Q'_{\text{right}}(0) = \frac{-g_2 + 4g_1 - 3g_0}{2} = f'(0)$.
2. $Q'_{\text{left}}(1) = \frac{3g_1 - 4g_0 + g_{-1}}{2} = f'(1)$.
3. $P_{\text{TD}}(x) \equiv (1 - x)\,Q_{\text{right}}(x) + x\,Q_{\text{left}}(x)$.

That is, inside each cell $[0, 1]$, `TransDatRO` is a **linear blend of two quadratic parabolas**—but blended in the *reverse* direction of Overhauser/Catmull-Rom blending (which uses $(1-x)Q_{\text{left}}(x) + x Q_{\text{right}}(x)$). Consequently, at a shared wall $k$, the left cell $[k-1, k]$ arrives tangent to $Q_{\text{left}}$ (nodes $k-2, k-1, k$), while the right cell $[k, k+1]$ departs tangent to $Q_{\text{right}}$ (nodes $k, k+1, k+2$), as illustrated on a real onshore cell in **Figure 2**.

### 3.3 Exact Wall Slope-Jump Identity and Mixed-Derivative Asymmetry

Consider two adjacent cells meeting at shared wall $k$ with local stencil $(g_{k-2}, g_{k-1}, g_k, g_{k+1}, g_{k+2})$. Subtracting the left cell's arrival slope from the right cell's departure slope gives:
$$\Delta f'(k) = f'_{k^+}(0) - f'_{k^-}(1) = \frac{-g_{k+2} + 4g_{k+1} - 3g_k}{2} - \frac{3g_k - 4g_{k-1} + g_{k-2}}{2}$$
$$= -\frac{1}{2}\left(g_{k-2} - 4g_{k-1} + 6g_k - 4g_{k+1} + g_{k+2}\right) = -\frac{1}{2}\,\Delta^4 g_k.$$
For comparison, across the same wall:
- **Catmull-Rom / PCHIP / Akima / Natural Spline:** $\Delta f'(k) \equiv 0$ ($C^1$ continuous).
- **Bilinear interpolation:** $\Delta f'(k) = g_{k-1} - 2g_k + g_{k+1} = +\Delta^2 g_k$.

In 2D, the same one-sided structure extends to the mixed partial derivatives $f_{xy}$ (`df[12..15]` in `Grid.BiInterp`), where each corner cross-derivative uses a 9-node asymmetric quadrant rather than centered four-corner differences. Both `Help_TransDatRO_code_source_EN.pdf` and Avramiuc et al. (2009) also print a minor typographical index $p(i+2, j+2)$ in the formula for $f_{xy}^m$ (top-right corner), whereas the actual `Grid.BiInterp` code evaluates the intended corner $p(i+1, j+1)$ (`g10`).

### 3.4 Polynomial Reproduction, $2\times$ Cubic Truncation Error, and Non-Monotonic Undershoot

Evaluating $P_{\text{TD}}(x)$ on monomials $\{1, x, x^2, x^3\}$ sampled at $\{-1, 0, 1, 2\}$ demonstrates (**Figure 3**):
- **Degrees 0, 1, 2 ($1, x, x^2$):** Reproduced **exactly** ($P_{\text{TD}}(x) - x^d \equiv 0$), because both underlying parabolas $Q_{\text{left}}$ and $Q_{\text{right}}$ are exact for quadratics.
- **Degree 3 ($f(x) = x^3$, nodes $[-1, 0, 1, 8]$):**
  - `TransDatRO` yields $P_{\text{TD}}(x) = -3x^3 + 6x^2 - 2x$, with truncation error:
    $$P_{\text{TD}}(x) - x^3 = -2x(x - 1)(2x - 1), \qquad \max_{x \in [0, 1]} |e_{\text{TD}}(x)| = \frac{1}{3\sqrt{3}} \approx 0.19245.$$
  - `Catmull-Rom` yields $P_{\text{CR}}(x) = 3x^3 - 3x^2 + x$, with truncation error $+x(x - 1)(2x - 1)$ ($\max \approx 0.096225$).
  - Thus, `TransDatRO` has **exactly $2\times$ the cubic truncation error** of Catmull-Rom with the **opposite sign**. On strictly increasing, non-negative cubic data $[-1, 0, 1, 8]$ over $[0, 1]$, $P_{\text{TD}}(x)$ starts with a negative slope $f'(0) = -2$ and dips to an unphysical negative minimum of **`-0.189`** at $x = (2 - \sqrt{2})/3 \approx 0.195$.

![Cubic Reproduction Error and Non-Monotonic Undershoot](figures/fig3_cubic_error_and_overshoot.png)
*Figure 3: (A) Response of `TransDatRO` and `Catmull-Rom` to strictly increasing cubic data $f(x)=x^3$ on $[0, 1]$. (B) Exact $O(h^3)$ truncation error curves, showing `TransDatRO` has twice the error amplitude of Catmull-Rom with inverted sign.*

### 3.5 Impulse-Response Kernel $W_{\text{TD}}(t)$

Setting a single node $g_0 = 1$ and all other nodes to $0$ yields the piecewise impulse-response kernel $W_{\text{TD}}(t)$ on $t \in [-2, 2]$ (**Figure 1B**):
$$W_{\text{TD}}(t) = \begin{cases}
-\frac{1}{2}(t+1)^2(t+2), & t \in [-2, -1], \\
\frac{1}{2}(t+1)(3t^2 + t + 2), & t \in [-1, 0], \\
-\frac{1}{2}(t-1)(3t^2 - t + 2), & t \in [0, 1], \\
\frac{1}{2}(t-2)(t-1)^2, & t \in [1, 2].
\end{cases}$$
Unlike Catmull-Rom's smooth $C^1$ bell, $W_{\text{TD}}(t)$ exhibits a **sharp V-cusp at $t=0$** (slope jumps from $+1.5$ to $-1.5$, $\Delta W'(0) = -3.0$), slope kinks at $t=\pm 1$ ($-2.0 \to 0.0$ at $t=1$), and a non-zero landing slope of $\pm 0.5$ at $t=\pm 2$.

---

## 4. Empirical Grid Audit & Visual Diagnostics Across Romania

### 4.1 Worked Onshore Example: Row 23, Shared Wall at Column 37

To illustrate the exact mechanism on real Romanian geodetic data, **Figure 2** plots a horizontal 1D slice of Northing shift $\Delta N$ along `row 23` (`N = 466,634.564 m`) across five consecutive onshore nodes in central Romania (`cols 35–39`, `E = 494.783 km` to `538.783 km`), centered on the shared East wall at `col 37` (`E = 516,783.040 m`). Full numerical details are archived in [`data/worked_cell_example.json`](data/worked_cell_example.json).

- **Grid node values ($\Delta N$):** `col 35 = -0.7218 m`, `col 36 = -0.6977 m`, `col 37 = -0.0103 m`, `col 38 = +0.1656 m`, `col 39 = +0.2089 m`.
- **Left cell (`cols 36–37`) arrival at wall `col 37`:** Driven by $Q_L$ through `(35, 36, 37)`, arriving with slope `+1.0191 m/step` (**`+92.6 ppm`**).
- **Right cell (`cols 37–38`) departure from wall `col 37`:** Driven by $Q_R$ through `(37, 38, 39)`, departing with slope `+0.2422 m/step` (**`+22.0 ppm`**).
- **Resulting slope break:** $\Delta f' = 0.2422 - 1.0191 = -0.7770\text{ m/step}$ (**`-70.63 ppm`**), matching $-\frac{1}{2}\Delta^4 g = -\frac{1}{2}(1.5539)$ to floating-point precision.

![Onshore Parabolic-Arc Tangents at Row 23 Col 37](figures/fig2_parabolic_tangent_geometry.png)
*Figure 2: Onshore worked example (`row 23`, `cols 35–39`, central Romania). The left cell (`36–37`) arrives at shared wall `col 37` tangent to parabola $Q_L$ (`92.6 ppm`), while the right cell (`37–38`) departs tangent to parabola $Q_R$ (`22.0 ppm`), creating a `-70.6 ppm` slope break. Centered Catmull-Rom (blue dotted) passes smoothly through the wall.*

To make both the **kinks at both cell walls** and the **opposing interior S-shape** easy to read without tracking Stereo 70 column indices, **Figure 2b** plots the **exact same real slice (`row 23, cols 34–39`)** using simplified sequential labels **`Node 0` through `Node 5`** (where the target cell `[Node 2, Node 3]` corresponds to `[col 36, col 37]`):
- **At `Node 2` (`col 36`):** Arriving from `[1, 2]` uses `Arc (0, 1, 2)` (green), while departing into `[2, 3]` switches to `Arc (2, 3, 4)` (dark orange).
- **At `Node 3` (`col 37`):** Arriving from `[2, 3]` uses `Arc (1, 2, 3)` (orange), while departing into `[3, 4]` switches to `Arc (3, 4, 5)` (purple).
- **Inside `[Node 2, Node 3]`:** Because `TransDatRO` uses steep outward-looking parabolic tangents at both walls while the smooth $C^1$ reference curve (blue dotted) uses flatter centered tangents, the two curves form mirror-image S-shapes that cross at the exact midpoint ($x = 0.5$).

![Intuitive Single-View Parabolic Arcs and Tangents (Nodes 0-5)](figures/fig2b_intuitive_arcs_and_tangents.png)
*Figure 2b: Simplified `Node 0..5` view of the exact same `row 23, cols 34–39` slice, showing all four three-node parabolic arcs and their matching tangents at both walls of target cell `[Node 2, Node 3]` alongside the smooth $C^1$ reference curve.*

### 4.2 National Wall-by-Wall Audit (Onshore vs. Offshore/Buffer)

Using the official Stereo 70 national land boundary polygon (`data/boundaries/romania_border_st70.geojson`), we separated all valid 5-node wall stencils in `rom_grid3d_25.09.spg` into **onshore walls** (strictly inside Romania's land border) and **offshore/buffer walls** (Black Sea / Danube delta edge). The full audit ([`data/national_continuity_audit.json`](data/national_continuity_audit.json)) reveals a critical distinction (**Table 1**, **Figure 4**):

- Extreme outliers near the Black Sea / Danube edge (`row 21, col 69` East wall `99.4 ppm`; `row 21, col 70` North wall `590.9 ppm`) lie **outside** Romania's land border (`inside = False`).
- Strictly **inside** Romania's land border (`1,977` East walls, `1,977` North walls), `TransDatRO` exhibits larger mean, 95th-percentile, and maximum slope breaks than Bilinear interpolation in both directions.

| Wall Subset | Count | `TransDatRO` Mean (ppm) | `TransDatRO` P95 (ppm) | `TransDatRO` Max (ppm) | `Bilinear` Mean (ppm) | `Bilinear` Max (ppm) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Onshore East Walls (2D Norm)** | 1,977 | **18.81** | **41.06** | **71.04** (`r30, c35`) | 15.22 | 65.01 |
| **Onshore North Walls (2D Norm)** | 1,977 | **18.27** | **40.79** | **79.10** (`r13, c41`) | 15.32 | 62.16 |
| All Valid East Walls (incl. buffer) | 2,448 | 17.36 | 39.93 | 99.44 (`r21, c69`) | 15.76 | 86.44 |
| All Valid North Walls (incl. buffer) | 2,397 | 18.34 | 41.81 | 590.92 (`r21, c70`) | 16.84 | 370.82 |

![National 2D Slope-Break Maps](figures/fig4_national_kink_map.png)
*Figure 4: Spatial distribution of 2D slope discontinuities $|\Delta(\partial \mathbf{d}/\partial E)|$ (A) and $|\Delta(\partial \mathbf{d}/\partial N)|$ (B) across `rom_grid3d_25.09.spg` with Romania's land border overlaid. Blue stars mark the strictly onshore maxima (`71.0 ppm` East wall, `79.1 ppm` North wall).*

**Figure 5A** zooms in on the worst onshore North-wall discontinuity (`row 13, col 41`, `78.5 ppm` $\Delta N$ kink, `79.1 ppm` 2D), contrasting `TransDatRO`'s sharp V-hinge against `Catmull-Rom`, `PCHIP`, and `Natural Spline`. **Figure 5B** illustrates neighbor-induced interior curvature on an onshore cell (`row 45, cols 35–36`), where `TransDatRO` bows by `8.9 mm` relative to linear interpolation across the cell.

![Worst Onshore North-Wall Kink and Interior Bowing](figures/fig5_onshore_worst_case_slices.png)
*Figure 5: (A) Worst onshore North-wall slope break (`row 13, col 41`) comparing `TransDatRO` against $C^1$/$C^2$ alternatives. (B) Interior bowing (`8.9 mm` vs. linear) on onshore cell `row 45, cols 35–36`.*

### 4.3 Comparison with Standard Interpolation Schemes & Round-Trip Closure

**Table 2** ([`data/scheme_comparison_11km.csv`](data/scheme_comparison_11km.csv)) and **Figures 6–7** compare `TransDatRO` against five standard schemes on all valid onshore 1D slices across Romania, evaluating interior discrepancies across 21 sub-cell points ($x \in [0, 1]$) per cell.

| Scheme | Continuity | Cubic $x^3$ Max Error | Onshore East Mean / Max (ppm) | Onshore North Mean / Max (ppm) | Interior Max Diff vs. `TransDatRO` RMS / Max (mm) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`TransDatRO`** | **$C^0$ (slope breaks)** | 0.19245 | **18.81 / 71.04** | **18.27 / 79.10** | 0.00 / 0.00 |
| `Bilinear` | $C^0$ (slope breaks) | 0.38490 | 15.22 / 65.01 | 15.32 / 62.16 | 18.24 / 77.32 |
| `Catmull-Rom` | $C^1$ | 0.09623 | 0.00 / 0.00 | 0.00 / 0.00 | 14.28 / 57.37 |
| `PCHIP` | $C^1$ | 0.12500 | 0.00 / 0.00 | 0.00 / 0.00 | 20.08 / 91.48 |
| `Akima` | $C^1$ | 0.09623 | 0.00 / 0.00 | 0.00 / 0.00 | 17.21 / 64.88 |
| `Natural Spline` | $C^2$ | 0.00000 | 0.00 / 0.00 | 0.00 / 0.00 | 13.11 / 49.52 |

- **Round-Trip Closure (`Figure 6B`):** Across `13,900` onshore test points (`~4.15 km` spacing), `Stereo 70 -> ETRS89 -> Stereo 70` round-trip closure achieves `mean = 0.137 mm`, `p95 = 0.145 mm`, `p99 = 0.155 mm`, and `max = 0.188 mm`. Because the inverse transformation iteratively inverts the exact forward `Grid.BiInterp` surface at the local point, internal round-trip consistency is insensitive to $C^1$ continuity across cell walls.
- **Interior Discrepancy (`Figure 7`):** Although `TransDatRO` and `Catmull-Rom` agree to `0.0 mm` at every cell midpoint ($x=0.5$), their maximum interior difference near the quarter-points reaches `14.28 mm` RMS and `57.37 mm` maximum in steep distortion zones.

![Scheme Comparison and Round-Trip Closure](figures/fig6_scheme_comparison_and_roundtrip.png)
*Figure 6: (A) Onshore East- and North-wall 2D slope-break magnitudes across interpolation schemes. (B) Histogram of `13,900`-point onshore round-trip closure errors (`mean = 0.137 mm`, `max = 0.188 mm`).*

![Interior Discrepancy CDF and Spatial Map](figures/fig7_bilinear_vs_bicubic_discrepancy.png)
*Figure 7: (A) Cumulative distribution of maximum interior 2D discrepancy vs. `TransDatRO` across onshore cells. (B) Spatial map of `max |TransDatRO - Catmull-Rom|` per onshore cell (mm).*

### 4.4 Four-Way Verification Against Official ANCPI / RomGEO Software & API

To rule out any discrepancy between our reference script (`pytransdat`) and the official Romanian transformation engines, we selected 16 high-leverage Stereo 70 verification points ([`data/official_transdatro_verification_points.csv`](data/official_transdatro_verification_points.csv)) targeting:
- Exact grid nodes and midpoints (`P01`, `P03`, `P05`, `P09`),
- Off-center quarter-points where `TransDatRO` diverges most from centered Catmull-Rom (`P02`, `P07`, `P14`),
- Tight `10 m` straddles across the strongest onshore East and North wall kinks (`P04`–`P06`, `P08`–`P10`, `P11`–`P12`),
- Neighbor-induced bowing (`P13`) and off-axis 2D interior points exercising `f_xy` (`P15`, `P16`).

All 16 points were independently cross-checked across three official ANCPI / RomGEO production endpoints using `grid_version: 25.09`:

| Official Verification Channel | Transformation Direction | Max 2D / Angular Difference vs. `pytransdat` | Notes |
| :--- | :--- | :--- | :--- |
| **ANCPI Official Desktop App** | `Stereo 70 -> ETRS89` (DMS) | **`0.000010"` (`0.318 mm`)** | Matches to the 5th decimal place of arcseconds (display precision limit) |
| **RomGEO Official Web Portal** | `ETRS89 -> Stereo 70` (m) | **`0.000 mm`** | Exact millimeter agreement on all 16 points ([`romgeo_portal_etrs89_input.txt`](data/romgeo_portal_etrs89_input.txt)) |
| **Live RomGEO REST API** (`api.romgeo.ro/api/v1`) | `ETRS89 -> Stereo 70` (m) | **`0.173 mm`** | Confirms `grid_version: 25.09`; within 1 mm API text formatting & round-trip tolerance ([`romgeo_api_comparison.csv`](data/romgeo_api_comparison.csv)) |

This four-way parity confirms that every mathematical behavior analyzed in this report is an exact property of the production `TransDatRO` / `RomGEO` transformation engine.

---

## 5. Geodetic Assessment: Expected Properties, Practical Context & Known Unknowns

### 5.1 International Geodetic Grid-Interpolation Practice

A review of canonical national datum-transformation grids (IOGP Report 373-07-2 — *EPSG Guidance Note 7-2*, July 2026) highlights two standard design philosophies:
1. **Dense Grids with Low-Order Interpolation:** Canada's **NTv2** (1995), the UK's **OSTN02 / OSTN15** (`1 km` spacing, EPSG §4.6.4), and standard **PROJ** grid shifts use **bilinear** interpolation on dense grids. As EPSG Guidance Note 7-2 (§4.5.4, p. 148) notes: *"generally the density of grid nodes should be such that any reasonable grid interpolation mechanism will give the same offset value. Bilinear interpolation is the most usual grid interpolation mechanism."*
2. **Coarser Grids with Higher-Order Smooth Interpolation:** The US **NADCON 5** (`biquadratic`, 2017–2020) and **CGVD** (§4.11.6) use higher-order interpolation when grid spacing is coarser (`~1–9 km`), typically expecting smoother local curvature and reduced cell-to-cell artifacts.

In `TransDatRO`, the grid spacing was originally `15 km` (`.GRD` format in `Help_TransDatRO_code_source_EN.pdf`, Appendix 3) and was refined to `11 km` in `rom_grid3d_25.09.spg`. At `11 km` spacing, `Bilinear` vs. `TransDatRO` differs by up to `77.32 mm` (`18.24 mm` RMS), confirming that the choice of higher-order interpolation materially affects sub-decimeter coordinates on an `11 km` grid.

### 5.2 Expected Mathematical Properties vs. Observed Behavior

In numerical analysis and geodesy, a 16-node bicubic Hermite interpolator is normally expected to provide:
1. **$C^1$ continuity across cell boundaries** (continuous first derivatives, zero slope kinks).
2. **Symmetric, centered derivative stencils** ($f'(k) = (g_{k+1} - g_{k-1})/(2h)$) so that the interpolant has no directional bias.
3. **Optimal $O(h^3)$ or $O(h^4)$ truncation error** without unnecessary overshoot.

`TransDatRO`'s one-sided stencil satisfies none of these three properties—exhibiting $C^0$ slope breaks larger than Bilinear, asymmetric tangent attachment, and $2\times$ cubic error—while still requiring all 16 stencil nodes per cell.

### 5.3 Practical Scale Context & Known Unknowns

From a practical surveying standpoint, an average onshore slope break of `18.3–18.8 ppm` (`0.018–0.019 mm/m`, or `~1.8 mm` per `100 m`) and even the onshore maximum of `79.1 ppm` (`0.079 mm/m`, or `~7.9 mm` per `100 m`) is negligible for single-point GNSS positioning (`cm`-level) and only becomes mathematically visible in differential baselines crossing cell boundaries, local strain computations, or precision engineering networks.

Crucially, **external analysis cannot determine whether this stencil should be regarded as an unintended implementation choice or an intentional part of a coupled system** without access to three missing pieces of information:
1. **The original 894 control points** used to generate the `rom_grid3d` distortion grid.
2. **The Least-Squares Prediction (LSP) covariance model** and regularization parameters used to populate the `11 km` nodes.
3. **The 306 NGN Class B validation points** (Ilie et al., 2022, reporting `0.8 mm` 2D RMSE and `1 mm` max residual across Romania) and whether any residuals were evaluated near cell quarter-points vs. nodes/midpoints.

---

## 6. Open Questions for Peer Review & Author Consultation

To keep this investigation open and constructive, we propose the following focused questions for (a) independent geodetic peer review and (b) consultation with Dr. Neculai Avramiuc:

1. **Origin of the One-Sided Stencil:** Was the choice of one-sided 3-node derivatives at $x=0$ and $x=1$ in `Grid.BiInterp` (`(-g_2 + 4g_1 - 3g_0)/2` and `(3g_1 - 4g_0 + g_{-1})/2`) derived intentionally for a specific geodetic or boundary-handling reason, or was it assembled from standard one-sided finite-difference formulas without noticing that reversing them across the cell breaks $C^1$ continuity?
2. **Interaction with Grid Generation (LSP):** When the `rom_grid3d` shift nodes were computed via Least-Squares Prediction from the 894 control points, was the grid simply sampled at node locations independently of the interpolator, or was any optimization/validation performed using `Grid.BiInterp` itself?
3. **Validation Point Distribution (Ilie et al., 2022):** In the `0.8 mm` 2D RMSE Class B validation (306 points), were any control or check points located near the quarter-points ($x \approx 0.21, 0.79$) of cells with large $\Delta^3 g$ where `TransDatRO` and `Catmull-Rom` diverge by `14–57 mm`?
4. **Mixed-Derivative Typo in Published Specs:** Both `Help_TransDatRO_code_source_EN.pdf` and Avramiuc et al. (2009) print $p(i+2, j+2)$ in the formula for $f_{xy}^m$, whereas `Grid.BiInterp` uses $p(i+1, j+1)$ (`g10`). Can ANCPI confirm that `g10` is the canonical intended formula?
5. **Future Grid Releases:** Given that `rom_grid3d_25.09.spg` uses an `11 km` step, would a future denser grid (e.g., `1–2 km` with bilinear interpolation per EPSG 373-07-2 §4.5.4) or a $C^1$ bicubic formulation ever be considered, or is backward compatibility with existing `TransDatRO` realizations paramount?

---

## 7. References & Reproducibility

### Primary References
- **ANCPI Specification:** *Help_TransDatRO_code_source_EN.pdf* (13 pp., `articles/Help_TransDatRO_code_source_EN.pdf`).
- **Published Algorithm Paper:** Avramiuc, N., Dragomir, P. I., & Rus, T. (2009). *Mathematical model for coordinate transformation between ETRS89 and Stereo 70*. *RevCAD* (Journal of CAD), pp. 105–114.
- **Independent Validation:** Ilie, A.-M., et al. (2022). *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, Vol. V-4-2022, pp. 181–188.
- **International Standards:** IOGP Report 373-07-2 — *EPSG Guidance Note 7-2: Coordinate Conversions and Transformations including Formulas* (July 2026, `articles/373-07-2.pdf`, §4.5.4, §4.6.4, §4.11.6).
- **Reference Implementation:** `pytransdat/trans_grid.py` (`Grid.BiInterp`, `Grid2D`) and `pytransdat/trans_ro.py` (`TransRO`).

### Reproducibility
All symbolic proofs, national continuity statistics, scheme comparisons, and 300-DPI figures can be regenerated deterministically from the repository root using Python (`numpy`, `scipy`, `sympy`, `shapely`, `matplotlib`):
```powershell
python reports/transdatro_bicubic_investigation/generate_figures.py
```
Generated artifacts:
- [`data/symbolic_proofs.json`](data/symbolic_proofs.json)
- [`data/worked_cell_example.json`](data/worked_cell_example.json)
- [`data/national_continuity_audit.json`](data/national_continuity_audit.json)
- [`data/scheme_comparison_11km.csv`](data/scheme_comparison_11km.csv)
- [`data/official_transdatro_verification_points.csv`](data/official_transdatro_verification_points.csv)
- [`data/romgeo_portal_etrs89_input.txt`](data/romgeo_portal_etrs89_input.txt)
- [`data/romgeo_api_comparison.csv`](data/romgeo_api_comparison.csv)
- [`figures/fig1_stencil_and_kernel.png`](figures/fig1_stencil_and_kernel.png), [`figures/fig2_parabolic_tangent_geometry.png`](figures/fig2_parabolic_tangent_geometry.png), [`figures/fig2b_intuitive_arcs_and_tangents.png`](figures/fig2b_intuitive_arcs_and_tangents.png), through [`figures/fig7_bilinear_vs_bicubic_discrepancy.png`](figures/fig7_bilinear_vs_bicubic_discrepancy.png)

"""Reproducible symbolic, numerical, and visual audit of the TransDatRO bicubic stencil.

This standalone script verifies the mathematical properties of the 16-node bicubic
grid-shift interpolation implemented in ``pytransdat/trans_grid.py`` against the
official ANCPI developer specification (``articles/Help_TransDatRO_code_source_EN.pdf``),
audits slope continuity across all valid and onshore cells of ``rom_grid3d_25.09.spg``,
compares standard interpolation alternatives, and generates all figures and data tables
for ``reports/transdatro_bicubic_investigation/report.md``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import shapely
import sympy as sp
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pytransdat.trans_grid import Grid2D  # noqa: E402
from pytransdat.trans_ro import TransRO  # noqa: E402

REPORT_DIR = REPO_ROOT / "reports" / "transdatro_bicubic_investigation"
DATA_DIR = REPORT_DIR / "data"
FIG_DIR = REPORT_DIR / "figures"
BORDER_GEOJSON = REPO_ROOT / "data" / "boundaries" / "romania_border_st70.geojson"

STEP_M = 11000.0
PPM_FACTOR = 1.0e6 / STEP_M  # 1 m/step = 90.909... ppm (or mm/km)


def load_romania_polygon() -> shapely.Geometry:
    """Load and prepare the Stereo 70 Romania national land border polygon.

    :returns: Prepared Shapely geometry in Stereo 70 (Easting, Northing) meters.
    """
    payload = json.loads(BORDER_GEOJSON.read_text(encoding="utf-8"))
    geoms = [
        shapely.from_geojson(json.dumps(feat["geometry"]))
        for feat in payload["features"]
    ]
    geom = geoms[0] if len(geoms) == 1 else shapely.union_all(geoms)
    shapely.prepare(geom)
    return geom


def run_symbolic_proofs() -> dict[str, Any]:
    """Derive and verify the 1D and 2D algebraic properties of TransDatRO bicubic.

    :returns: Dictionary of exact SymPy expressions and numerical checks.
    """
    x = sp.Symbol("x")
    gm1, g0, g1, g2 = sp.symbols("g_m1 g_0 g_1 g_2")

    # TransDatRO 1D Hermite end-conditions (matching Grid.BiInterp):
    # At x=0: df_0 = (-g2 + 4*g1 - 3*g0) / 2
    # At x=1: df_1 = (3*g1 - 4*g0 + gm1) / 2
    df_0 = (-g2 + 4 * g1 - 3 * g0) / 2
    df_1 = (3 * g1 - 4 * g0 + gm1) / 2

    # Cubic Hermite basis on [0, 1]
    h00 = 2 * x**3 - 3 * x**2 + 1
    h10 = x**3 - 2 * x**2 + x
    h01 = -2 * x**3 + 3 * x**2
    h11 = x**3 - x**2

    poly_td = sp.expand(h00 * g0 + h10 * df_0 + h01 * g1 + h11 * df_1)

    # Proof 1: Basis kernels w_{-1}(x), w_0(x), w_1(x), w_2(x)
    w_m1 = sp.factor(sp.collect(poly_td, gm1).coeff(gm1))
    w_0 = sp.factor(sp.collect(poly_td, g0).coeff(g0))
    w_1 = sp.factor(sp.collect(poly_td, g1).coeff(g1))
    w_2 = sp.factor(sp.collect(poly_td, g2).coeff(g2))
    assert sp.simplify(w_m1 + w_0 + w_1 + w_2 - 1) == 0

    # Catmull-Rom 1D centered Hermite end-conditions for comparison
    df_0_cr = (g1 - gm1) / 2
    df_1_cr = (g2 - g0) / 2
    poly_cr = sp.expand(h00 * g0 + h10 * df_0_cr + h01 * g1 + h11 * df_1_cr)

    # Proof 2: Polynomial reproduction on 1, x, x^2, x^3
    subs_monomials = {}
    for deg in range(4):
        vals = {gm1: (-1) ** deg, g0: 0**deg, g1: 1**deg, g2: 2**deg}
        p_td = sp.expand(poly_td.subs(vals))
        p_cr = sp.expand(poly_cr.subs(vals))
        subs_monomials[f"x^{deg}"] = {
            "transdatro_poly": str(p_td),
            "transdatro_error": str(sp.factor(p_td - x**deg)),
            "catmull_rom_poly": str(p_cr),
            "catmull_rom_error": str(sp.factor(p_cr - x**deg)),
        }

    # Proof 3: Slope-jump identity at shared wall k (g_m2, g_m1, g_0, g_1, g_2)
    gm2 = sp.symbols("g_m2")
    # Left cell [k-1, k] ends at k with slope (3*g0 - 4*gm1 + gm2)/2
    slope_left_arrival = (3 * g0 - 4 * gm1 + gm2) / 2
    # Right cell [k, k+1] starts at k with slope (-g2 + 4*g1 - 3*g0)/2
    slope_right_departure = (-g2 + 4 * g1 - 3 * g0) / 2
    slope_jump = sp.expand(slope_right_departure - slope_left_arrival)
    delta4 = gm2 - 4 * gm1 + 6 * g0 - 4 * g1 + g2
    assert sp.simplify(slope_jump + sp.Rational(1, 2) * delta4) == 0

    # Proof 4: Parabolic-arc equivalence
    # Q_right passes through (0, g0), (1, g1), (2, g2)
    q_right = sp.expand(
        g0 * (x - 1) * (x - 2) / 2 - g1 * x * (x - 2) + g2 * x * (x - 1) / 2
    )
    # Q_left passes through (-1, gm1), (0, g0), (1, g1)
    q_left = sp.expand(
        gm1 * x * (x - 1) / 2 - g0 * (x + 1) * (x - 1) + g1 * (x + 1) * x / 2
    )
    assert sp.simplify(sp.diff(q_right, x).subs(x, 0) - df_0) == 0
    assert sp.simplify(sp.diff(q_left, x).subs(x, 1) - df_1) == 0
    assert sp.simplify((1 - x) * q_right + x * q_left - poly_td) == 0

    # Proof 5: Impulse-response kernel W_TD(t) for g_0 = 1, all others 0
    t = sp.symbols("t")
    # t in [-2, -1]: node k=0 is g_2 relative to cell [-2, -1], x = t + 2
    w_seg_m2_m1 = sp.expand(w_2.subs(x, t + 2))
    # t in [-1, 0]: node k=0 is g_1 relative to cell [-1, 0], x = t + 1
    w_seg_m1_0 = sp.expand(w_1.subs(x, t + 1))
    # t in [0, 1]: node k=0 is g_0 relative to cell [0, 1], x = t
    w_seg_0_1 = sp.expand(w_0.subs(x, t))
    # t in [1, 2]: node k=0 is g_{-1} relative to cell [1, 2], x = t - 1
    w_seg_1_2 = sp.expand(w_m1.subs(x, t - 1))

    cusp_left = sp.diff(w_seg_m1_0, t).subs(t, 0)
    cusp_right = sp.diff(w_seg_0_1, t).subs(t, 0)

    return {
        "basis_kernels": {
            "w_m1": str(w_m1),
            "w_0": str(w_0),
            "w_1": str(w_1),
            "w_2": str(w_2),
        },
        "monomial_reproduction": subs_monomials,
        "slope_jump_identity": {
            "delta_f_prime": str(slope_jump),
            "equals_minus_half_delta4": True,
        },
        "parabolic_blend": {
            "q_right": str(q_right),
            "q_left": str(q_left),
            "blend_equals_transdatro": True,
        },
        "impulse_response_kernel": {
            "t_in_[-2,-1]": str(sp.factor(w_seg_m2_m1)),
            "t_in_[-1,0]": str(sp.factor(w_seg_m1_0)),
            "t_in_[0,1]": str(sp.factor(w_seg_0_1)),
            "t_in_[1,2]": str(sp.factor(w_seg_1_2)),
            "slope_at_0_minus": float(cusp_left),
            "slope_at_0_plus": float(cusp_right),
            "cusp_jump_at_0": float(cusp_right - cusp_left),
            "slope_at_1_minus": float(sp.diff(w_seg_0_1, t).subs(t, 1)),
            "slope_at_1_plus": float(sp.diff(w_seg_1_2, t).subs(t, 1)),
            "slope_at_2_minus": float(sp.diff(w_seg_1_2, t).subs(t, 2)),
        },
    }


def extract_grid_arrays(grid: Grid2D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 2D arrays (rows x cols) of dN, dE, and valid mask from Grid2D.

    :param grid: Initialized ``Grid2D`` instance.
    :returns: Tuple ``(dn, de, valid)`` of shape ``(53, 72)``.
    """
    r_cnt, c_cnt = grid.r_count, grid.c_count
    dn = np.array(grid.reader.shift_n_flat, dtype=np.float64).reshape(r_cnt, c_cnt)
    de = np.array(grid.reader.shift_e_flat, dtype=np.float64).reshape(r_cnt, c_cnt)
    valid = (np.abs(dn - grid.no_data) > 1e-6) & (np.abs(de - grid.no_data) > 1e-6)
    return dn, de, valid


def node_coords(grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    """Compute Stereo 70 Northing and Easting 1D coordinate axes for grid nodes.

    :param grid: Initialized ``Grid2D`` instance.
    :returns: Tuple ``(north_axis, east_axis)`` in meters.
    """
    n_axis = grid.n_min + np.arange(grid.r_count, dtype=np.float64) * grid.n_step
    e_axis = grid.e_min + np.arange(grid.c_count, dtype=np.float64) * grid.e_step
    return n_axis, e_axis


def transdatro_1d_eval(
    g_m1: float, g_0: float, g_1: float, g_2: float, x: np.ndarray
) -> np.ndarray:
    """Evaluate 1D TransDatRO cubic Hermite polynomial on x in [0, 1].

    :param g_m1: Node value at -1.
    :param g_0: Node value at 0.
    :param g_1: Node value at +1.
    :param g_2: Node value at +2.
    :param x: Normalized coordinates in ``[0, 1]``.
    :returns: Interpolated values at ``x``.
    """
    df0 = (-g_2 + 4.0 * g_1 - 3.0 * g_0) / 2.0
    df1 = (3.0 * g_1 - 4.0 * g_0 + g_m1) / 2.0
    h00 = 2.0 * x**3 - 3.0 * x**2 + 1.0
    h10 = x**3 - 2.0 * x**2 + x
    h01 = -2.0 * x**3 + 3.0 * x**2
    h11 = x**3 - x**2
    return h00 * g_0 + h10 * df0 + h01 * g_1 + h11 * df1


def catmull_rom_1d_eval(
    g_m1: float, g_0: float, g_1: float, g_2: float, x: np.ndarray
) -> np.ndarray:
    """Evaluate 1D Catmull-Rom cubic Hermite polynomial on x in [0, 1].

    :param g_m1: Node value at -1.
    :param g_0: Node value at 0.
    :param g_1: Node value at +1.
    :param g_2: Node value at +2.
    :param x: Normalized coordinates in ``[0, 1]``.
    :returns: Interpolated values at ``x``.
    """
    df0 = (g_1 - g_m1) / 2.0
    df1 = (g_2 - g_0) / 2.0
    h00 = 2.0 * x**3 - 3.0 * x**2 + 1.0
    h10 = x**3 - 2.0 * x**2 + x
    h01 = -2.0 * x**3 + 3.0 * x**2
    h11 = x**3 - x**2
    return h00 * g_0 + h10 * df0 + h01 * g_1 + h11 * df1


def build_worked_cell_example(
    grid: Grid2D, dn: np.ndarray, de: np.ndarray
) -> dict[str, Any]:
    """Compute exact 1D and 2D worked numerical dumps for onshore cell pair (23, 36)-(23, 37).

    :param grid: Initialized ``Grid2D`` instance.
    :param dn: 2D array of Northing shifts.
    :param de: 2D array of Easting shifts.
    :returns: Dictionary of exact stencil values, slopes, coefficients, and flat-cell stats.
    """
    n_axis, e_axis = node_coords(grid)
    r = 23
    c_wall = 37  # Shared East wall between left cell (23, 36) and right cell (23, 37)

    # 1D slice along row 23 (u = 0): nodes c = 35, 36, 37, 38, 39
    cols = [35, 36, 37, 38, 39]
    e_nodes = [float(e_axis[c]) for c in cols]
    dn_nodes = [float(dn[r, c]) for c in cols]
    de_nodes = [float(de[r, c]) for c in cols]

    # Left cell [36, 37]: stencil (35, 36, 37, 38)
    g_m1_L, g_0_L, g_1_L, g_2_L = dn_nodes[0], dn_nodes[1], dn_nodes[2], dn_nodes[3]
    df0_L = (-g_2_L + 4.0 * g_1_L - 3.0 * g_0_L) / 2.0
    df1_L = (3.0 * g_1_L - 4.0 * g_0_L + g_m1_L) / 2.0

    # Right cell [37, 38]: stencil (36, 37, 38, 39)
    g_m1_R, g_0_R, g_1_R, g_2_R = dn_nodes[1], dn_nodes[2], dn_nodes[3], dn_nodes[4]
    df0_R = (-g_2_R + 4.0 * g_1_R - 3.0 * g_0_R) / 2.0
    df1_R = (3.0 * g_1_R - 4.0 * g_0_R + g_m1_R) / 2.0

    delta4_dn = (
        dn_nodes[0]
        - 4.0 * dn_nodes[1]
        + 6.0 * dn_nodes[2]
        - 4.0 * dn_nodes[3]
        + dn_nodes[4]
    )
    jump_dn = df0_R - df1_L

    # Flat-cell bowing example: row 45, col 35..36 (dE)
    r_flat = 45
    flat_cols = [34, 35, 36, 37]
    flat_de = [float(de[r_flat, c]) for c in flat_cols]
    x_dense = np.linspace(0.0, 1.0, 501)
    y_flat_td = transdatro_1d_eval(*flat_de, x_dense)
    y_flat_lin = flat_de[1] + (flat_de[2] - flat_de[1]) * x_dense
    bow_mm = float(np.max(np.abs(y_flat_td - y_flat_lin)) * 1000.0)

    return {
        "onshore_wall_example": {
            "row": r,
            "shared_wall_col": c_wall,
            "northing_m": float(n_axis[r]),
            "easting_wall_m": float(e_axis[c_wall]),
            "cols": cols,
            "easting_nodes_m": e_nodes,
            "dn_nodes_m": dn_nodes,
            "de_nodes_m": de_nodes,
            "left_cell_36_37": {
                "df_x0_m_per_step": df0_L,
                "df_x1_arrival_m_per_step": df1_L,
            },
            "right_cell_37_38": {
                "df_x0_departure_m_per_step": df0_R,
                "df_x1_m_per_step": df1_R,
            },
            "delta4_dn_m": delta4_dn,
            "slope_jump_dn_m_per_step": jump_dn,
            "slope_jump_dn_ppm": jump_dn * PPM_FACTOR,
        },
        "flat_cell_bowing_example": {
            "row": r_flat,
            "cols": flat_cols,
            "northing_m": float(n_axis[r_flat]),
            "easting_nodes_m": [float(e_axis[c]) for c in flat_cols],
            "de_nodes_m": flat_de,
            "cell_node_diff_mm": (flat_de[2] - flat_de[1]) * 1000.0,
            "max_interior_bow_vs_linear_mm": bow_mm,
        },
    }


def _summarize_jumps(
    jumps_dn: np.ndarray, jumps_de: np.ndarray
) -> dict[str, Any]:
    """Summarize 1D slope jumps (dN, dE, and 2D Euclidean norm).

    :param jumps_dn: Array of signed Northing-shift slope jumps (m/step).
    :param jumps_de: Array of signed Easting-shift slope jumps (m/step).
    :returns: Summary statistics dictionary.
    """
    abs_dn = np.abs(jumps_dn)
    abs_de = np.abs(jumps_de)
    norm_2d = np.hypot(jumps_dn, jumps_de)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean_m_per_step": float(np.mean(arr)),
            "median_m_per_step": float(np.median(arr)),
            "p95_m_per_step": float(np.percentile(arr, 95)),
            "p99_m_per_step": float(np.percentile(arr, 99)),
            "max_m_per_step": float(np.max(arr)),
            "mean_ppm": float(np.mean(arr) * PPM_FACTOR),
            "p95_ppm": float(np.percentile(arr, 95) * PPM_FACTOR),
            "max_ppm": float(np.max(arr) * PPM_FACTOR),
        }

    return {
        "count": len(norm_2d),
        "dn": _stats(abs_dn),
        "de": _stats(abs_de),
        "norm_2d": _stats(norm_2d),
    }


def run_national_audit(
    grid: Grid2D,
    trans_ro: TransRO,
    dn: np.ndarray,
    de: np.ndarray,
    valid: np.ndarray,
    border_geom: shapely.Geometry,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit East/North wall continuity across all valid and onshore walls plus round-trip.

    :param grid: Initialized ``Grid2D`` instance.
    :param trans_ro: Initialized ``TransRO`` instance.
    :param dn: 2D array of Northing shifts.
    :param de: 2D array of Easting shifts.
    :param valid: Boolean mask of valid nodes.
    :param border_geom: Prepared Romania border polygon in Stereo 70.
    :returns: Tuple ``(audit_json, spatial_arrays_for_plotting)``.
    """
    n_axis, e_axis = node_coords(grid)

    # 1. East-wall jumps across wall (r, c) requiring cols c-2..c+2 valid
    east_records: list[dict[str, Any]] = []
    east_map = np.full(dn.shape, np.nan, dtype=np.float64)
    for r in range(grid.r_count):
        for c in range(2, grid.c_count - 2):
            if np.all(valid[r, c - 2 : c + 3]):
                d4_n = (
                    dn[r, c - 2]
                    - 4.0 * dn[r, c - 1]
                    + 6.0 * dn[r, c]
                    - 4.0 * dn[r, c + 1]
                    + dn[r, c + 2]
                )
                d4_e = (
                    de[r, c - 2]
                    - 4.0 * de[r, c - 1]
                    + 6.0 * de[r, c]
                    - 4.0 * de[r, c + 1]
                    + de[r, c + 2]
                )
                d2_n = dn[r, c - 1] - 2.0 * dn[r, c] + dn[r, c + 1]
                d2_e = de[r, c - 1] - 2.0 * de[r, c] + de[r, c + 1]
                j_n = -0.5 * d4_n
                j_e = -0.5 * d4_e
                inside = bool(shapely.contains_xy(border_geom, e_axis[c], n_axis[r]))
                east_map[r, c] = float(np.hypot(j_n, j_e) * PPM_FACTOR)
                east_records.append(
                    {
                        "row": r,
                        "col": c,
                        "n_m": float(n_axis[r]),
                        "e_m": float(e_axis[c]),
                        "inside": inside,
                        "td_jn": float(j_n),
                        "td_je": float(j_e),
                        "lin_jn": float(d2_n),
                        "lin_je": float(d2_e),
                    }
                )

    # 2. North-wall jumps across wall (r, c) requiring rows r-2..r+2 valid
    north_records: list[dict[str, Any]] = []
    north_map = np.full(dn.shape, np.nan, dtype=np.float64)
    for r in range(2, grid.r_count - 2):
        for c in range(grid.c_count):
            if np.all(valid[r - 2 : r + 3, c]):
                d4_n = (
                    dn[r - 2, c]
                    - 4.0 * dn[r - 1, c]
                    + 6.0 * dn[r, c]
                    - 4.0 * dn[r + 1, c]
                    + dn[r + 2, c]
                )
                d4_e = (
                    de[r - 2, c]
                    - 4.0 * de[r - 1, c]
                    + 6.0 * de[r, c]
                    - 4.0 * de[r + 1, c]
                    + de[r + 2, c]
                )
                d2_n = dn[r - 1, c] - 2.0 * dn[r, c] + dn[r + 1, c]
                d2_e = de[r - 1, c] - 2.0 * de[r, c] + de[r + 1, c]
                j_n = -0.5 * d4_n
                j_e = -0.5 * d4_e
                inside = bool(shapely.contains_xy(border_geom, e_axis[c], n_axis[r]))
                north_map[r, c] = float(np.hypot(j_n, j_e) * PPM_FACTOR)
                north_records.append(
                    {
                        "row": r,
                        "col": c,
                        "n_m": float(n_axis[r]),
                        "e_m": float(e_axis[c]),
                        "inside": inside,
                        "td_jn": float(j_n),
                        "td_je": float(j_e),
                        "lin_jn": float(d2_n),
                        "lin_je": float(d2_e),
                    }
                )

    def _pack_wall_suite(records: list[dict[str, Any]]) -> dict[str, Any]:
        td_jn = np.array([x["td_jn"] for x in records])
        td_je = np.array([x["td_je"] for x in records])
        lin_jn = np.array([x["lin_jn"] for x in records])
        lin_je = np.array([x["lin_je"] for x in records])

        idx_max_2d = int(np.argmax(np.hypot(td_jn, td_je)))
        idx_max_dn = int(np.argmax(np.abs(td_jn)))
        idx_max_de = int(np.argmax(np.abs(td_je)))

        return {
            "transdatro": _summarize_jumps(td_jn, td_je),
            "bilinear": _summarize_jumps(lin_jn, lin_je),
            "max_locations": {
                "norm_2d": {
                    **records[idx_max_2d],
                    "jump_2d_ppm": float(
                        np.hypot(td_jn[idx_max_2d], td_je[idx_max_2d]) * PPM_FACTOR
                    ),
                },
                "dn": {
                    **records[idx_max_dn],
                    "jump_dn_ppm": float(abs(td_jn[idx_max_dn]) * PPM_FACTOR),
                },
                "de": {
                    **records[idx_max_de],
                    "jump_de_ppm": float(abs(td_je[idx_max_de]) * PPM_FACTOR),
                },
            },
        }

    onshore_east = [x for x in east_records if x["inside"]]
    onshore_north = [x for x in north_records if x["inside"]]

    # 3. Round-trip closure across onshore dense sample (~4 km spacing -> ~13,600 pts)
    n_grid_rt = np.arange(grid.n_min + 22000.0, grid.n_max - 22000.0, 4150.0)
    e_grid_rt = np.arange(grid.e_min + 22000.0, grid.e_max - 22000.0, 4150.0)
    nn_rt, ee_rt = np.meshgrid(n_grid_rt, e_grid_rt, indexing="ij")
    n_flat_rt = nn_rt.ravel()
    e_flat_rt = ee_rt.ravel()
    in_mask = shapely.contains_xy(border_geom, e_flat_rt, n_flat_rt)
    n_pts = [
        float(nv)
        for nv, ev, keep in zip(n_flat_rt, e_flat_rt, in_mask)
        if keep and grid.covered_by_grid(float(nv), float(ev))
    ]
    e_pts = [
        float(ev)
        for nv, ev, keep in zip(n_flat_rt, e_flat_rt, in_mask)
        if keep and grid.covered_by_grid(float(nv), float(ev))
    ]

    lat_rt, lon_rt = trans_ro.st70_to_etrs89(n_pts, e_pts)
    n_back, e_back = trans_ro.etrs89_to_st70(lat_rt, lon_rt)
    rt_err_mm = (
        np.hypot(np.array(n_back) - np.array(n_pts), np.array(e_back) - np.array(e_pts))
        * 1000.0
    )

    audit = {
        "grid_metadata": {
            "r_count": grid.r_count,
            "c_count": grid.c_count,
            "step_m": grid.n_step,
            "valid_nodes": int(np.sum(valid)),
            "nodata_nodes": int(np.sum(~valid)),
            "dn_min_m": float(np.min(dn[valid])),
            "dn_max_m": float(np.max(dn[valid])),
            "de_min_m": float(np.min(de[valid])),
            "de_max_m": float(np.max(de[valid])),
        },
        "east_walls_all_valid": _pack_wall_suite(east_records),
        "east_walls_onshore": _pack_wall_suite(onshore_east),
        "north_walls_all_valid": _pack_wall_suite(north_records),
        "north_walls_onshore": _pack_wall_suite(onshore_north),
        "round_trip_closure_onshore": {
            "n_points": len(rt_err_mm),
            "mean_mm": float(np.mean(rt_err_mm)),
            "median_mm": float(np.median(rt_err_mm)),
            "p95_mm": float(np.percentile(rt_err_mm, 95)),
            "p99_mm": float(np.percentile(rt_err_mm, 99)),
            "max_mm": float(np.max(rt_err_mm)),
        },
    }
    plot_arrays = {
        "east_map_ppm": east_map,
        "north_map_ppm": north_map,
        "rt_err_mm": rt_err_mm,
        "east_records": onshore_east,
        "north_records": onshore_north,
    }
    return audit, plot_arrays


def _eval_1d_schemes_on_row(
    vals: np.ndarray, valid_row: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute wall slope jumps (m/step) and cell midpoints for 6 schemes on one 1D row.

    :param vals: 1D array of grid node shift values along a row or column.
    :param valid_row: Boolean validity mask for ``vals``.
    :returns: Mapping from scheme name to ``(wall_jumps, cell_midpoints)``.
    """
    n = len(vals)
    jumps: dict[str, list[float]] = {
        "TransDatRO": [],
        "Bilinear": [],
        "Catmull-Rom": [],
        "PCHIP": [],
        "Akima": [],
        "Natural Spline": [],
    }
    mids: dict[str, np.ndarray] = {
        k: np.full(n - 1, np.nan, dtype=np.float64) for k in jumps
    }

    # Find contiguous valid runs of length >= 5
    idx = 0
    while idx < n:
        if not valid_row[idx]:
            idx += 1
            continue
        end = idx
        while end < n and valid_row[end]:
            end += 1
        if end - idx >= 5:
            seg = vals[idx:end]
            xs = np.arange(len(seg), dtype=np.float64)
            pchip_fn = PchipInterpolator(xs, seg)
            akima_fn = Akima1DInterpolator(xs, seg)
            nat_fn = CubicSpline(xs, seg, bc_type="natural")

            # Midpoints inside run
            mid_xs = xs[:-1] + 0.5
            mids["Bilinear"][idx : end - 1] = 0.5 * (seg[:-1] + seg[1:])
            mids["PCHIP"][idx : end - 1] = pchip_fn(mid_xs)
            mids["Akima"][idx : end - 1] = akima_fn(mid_xs)
            mids["Natural Spline"][idx : end - 1] = nat_fn(mid_xs)

            for k in range(1, len(seg) - 2):
                mids["TransDatRO"][idx + k] = float(
                    transdatro_1d_eval(
                        seg[k - 1], seg[k], seg[k + 1], seg[k + 2], np.array([0.5])
                    )[0]
                )
                mids["Catmull-Rom"][idx + k] = float(
                    catmull_rom_1d_eval(
                        seg[k - 1], seg[k], seg[k + 1], seg[k + 2], np.array([0.5])
                    )[0]
                )

            # Interior walls k in [2, len(seg)-3]
            for k in range(2, len(seg) - 2):
                d4 = (
                    seg[k - 2]
                    - 4.0 * seg[k - 1]
                    + 6.0 * seg[k]
                    - 4.0 * seg[k + 1]
                    + seg[k + 2]
                )
                d2 = seg[k - 1] - 2.0 * seg[k] + seg[k + 1]
                jumps["TransDatRO"].append(-0.5 * d4)
                jumps["Bilinear"].append(d2)
                jumps["Catmull-Rom"].append(0.0)
                jumps["PCHIP"].append(0.0)
                jumps["Akima"].append(0.0)
                jumps["Natural Spline"].append(0.0)
        idx = end

    return {
        k: (np.array(jumps[k], dtype=np.float64), mids[k]) for k in jumps
    }


def run_scheme_comparison(
    grid: Grid2D,
    dn: np.ndarray,
    de: np.ndarray,
    valid: np.ndarray,
    border_geom: shapely.Geometry,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare 6 interpolation schemes on onshore 11 km grid slices and midpoints.

    :param grid: Initialized ``Grid2D`` instance.
    :param dn: 2D array of Northing shifts.
    :param de: 2D array of Easting shifts.
    :param valid: Boolean mask of valid nodes.
    :param border_geom: Prepared Romania border polygon in Stereo 70.
    :returns: Tuple ``(summary_rows, midpoint_arrays)`` for CSV export and plotting.
    """
    n_axis, e_axis = node_coords(grid)
    schemes = [
        "TransDatRO",
        "Bilinear",
        "Catmull-Rom",
        "PCHIP",
        "Akima",
        "Natural Spline",
    ]
    continuity = {
        "TransDatRO": "C0 (slope breaks)",
        "Bilinear": "C0 (slope breaks)",
        "Catmull-Rom": "C1",
        "PCHIP": "C1",
        "Akima": "C1",
        "Natural Spline": "C2",
    }
    cubic_err_max = {
        "TransDatRO": 0.19245,  # max |-2x(x-1)(2x-1)| = 2/(3*sqrt(3))/2 = 1/(3*sqrt(3)) = 0.19245
        "Bilinear": 0.38490,
        "Catmull-Rom": 0.096225,
        "PCHIP": 0.125,
        "Akima": 0.096225,
        "Natural Spline": 0.0,  # depends on boundary
    }

    # Evaluate 2D East-wall jumps for onshore walls and 1D midpoint diffs along rows
    east_jumps_2d: dict[str, list[float]] = {k: [] for k in schemes}
    north_jumps_2d: dict[str, list[float]] = {k: [] for k in schemes}
    mid_diff_mm: dict[str, list[float]] = {k: [] for k in schemes}
    mid_coords: list[tuple[float, float]] = []
    mid_cr_vs_td_mm: list[float] = []

    for r in range(grid.r_count):
        # Onshore interior max discrepancy over 21 sub-cell points x in [0, 1]
        # (Note: TransDatRO and Catmull-Rom are algebraically identical at x = 0.5,
        # peaking instead near x = 0.2113 and x = 0.7887.)
        x_sub = np.linspace(0.0, 1.0, 21)
        for c in range(1, grid.c_count - 2):
            if np.all(valid[r, c - 1 : c + 3]):
                e_mid = 0.5 * (e_axis[c] + e_axis[c + 1])
                if shapely.contains_xy(border_geom, e_mid, n_axis[r]):
                    # Ensure contiguous valid run for splines
                    gn = dn[r, c - 1 : c + 3]
                    ge = de[r, c - 1 : c + 3]
                    td_n_sub = transdatro_1d_eval(gn[0], gn[1], gn[2], gn[3], x_sub)
                    td_e_sub = transdatro_1d_eval(ge[0], ge[1], ge[2], ge[3], x_sub)

                    # Local 4-node evaluations
                    cr_n_sub = catmull_rom_1d_eval(gn[0], gn[1], gn[2], gn[3], x_sub)
                    cr_e_sub = catmull_rom_1d_eval(ge[0], ge[1], ge[2], ge[3], x_sub)
                    lin_n_sub = gn[1] + (gn[2] - gn[1]) * x_sub
                    lin_e_sub = ge[1] + (ge[2] - ge[1]) * x_sub

                    # Full-row spline evaluations on [1, 2] local coords
                    xs_loc = np.arange(4, dtype=np.float64)
                    pchip_n_sub = PchipInterpolator(xs_loc, gn)(1.0 + x_sub)
                    pchip_e_sub = PchipInterpolator(xs_loc, ge)(1.0 + x_sub)
                    akima_n_sub = Akima1DInterpolator(xs_loc, gn)(1.0 + x_sub)
                    akima_e_sub = Akima1DInterpolator(xs_loc, ge)(1.0 + x_sub)
                    nat_n_sub = CubicSpline(xs_loc, gn, bc_type="natural")(1.0 + x_sub)
                    nat_e_sub = CubicSpline(xs_loc, ge, bc_type="natural")(1.0 + x_sub)

                    sub_pairs = {
                        "TransDatRO": (td_n_sub, td_e_sub),
                        "Bilinear": (lin_n_sub, lin_e_sub),
                        "Catmull-Rom": (cr_n_sub, cr_e_sub),
                        "PCHIP": (pchip_n_sub, pchip_e_sub),
                        "Akima": (akima_n_sub, akima_e_sub),
                        "Natural Spline": (nat_n_sub, nat_e_sub),
                    }
                    for s in schemes:
                        sn, se = sub_pairs[s]
                        diff = float(np.max(np.hypot(sn - td_n_sub, se - td_e_sub)) * 1000.0)
                        mid_diff_mm[s].append(diff)
                        if s == "Catmull-Rom":
                            mid_coords.append((float(e_mid), float(n_axis[r])))
                            mid_cr_vs_td_mm.append(diff)

        # Onshore East-wall jumps
        for c in range(2, grid.c_count - 2):
            if np.all(valid[r, c - 2 : c + 3]) and shapely.contains_xy(
                border_geom, e_axis[c], n_axis[r]
            ):
                d4_n = (
                    dn[r, c - 2]
                    - 4.0 * dn[r, c - 1]
                    + 6.0 * dn[r, c]
                    - 4.0 * dn[r, c + 1]
                    + dn[r, c + 2]
                )
                d4_e = (
                    de[r, c - 2]
                    - 4.0 * de[r, c - 1]
                    + 6.0 * de[r, c]
                    - 4.0 * de[r, c + 1]
                    + de[r, c + 2]
                )
                d2_n = dn[r, c - 1] - 2.0 * dn[r, c] + dn[r, c + 1]
                d2_e = de[r, c - 1] - 2.0 * de[r, c] + de[r, c + 1]
                east_jumps_2d["TransDatRO"].append(
                    float(np.hypot(-0.5 * d4_n, -0.5 * d4_e) * PPM_FACTOR)
                )
                east_jumps_2d["Bilinear"].append(
                    float(np.hypot(d2_n, d2_e) * PPM_FACTOR)
                )
                for s in ("Catmull-Rom", "PCHIP", "Akima", "Natural Spline"):
                    east_jumps_2d[s].append(0.0)

    # Onshore North-wall jumps
    for r in range(2, grid.r_count - 2):
        for c in range(grid.c_count):
            if np.all(valid[r - 2 : r + 3, c]) and shapely.contains_xy(
                border_geom, e_axis[c], n_axis[r]
            ):
                d4_n = (
                    dn[r - 2, c]
                    - 4.0 * dn[r - 1, c]
                    + 6.0 * dn[r, c]
                    - 4.0 * dn[r + 1, c]
                    + dn[r + 2, c]
                )
                d4_e = (
                    de[r - 2, c]
                    - 4.0 * de[r - 1, c]
                    + 6.0 * de[r, c]
                    - 4.0 * de[r + 1, c]
                    + de[r + 2, c]
                )
                d2_n = dn[r - 1, c] - 2.0 * dn[r, c] + dn[r + 1, c]
                d2_e = de[r - 1, c] - 2.0 * de[r, c] + de[r + 1, c]
                north_jumps_2d["TransDatRO"].append(
                    float(np.hypot(-0.5 * d4_n, -0.5 * d4_e) * PPM_FACTOR)
                )
                north_jumps_2d["Bilinear"].append(
                    float(np.hypot(d2_n, d2_e) * PPM_FACTOR)
                )
                for s in ("Catmull-Rom", "PCHIP", "Akima", "Natural Spline"):
                    north_jumps_2d[s].append(0.0)

    rows: list[dict[str, Any]] = []
    for s in schemes:
        ej = np.array(east_jumps_2d[s])
        nj = np.array(north_jumps_2d[s])
        md = np.array(mid_diff_mm[s])
        rows.append(
            {
                "scheme": s,
                "continuity": continuity[s],
                "cubic_x3_max_err_norm": cubic_err_max[s],
                "onshore_east_mean_ppm": round(float(np.mean(ej)), 2),
                "onshore_east_p95_ppm": round(float(np.percentile(ej, 95)), 2),
                "onshore_east_max_ppm": round(float(np.max(ej)), 2),
                "onshore_north_mean_ppm": round(float(np.mean(nj)), 2),
                "onshore_north_p95_ppm": round(float(np.percentile(nj, 95)), 2),
                "onshore_north_max_ppm": round(float(np.max(nj)), 2),
                "interior_max_diff_vs_td_rms_mm": round(
                    float(np.sqrt(np.mean(md**2))), 2
                ),
                "interior_max_diff_vs_td_max_mm": round(float(np.max(md)), 2),
            }
        )

    extra = {
        "east_jumps_2d": east_jumps_2d,
        "north_jumps_2d": north_jumps_2d,
        "mid_diff_mm": mid_diff_mm,
        "mid_coords": np.array(mid_coords),
        "mid_cr_vs_td_mm": np.array(mid_cr_vs_td_mm),
    }
    return rows, extra


def plot_fig1_stencil_and_kernel() -> None:
    """Generate Fig 1: 16-node stencil layout and 1D impulse-response kernel."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel A: 4x4 Stencil geometry
    for ii in range(-1, 3):
        for jj in range(-1, 3):
            in_target = ii in (0, 1) and jj in (0, 1)
            color = "#1f77b4" if in_target else "#7f7f7f"
            size = 95 if in_target else 55
            ax1.scatter(jj, ii, s=size, color=color, zorder=4)
            idx = (ii + 1) * 4 + (jj + 1)
            ax1.text(
                jj + 0.08,
                ii + 0.09,
                f"g{idx}",
                fontsize=8.5,
                color=color,
                fontweight="bold" if in_target else "normal",
            )

    # Target cell [0, 1] x [0, 1]
    rect = plt.Rectangle(
        (0, 0), 1, 1, facecolor="#1f77b4", alpha=0.14, edgecolor="#1f77b4", lw=2.0
    )
    ax1.add_patch(rect)
    ax1.axvline(1.0, color="#d62728", ls="--", lw=1.8, label="Shared East wall (x=1)")

    # Arrows showing 3-node one-sided derivative stencils at x=0 and x=1
    ax1.annotate(
        "df_e at x=0 uses\nnodes (0, 1, 2)\n[right-skewed]",
        xy=(0.0, 0.0),
        xytext=(-0.85, -0.65),
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff8e1", "ec": "#ff9800"},
        arrowprops={"arrowstyle": "->", "color": "#ff9800", "lw": 1.4},
    )
    ax1.annotate(
        "df_e at x=1 uses\nnodes (-1, 0, 1)\n[left-skewed]",
        xy=(1.0, 0.0),
        xytext=(1.15, -0.65),
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fce4ec", "ec": "#d62728"},
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.4},
    )

    ax1.set_xlim(-1.35, 2.55)
    ax1.set_ylim(-1.35, 2.65)
    ax1.set_xticks([-1, 0, 1, 2])
    ax1.set_yticks([-1, 0, 1, 2])
    ax1.set_xticklabels(["j-1", "j (x=0)", "j+1 (x=1)", "j+2"])
    ax1.set_yticklabels(["i-1", "i (u=0)", "i+1 (u=1)", "i+2"])
    ax1.grid(True, alpha=0.25)
    ax1.set_xlabel("Easting index (v = e_unity)")
    ax1.set_ylabel("Northing index (u = n_unity)")
    ax1.set_title("A. 16-Node Stencil (Grid.BiInterp Indexing)")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Impulse response kernel W(t)
    t = np.linspace(-2.15, 2.15, 1000)

    def _w_td(tv: np.ndarray) -> np.ndarray:
        out = np.zeros_like(tv)
        m1 = (tv >= -2.0) & (tv < -1.0)
        x1 = tv[m1] + 2.0
        out[m1] = 0.5 * x1**2 * (x1 - 1.0)
        m2 = (tv >= -1.0) & (tv < 0.0)
        x2 = tv[m2] + 1.0
        out[m2] = 0.5 * x2 * (3.0 * x2**2 - 5.0 * x2 + 4.0)
        m3 = (tv >= 0.0) & (tv < 1.0)
        x3 = tv[m3]
        out[m3] = -0.5 * (x3 - 1.0) * (3.0 * x3**2 - x3 + 2.0)
        m4 = (tv >= 1.0) & (tv <= 2.0)
        x4 = tv[m4] - 1.0
        out[m4] = -0.5 * x4 * (x4 - 1.0) ** 2
        return out

    def _w_cr(tv: np.ndarray) -> np.ndarray:
        at = np.abs(tv)
        out = np.zeros_like(tv)
        m1 = at < 1.0
        out[m1] = 1.5 * at[m1] ** 3 - 2.5 * at[m1] ** 2 + 1.0
        m2 = (at >= 1.0) & (at < 2.0)
        out[m2] = -0.5 * at[m2] ** 3 + 2.5 * at[m2] ** 2 - 4.0 * at[m2] + 2.0
        return out

    def _w_lin(tv: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, 1.0 - np.abs(tv))

    ax2.plot(t, _w_td(t), color="#d62728", lw=2.3, label="TransDatRO kernel W_TD(t)")
    ax2.plot(
        t, _w_cr(t), color="#1f77b4", lw=1.9, ls="--", label="Catmull-Rom kernel W_CR(t)"
    )
    ax2.plot(
        t, _w_lin(t), color="#2ca02c", lw=1.5, ls=":", label="Bilinear hat W_Lin(t)"
    )
    ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.annotate(
        "Sharp V-cusp at t=0\n(slope +1.5 -> -1.5, jump -3.0)",
        xy=(0.0, 1.0),
        xytext=(0.35, 0.92),
        fontsize=8.2,
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
    )
    ax2.annotate(
        "Kink at t=1\n(+1.0 -> -0.5)",
        xy=(1.0, 0.0),
        xytext=(1.08, 0.25),
        fontsize=8.0,
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
    )
    ax2.set_xlim(-2.15, 2.15)
    ax2.set_ylim(-0.15, 1.15)
    ax2.grid(True, alpha=0.25)
    ax2.set_xlabel("Normalized grid offset t = (E - E_0) / h")
    ax2.set_ylabel("Node influence weight W(t)")
    ax2.set_title("B. 1D Impulse-Response Basis Kernel Comparison")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_stencil_and_kernel.png", dpi=300)
    plt.close(fig)


def plot_fig2_parabolic_tangent_geometry(
    grid: Grid2D, dn: np.ndarray, worked: dict[str, Any]
) -> None:
    """Generate Fig 2: Flagship parabolic helper-arc & tangent diagram on onshore wall."""
    ex = worked["onshore_wall_example"]
    e_axis = np.array(ex["easting_nodes_m"]) / 1000.0  # km
    g_vals = np.array(ex["dn_nodes_m"])  # cols [35, 36, 37, 38, 39]

    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=300)

    # Left cell [col 36, col 37] -> normalized x in [0, 1]
    x_seg = np.linspace(0.0, 1.0, 200)
    e_left = e_axis[1] + x_seg * 11.0
    y_td_left = transdatro_1d_eval(g_vals[0], g_vals[1], g_vals[2], g_vals[3], x_seg)
    y_cr_left = catmull_rom_1d_eval(g_vals[0], g_vals[1], g_vals[2], g_vals[3], x_seg)

    # Right cell [col 37, col 38] -> normalized x in [0, 1]
    e_right = e_axis[2] + x_seg * 11.0
    y_td_right = transdatro_1d_eval(g_vals[1], g_vals[2], g_vals[3], g_vals[4], x_seg)
    y_cr_right = catmull_rom_1d_eval(g_vals[1], g_vals[2], g_vals[3], g_vals[4], x_seg)

    # Helper Parabola Q_L through cols (35, 36, 37) evaluated on [35, 37.6]
    t_ql = np.linspace(-1.0, 1.35, 250)  # relative to col 36
    e_ql = e_axis[1] + t_ql * 11.0
    y_ql = (
        g_vals[0] * t_ql * (t_ql - 1.0) / 2.0
        - g_vals[1] * (t_ql + 1.0) * (t_ql - 1.0)
        + g_vals[2] * (t_ql + 1.0) * t_ql / 2.0
    )

    # Helper Parabola Q_R through cols (37, 38, 39) evaluated on [36.6, 39]
    t_qr = np.linspace(-0.35, 2.0, 250)  # relative to col 37
    e_qr = e_axis[2] + t_qr * 11.0
    y_qr = (
        g_vals[2] * (t_qr - 1.0) * (t_qr - 2.0) / 2.0
        - g_vals[3] * t_qr * (t_qr - 2.0)
        + g_vals[4] * t_qr * (t_qr - 1.0) / 2.0
    )

    # Plot helper parabolas
    ax.plot(
        e_ql,
        y_ql,
        color="#ff7f0e",
        ls="--",
        lw=1.7,
        alpha=0.9,
        label="Left-cell arrival parabola Q_L through nodes (35, 36, 37)",
    )
    ax.plot(
        e_qr,
        y_qr,
        color="#9467bd",
        ls="--",
        lw=1.7,
        alpha=0.9,
        label="Right-cell departure parabola Q_R through nodes (37, 38, 39)",
    )

    # Plot Catmull-Rom smooth reference
    ax.plot(
        np.concatenate([e_left, e_right]),
        np.concatenate([y_cr_left, y_cr_right]),
        color="#1f77b4",
        ls=":",
        lw=2.1,
        label="Centered Catmull-Rom (C1 continuous tangent at shared wall)",
    )

    # Plot TransDatRO curve
    ax.plot(
        np.concatenate([e_left, e_right]),
        np.concatenate([y_td_left, y_td_right]),
        color="#d62728",
        lw=2.6,
        label="TransDatRO bicubic slice (dN along N = 466.635 km)",
    )

    # Tangent lines at the shared wall E = 516.783 km (col 37)
    e_wall = e_axis[2]
    y_wall = g_vals[2]
    slope_L = ex["left_cell_36_37"]["df_x1_arrival_m_per_step"] / 11.0  # m/km
    slope_R = ex["right_cell_37_38"]["df_x0_departure_m_per_step"] / 11.0  # m/km
    span = np.array([-4.5, 4.5])
    ax.plot(
        e_wall + span,
        y_wall + slope_L * span,
        color="#ff7f0e",
        lw=1.8,
        label=f"Arrival tangent at wall: {slope_L*1000:.1f} ppm",
    )
    ax.plot(
        e_wall + span,
        y_wall + slope_R * span,
        color="#9467bd",
        lw=1.8,
        label=f"Departure tangent at wall: {slope_R*1000:.1f} ppm",
    )

    # Grid nodes and shared wall
    ax.scatter(e_axis, g_vals, color="black", s=65, zorder=6)
    for idx_c, (ev, gv, col_id) in enumerate(zip(e_axis, g_vals, ex["cols"])):
        offset_y = 0.045 if idx_c != 2 else -0.075
        ax.text(
            ev,
            gv + offset_y,
            f"col {col_id}\n{gv:.3f} m",
            ha="center",
            fontsize=8.2,
            fontweight="bold" if col_id == 37 else "normal",
        )
    ax.axvline(e_wall, color="#444444", ls="-.", lw=1.2, alpha=0.7)

    # Inset zoom around shared wall col 37 in lower right (clear of nodes)
    axins = ax.inset_axes([0.56, 0.09, 0.39, 0.35])
    m_l = (e_left >= e_wall - 3.0) & (e_left <= e_wall)
    m_r = (e_right >= e_wall) & (e_right <= e_wall + 3.0)
    axins.plot(e_left[m_l], y_td_left[m_l], color="#d62728", lw=2.4)
    axins.plot(e_right[m_r], y_td_right[m_r], color="#d62728", lw=2.4)
    axins.plot(e_left[m_l], y_cr_left[m_l], color="#1f77b4", ls=":", lw=2.0)
    axins.plot(e_right[m_r], y_cr_right[m_r], color="#1f77b4", ls=":", lw=2.0)
    span_z = np.array([-2.5, 2.5])
    axins.plot(e_wall + span_z, y_wall + slope_L * span_z, color="#ff7f0e", lw=1.4)
    axins.plot(e_wall + span_z, y_wall + slope_R * span_z, color="#9467bd", lw=1.4)
    axins.scatter([e_wall], [y_wall], color="black", s=45, zorder=6)
    axins.axvline(e_wall, color="#444444", ls="-.", lw=1.0)
    axins.set_title(
        f"Zoom at shared wall (kink = {ex['slope_jump_dn_ppm']:.1f} ppm)",
        fontsize=8.3,
    )
    axins.grid(True, alpha=0.25)
    axins.tick_params(labelsize=7.5)

    ax.set_ylim(-0.88, 0.48)
    ax.set_xlabel("Stereo 70 Easting (km) along Northing = 466.635 km (row 23, onshore)")
    ax.set_ylabel("Grid shift dN (m)")
    ax.set_title(
        "Onshore Parabolic-Arc Tangents Driving the Slope Break at Shared Wall (row 23, col 37)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_parabolic_tangent_geometry.png", dpi=300)
    plt.close(fig)


def plot_fig2b_intuitive_arcs_and_tangents(dn: np.ndarray) -> None:
    """Generate Fig 2b: Single-view intuitive diagram with parabolic arcs & tangents."""
    r = 23
    cols = [34, 35, 36, 37, 38, 39]
    g = dn[r, cols]  # Node indices 0, 1, 2, 3, 4, 5

    fig, ax = plt.subplots(figsize=(12.6, 6.8), dpi=300)

    x_seg = np.linspace(0.0, 1.0, 200)
    # Piecewise TransDatRO and smooth C1 curves on cells [1,2], [2,3], [3,4]
    xs_all = np.concatenate([1.0 + x_seg, 2.0 + x_seg, 3.0 + x_seg])
    y_td_all = np.concatenate(
        [
            transdatro_1d_eval(g[0], g[1], g[2], g[3], x_seg),
            transdatro_1d_eval(g[1], g[2], g[3], g[4], x_seg),
            transdatro_1d_eval(g[2], g[3], g[4], g[5], x_seg),
        ]
    )
    y_cr_all = np.concatenate(
        [
            catmull_rom_1d_eval(g[0], g[1], g[2], g[3], x_seg),
            catmull_rom_1d_eval(g[1], g[2], g[3], g[4], x_seg),
            catmull_rom_1d_eval(g[2], g[3], g[4], g[5], x_seg),
        ]
    )

    def _parabola(xm1: float, y0: float, y1: float, y2: float, t: np.ndarray) -> np.ndarray:
        """Evaluate parabola through (xm1, y0), (xm1+1, y1), (xm1+2, y2)."""
        u = t - xm1  # u in [0, 2]
        return (
            y0 * (u - 1.0) * (u - 2.0) / 2.0
            - y1 * u * (u - 2.0)
            + y2 * u * (u - 1.0) / 2.0
        )

    # Shaded target cell [Node 2, Node 3]
    ax.axvspan(2.0, 3.0, color="#1f77b4", alpha=0.07, label="Target cell [Node 2, Node 3]")
    ax.axvline(2.0, color="#555555", ls="-.", lw=1.1, alpha=0.55)
    ax.axvline(3.0, color="#555555", ls="-.", lw=1.1, alpha=0.55)

    # 4 helper parabolic arcs (dashed, matched to tangent colors)
    t_012 = np.linspace(0.0, 2.25, 200)
    t_123 = np.linspace(1.0, 3.30, 200)
    t_234 = np.linspace(1.70, 4.0, 200)
    t_345 = np.linspace(2.70, 5.0, 200)

    ax.plot(t_012, _parabola(0.0, g[0], g[1], g[2], t_012), color="#2ca02c", ls="--", lw=1.6, alpha=0.85)
    ax.plot(t_123, _parabola(1.0, g[1], g[2], g[3], t_123), color="#ff7f0e", ls="--", lw=1.7, alpha=0.9)
    ax.plot(t_234, _parabola(2.0, g[2], g[3], g[4], t_234), color="#d95f02", ls="--", lw=1.7, alpha=0.9)
    ax.plot(t_345, _parabola(3.0, g[3], g[4], g[5], t_345), color="#9467bd", ls="--", lw=1.6, alpha=0.85)

    # Smooth C1 reference line (NO tangents drawn)
    ax.plot(
        xs_all,
        y_cr_all,
        color="#1f77b4",
        ls=":",
        lw=2.3,
        label="Smooth C1 reference curve (continuous slope)",
    )
    # TransDatRO curve
    ax.plot(
        xs_all,
        y_td_all,
        color="#d62728",
        lw=2.7,
        label="TransDatRO curve (kinks at Node 2 & Node 3)",
    )

    # 4 matching tangent lines at Node 2 and Node 3
    s2_arr = (3.0 * g[2] - 4.0 * g[1] + g[0]) / 2.0
    s2_dep = (-g[4] + 4.0 * g[3] - 3.0 * g[2]) / 2.0
    s3_arr = (3.0 * g[3] - 4.0 * g[2] + g[1]) / 2.0
    s3_dep = (-g[5] + 4.0 * g[4] - 3.0 * g[3]) / 2.0

    dt_l = np.array([-0.42, 0.08])
    dt_r = np.array([-0.08, 0.42])

    ax.plot(2.0 + dt_l, g[2] + s2_arr * dt_l, color="#2ca02c", lw=2.1, label="Arriving at Node 2: Arc & Tangent (0, 1, 2)")
    ax.plot(2.0 + dt_r, g[2] + s2_dep * dt_r, color="#d95f02", lw=2.1, label="Leaving Node 2: Arc & Tangent (2, 3, 4)")
    ax.plot(3.0 + dt_l, g[3] + s3_arr * dt_l, color="#ff7f0e", lw=2.1, label="Arriving at Node 3: Arc & Tangent (1, 2, 3)")
    ax.plot(3.0 + dt_r, g[3] + s3_dep * dt_r, color="#9467bd", lw=2.1, label="Leaving Node 3: Arc & Tangent (3, 4, 5)")

    # Direct on-plot callout labels for an untrained audience
    ax.annotate(
        "Arc (0, 1, 2) &\narriving tangent",
        xy=(1.55, float(_parabola(0.0, g[0], g[1], g[2], np.array([1.55]))[0])),
        xytext=(0.75, -0.52),
        fontsize=8.2,
        color="#1b7837",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.2},
    )
    ax.annotate(
        "Leaving Node 2:\ntangent from Arc (2, 3, 4)",
        xy=(2.32, float(g[2] + s2_dep * 0.32)),
        xytext=(2.36, -0.78),
        fontsize=8.2,
        color="#b34700",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.2},
    )
    ax.annotate(
        "Arriving at Node 3:\ntangent from Arc (1, 2, 3)",
        xy=(2.85, float(g[3] + s3_arr * (-0.15))),
        xytext=(1.70, 0.08),
        fontsize=8.2,
        color="#cc5500",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#ff7f0e", "lw": 1.2},
    )
    ax.annotate(
        "Leaving Node 3:\nArc & tangent (3, 4, 5)",
        xy=(3.45, float(_parabola(3.0, g[3], g[4], g[5], np.array([3.45]))[0])),
        xytext=(3.55, -0.18),
        fontsize=8.2,
        color="#6a3d9a",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#9467bd", "lw": 1.2},
    )

    # Plot nodes 0..5
    xs_nodes = np.arange(6, dtype=np.float64)
    ax.scatter(xs_nodes, g, color="black", s=65, zorder=7)
    y_offsets = [0.055, -0.070, -0.075, -0.078, -0.075, 0.055]
    for idx_n, gv, dy in zip(xs_nodes, g, y_offsets):
        is_wall = int(idx_n) in (2, 3)
        ax.text(
            idx_n,
            gv + dy,
            f"Node {int(idx_n)}",
            ha="center",
            fontsize=8.8,
            fontweight="bold" if is_wall else "normal",
        )

    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(-0.92, 0.42)
    ax.set_xticks(xs_nodes)
    ax.set_xticklabels([f"Node {i}" for i in range(6)])
    ax.set_xlabel("Consecutive Grid Nodes Along One Line (Target Cell = Node 2 to Node 3)")
    ax.set_ylabel("Grid Shift dN (m)")
    ax.set_title(
        "Why Cell Boundaries Have Kinks and Opposing S-Shapes: Each Wall Uses Two Different 3-Node Parabolic Arcs"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2b_intuitive_arcs_and_tangents.png", dpi=300)
    plt.close(fig)


def plot_fig3_cubic_error_and_overshoot() -> None:
    """Generate Fig 3: Exact cubic reproduction error & non-monotonic undershoot on x^3."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), dpi=300)

    x_unit = np.linspace(0.0, 1.0, 300)
    # Nodes at -1, 0, 1, 2 for f(x) = x^3 -> [-1, 0, 1, 8]
    y_exact = x_unit**3
    y_td = transdatro_1d_eval(-1.0, 0.0, 1.0, 8.0, x_unit)
    y_cr = catmull_rom_1d_eval(-1.0, 0.0, 1.0, 8.0, x_unit)

    ax1.plot(x_unit, y_exact, color="black", lw=2.2, label="Exact cubic f(x) = x^3")
    ax1.plot(
        x_unit,
        y_td,
        color="#d62728",
        lw=2.3,
        label="TransDatRO: -3x^3 + 6x^2 - 2x (slope -2 at x=0)",
    )
    ax1.plot(
        x_unit,
        y_cr,
        color="#1f77b4",
        ls="--",
        lw=2.0,
        label="Catmull-Rom: 3x^3 - 4x^2 + 2x (slope +2 at x=0)",
    )
    ax1.axhline(0.0, color="gray", lw=0.9, ls="-.")
    ax1.scatter([0.0, 1.0], [0.0, 1.0], color="black", s=55, zorder=5)
    ax1.annotate(
        "Non-monotonic undershoot\n(min = -0.189 at x = 0.195)",
        xy=(0.195, -0.189),
        xytext=(0.30, -0.225),
        fontsize=8.3,
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
    )
    ax1.set_xlabel("Normalized cell coordinate x in [0, 1]")
    ax1.set_ylabel("Interpolated value")
    ax1.set_title("A. Response to Strictly Increasing Cubic f(x) = x^3")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel B: Exact error curves P(x) - x^3
    err_td = y_td - y_exact
    err_cr = y_cr - y_exact
    ax2.plot(
        x_unit,
        err_td,
        color="#d62728",
        lw=2.3,
        label="TransDatRO error: -2x(x - 1)(2x - 1)",
    )
    ax2.plot(
        x_unit,
        err_cr,
        color="#1f77b4",
        ls="--",
        lw=2.0,
        label="Catmull-Rom error: +x(x - 1)(2x - 1)",
    )
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax2.set_xlabel("Normalized cell coordinate x in [0, 1]")
    ax2.set_ylabel("Truncation error P(x) - x^3")
    ax2.set_title("B. Exact O(h^3) Cubic Error (2x Amplitude, Opposite Sign)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cubic_error_and_overshoot.png", dpi=300)
    plt.close(fig)


def plot_fig4_national_kink_map(
    grid: Grid2D,
    border_geom: shapely.Geometry,
    plot_arrays: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    """Generate Fig 4: National 2D slope-break maps for East and North cell walls."""
    n_axis, e_axis = node_coords(grid)
    east_map = plot_arrays["east_map_ppm"]
    north_map = plot_arrays["north_map_ppm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=300)

    def _draw_border(ax: plt.Axes) -> None:
        geoms = (
            list(border_geom.geoms)
            if hasattr(border_geom, "geoms")
            else [border_geom]
        )
        for g in geoms:
            bx, by = g.exterior.xy
            ax.plot(np.array(bx) / 1000.0, np.array(by) / 1000.0, color="black", lw=1.2)

    vmax = 95.0
    extent = [
        (e_axis[0] - grid.e_step / 2.0) / 1000.0,
        (e_axis[-1] + grid.e_step / 2.0) / 1000.0,
        (n_axis[0] - grid.n_step / 2.0) / 1000.0,
        (n_axis[-1] + grid.n_step / 2.0) / 1000.0,
    ]

    ax1.imshow(
        east_map,
        origin="lower",
        extent=extent,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    _draw_border(ax1)
    emax_loc = audit["east_walls_onshore"]["max_locations"]["norm_2d"]
    ax1.scatter(
        [emax_loc["e_m"] / 1000.0],
        [emax_loc["n_m"] / 1000.0],
        marker="*",
        s=150,
        color="#0055ff",
        edgecolor="white",
        zorder=6,
        label=f"Onshore max: {emax_loc['jump_2d_ppm']:.1f} ppm (r30,c35)",
    )
    ax1.set_title("A. East-Wall 2D Slope Break |Delta(d d/dE)| (ppm)")
    ax1.set_xlabel("Stereo 70 Easting (km)")
    ax1.set_ylabel("Stereo 70 Northing (km)")
    ax1.legend(loc="lower left", fontsize=8.0)

    im2 = ax2.imshow(
        north_map,
        origin="lower",
        extent=extent,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    _draw_border(ax2)
    nmax_loc = audit["north_walls_onshore"]["max_locations"]["norm_2d"]
    ax2.scatter(
        [nmax_loc["e_m"] / 1000.0],
        [nmax_loc["n_m"] / 1000.0],
        marker="*",
        s=150,
        color="#0055ff",
        edgecolor="white",
        zorder=6,
        label=f"Onshore max: {nmax_loc['jump_2d_ppm']:.1f} ppm (r13,c41)",
    )
    ax2.set_title("B. North-Wall 2D Slope Break |Delta(d d/dN)| (ppm)")
    ax2.set_xlabel("Stereo 70 Easting (km)")
    ax2.set_ylabel("Stereo 70 Northing (km)")
    ax2.legend(loc="lower left", fontsize=8.0)

    cbar = fig.colorbar(im2, ax=[ax1, ax2], shrink=0.86, pad=0.02)
    cbar.set_label("Slope discontinuity magnitude (ppm = mm/km)")

    fig.savefig(FIG_DIR / "fig4_national_kink_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_onshore_worst_case_slices(
    grid: Grid2D, dn: np.ndarray, de: np.ndarray, worked: dict[str, Any]
) -> None:
    """Generate Fig 5: Worst onshore North-wall kink profile & flat-cell bowing."""
    n_axis, _ = node_coords(grid)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Col 41, rows 11..15 (shared wall at row 13, N = 356.635 km)
    c_w = 41
    rows = [11, 12, 13, 14, 15]
    n_nodes = n_axis[rows] / 1000.0
    vals_n = dn[rows, c_w]

    x_seg = np.linspace(0.0, 1.0, 200)
    n_seg1 = n_nodes[1] + x_seg * 11.0
    n_seg2 = n_nodes[2] + x_seg * 11.0

    y_td_1 = transdatro_1d_eval(vals_n[0], vals_n[1], vals_n[2], vals_n[3], x_seg)
    y_td_2 = transdatro_1d_eval(vals_n[1], vals_n[2], vals_n[3], vals_n[4], x_seg)
    y_cr_1 = catmull_rom_1d_eval(vals_n[0], vals_n[1], vals_n[2], vals_n[3], x_seg)
    y_cr_2 = catmull_rom_1d_eval(vals_n[1], vals_n[2], vals_n[3], vals_n[4], x_seg)

    xs_full = np.arange(5, dtype=np.float64)
    pchip_fn = PchipInterpolator(xs_full, vals_n)
    nat_fn = CubicSpline(xs_full, vals_n, bc_type="natural")
    x_mid = np.linspace(1.0, 3.0, 300)
    n_mid = n_nodes[1] + (x_mid - 1.0) * 11.0

    ax1.plot(
        np.concatenate([n_seg1, n_seg2]),
        np.concatenate([y_td_1, y_td_2]),
        color="#d62728",
        lw=2.4,
        label="TransDatRO (78.5 ppm dN kink at wall)",
    )
    ax1.plot(
        np.concatenate([n_seg1, n_seg2]),
        np.concatenate([y_cr_1, y_cr_2]),
        color="#1f77b4",
        ls="--",
        lw=1.9,
        label="Catmull-Rom (C1)",
    )
    ax1.plot(n_mid, pchip_fn(x_mid), color="#2ca02c", ls="-.", lw=1.7, label="PCHIP (C1)")
    ax1.plot(
        n_mid, nat_fn(x_mid), color="#9467bd", ls=":", lw=1.9, label="Natural Spline (C2)"
    )
    ax1.scatter(n_nodes[1:4], vals_n[1:4], color="black", s=55, zorder=5)
    ax1.axvline(n_nodes[2], color="gray", ls="-.", lw=1.1, alpha=0.7)
    ax1.set_xlabel("Stereo 70 Northing (km) along Easting = 560.783 km (col 41)")
    ax1.set_ylabel("Grid shift dN (m)")
    ax1.set_title("A. Worst Onshore North-Wall Slope Break (row 13, col 41)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8.0)

    # Panel B: Flat-cell bowing (row 45, cols 34..37, dE)
    fb = worked["flat_cell_bowing_example"]
    e_fb = np.array(fb["easting_nodes_m"]) / 1000.0
    de_fb = np.array(fb["de_nodes_m"])
    e_cell = e_fb[1] + x_seg * 11.0
    y_td_fb = transdatro_1d_eval(de_fb[0], de_fb[1], de_fb[2], de_fb[3], x_seg)
    y_cr_fb = catmull_rom_1d_eval(de_fb[0], de_fb[1], de_fb[2], de_fb[3], x_seg)
    y_lin_fb = de_fb[1] + (de_fb[2] - de_fb[1]) * x_seg

    ax2.plot(e_cell, y_td_fb, color="#d62728", lw=2.4, label="TransDatRO")
    ax2.plot(e_cell, y_cr_fb, color="#1f77b4", ls="--", lw=1.9, label="Catmull-Rom")
    ax2.plot(e_cell, y_lin_fb, color="#2ca02c", ls=":", lw=1.8, label="Bilinear")
    ax2.scatter(e_fb[1:3], de_fb[1:3], color="black", s=55, zorder=5)
    bow_idx = int(np.argmax(np.abs(y_td_fb - y_lin_fb)))
    ax2.annotate(
        f"Neighbor-induced bow:\n{fb['max_interior_bow_vs_linear_mm']:.1f} mm vs linear\n"
        f"(node step = {abs(fb['cell_node_diff_mm']):.1f} mm)",
        xy=(e_cell[bow_idx], y_td_fb[bow_idx]),
        xytext=(e_cell[max(20, bow_idx - 45)], y_td_fb[bow_idx] - 0.032),
        fontsize=8.2,
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
    )
    ax2.set_xlabel("Stereo 70 Easting (km) along Northing = 708.635 km (row 45)")
    ax2.set_ylabel("Grid shift dE (m)")
    ax2.set_title("B. Interior Bowing on Nearly Flat Cell (row 45, cols 35-36)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_onshore_worst_case_slices.png", dpi=300)
    plt.close(fig)


def plot_fig6_scheme_comparison_and_roundtrip(
    summary_rows: list[dict[str, Any]],
    plot_arrays: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    """Generate Fig 6: Onshore wall slope-break comparison and round-trip closure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300)

    # Panel A: Bar chart comparing TransDatRO vs Bilinear vs C1/C2 schemes
    schemes = [r["scheme"] for r in summary_rows]
    east_max = [r["onshore_east_max_ppm"] for r in summary_rows]
    north_max = [r["onshore_north_max_ppm"] for r in summary_rows]
    east_mean = [r["onshore_east_mean_ppm"] for r in summary_rows]

    x_pos = np.arange(len(schemes))
    w = 0.28
    ax1.bar(x_pos - w, east_max, width=w, color="#d62728", label="East-wall max (ppm)")
    ax1.bar(x_pos, north_max, width=w, color="#ff7f0e", label="North-wall max (ppm)")
    ax1.bar(x_pos + w, east_mean, width=w, color="#1f77b4", label="East-wall mean (ppm)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(schemes, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("2D Slope break at cell wall (ppm)")
    ax1.set_title("A. Onshore Wall Slope-Break Magnitude Across Schemes")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Round-trip closure histogram
    rt_mm = plot_arrays["rt_err_mm"]
    rt_stats = audit["round_trip_closure_onshore"]
    ax2.hist(rt_mm, bins=45, color="#1f77b4", alpha=0.82, edgecolor="white")
    ax2.axvline(
        rt_stats["mean_mm"],
        color="#2ca02c",
        ls="--",
        lw=1.8,
        label=f"Mean = {rt_stats['mean_mm']:.3f} mm",
    )
    ax2.axvline(
        rt_stats["p99_mm"],
        color="#ff7f0e",
        ls="-.",
        lw=1.8,
        label=f"99th pct = {rt_stats['p99_mm']:.3f} mm",
    )
    ax2.axvline(
        rt_stats["max_mm"],
        color="#d62728",
        ls=":",
        lw=1.8,
        label=f"Max = {rt_stats['max_mm']:.3f} mm",
    )
    ax2.set_xlabel("Round-trip closure error (mm), n = " + str(rt_stats["n_points"]))
    ax2.set_ylabel("Point count")
    ax2.set_title("B. Onshore Stereo70 -> ETRS89 -> Stereo70 Round-Trip Closure")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_scheme_comparison_and_roundtrip.png", dpi=300)
    plt.close(fig)


def plot_fig7_discrepancy_cdf_and_map(
    border_geom: shapely.Geometry, extra: dict[str, Any]
) -> None:
    """Generate Fig 7: Cell-midpoint discrepancy CDF and spatial map vs Catmull-Rom."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: CDF of midpoint difference vs TransDatRO
    styles = [
        ("Catmull-Rom", "#1f77b4", "-"),
        ("Akima", "#9467bd", "--"),
        ("Natural Spline", "#2ca02c", "-."),
        ("PCHIP", "#ff7f0e", ":"),
        ("Bilinear", "#7f7f7f", "-"),
    ]
    for name, color, ls in styles:
        vals = np.sort(np.array(extra["mid_diff_mm"][name]))
        cdf = np.linspace(0.0, 100.0, len(vals))
        ax1.plot(vals, cdf, color=color, ls=ls, lw=2.0, label=f"{name} (max {vals[-1]:.1f} mm)")

    ax1.set_xlim(0.0, 60.0)
    ax1.set_xlabel("2D max interior discrepancy vs TransDatRO (mm)")
    ax1.set_ylabel("Cumulative percentage of onshore cells (%)")
    ax1.set_title("A. CDF of Max Interior Discrepancy vs TransDatRO")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Panel B: Spatial scatter map of |TransDatRO - Catmull-Rom| max interior diff
    coords = extra["mid_coords"] / 1000.0
    diffs = extra["mid_cr_vs_td_mm"]
    geoms = (
        list(border_geom.geoms) if hasattr(border_geom, "geoms") else [border_geom]
    )
    for g in geoms:
        bx, by = g.exterior.xy
        ax2.plot(np.array(bx) / 1000.0, np.array(by) / 1000.0, color="black", lw=1.1)

    sc = ax2.scatter(
        coords[:, 0],
        coords[:, 1],
        c=diffs,
        cmap="viridis",
        s=14,
        vmin=0.0,
        vmax=float(np.percentile(diffs, 99)),
    )
    cbar = fig.colorbar(sc, ax=ax2, shrink=0.88)
    cbar.set_label("Max |TransDatRO - Catmull-Rom| in cell (mm)")
    ax2.set_aspect("equal")
    ax2.set_xlabel("Stereo 70 Easting (km)")
    ax2.set_ylabel("Stereo 70 Northing (km)")
    ax2.set_title("B. Spatial Distribution of Max Stencil Discrepancy (mm)")
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_bilinear_vs_bicubic_discrepancy.png", dpi=300)
    plt.close(fig)


def main() -> None:
    """Execute symbolic proofs, grid audits, scheme comparisons, and figure export."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    grid = Grid2D()
    trans_ro = TransRO()
    border_geom = load_romania_polygon()
    dn, de, valid = extract_grid_arrays(grid)

    symbolic = run_symbolic_proofs()
    (DATA_DIR / "symbolic_proofs.json").write_text(
        json.dumps(symbolic, indent=2), encoding="utf-8"
    )

    worked = build_worked_cell_example(grid, dn, de)
    (DATA_DIR / "worked_cell_example.json").write_text(
        json.dumps(worked, indent=2), encoding="utf-8"
    )

    audit, plot_arrays = run_national_audit(grid, trans_ro, dn, de, valid, border_geom)
    (DATA_DIR / "national_continuity_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    summary_rows, extra = run_scheme_comparison(grid, dn, de, valid, border_geom)
    csv_path = DATA_DIR / "scheme_comparison_11km.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    plot_fig1_stencil_and_kernel()
    plot_fig2_parabolic_tangent_geometry(grid, dn, worked)
    plot_fig2b_intuitive_arcs_and_tangents(dn)
    plot_fig3_cubic_error_and_overshoot()
    plot_fig4_national_kink_map(grid, border_geom, plot_arrays, audit)
    plot_fig5_onshore_worst_case_slices(grid, dn, de, worked)
    plot_fig6_scheme_comparison_and_roundtrip(summary_rows, plot_arrays, audit)
    plot_fig7_discrepancy_cdf_and_map(border_geom, extra)
    print("Completed symbolic proofs, national audit, CSV export, and 7 figures.")


if __name__ == "__main__":
    main()

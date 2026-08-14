"""Plotting for the supercell band-unfolding effective band structure (EBS),
Popescu-Zunger method (PRB 85, 085201 (2012)).

Works from the stored kfrac_pc/kcart geometry, so it is agnostic to the SC
k-point. Note that for finite K the folding grid is offset (docs/methods.md
section 7) and generally has no point sitting exactly ON a high-symmetry point,
so the high-symmetry-path selection below can legitimately come back sparse or
empty for such a file.

Consolidated port of the former unfolding_gamma/scripts/plot_ebs.py, made
self-contained on pzunfold's own HDF5 schema (docs/schema.md): the
Gamma-M-K-Gamma high-symmetry path and the Gamma/M/K/K' annotation points
are reconstructed directly from the stored `kfrac_pc`/`kcart` arrays -- no
external QE XML file and no supercell cell (sc_cell) are needed at plot
time, unlike the source script (which rebuilt the geometry from an XML file
via unfold_geometry.load_sc_cell_from_xml).

`matplotlib` is imported ONLY in this module (the rest of pzunfold is
plot-free); the backend is selected before `pyplot` is imported so this
module is headless-safe by default (override via $MPLBACKEND).

Five figure kinds, dispatched by `run_plot(args)` on `args.kind`:
  path     Gamma-M-K-Gamma path EBS (scatter + broadened heatmap)
  grid     2D folding-k-point grid, energy-integrated near VBM/CBM
  spin     path EBS colored by Sz polarization (weight_sz / weight)
  proj     path EBS colored by the first `weight_proj` column (requires
           weight_proj/proj_labels -- not present unless the kernel was run
           with a spatial Projector, e.g. LayerZProjector)
  overlay  PC-reference band overlay: connected PC bands (from
           `pzunfold pc-connect`, layer-colored by borrowing/interpolating
           the SC unfolded layer fraction) plus unfolded SC states as
           horizontal layer-colored bars. Requires --connected and a
           2-projector weight_proj/proj_labels (e.g. --layer unfold).
"""
import os

import numpy as np

import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .writer import read_h5  # noqa: E402
from .geometry import high_symmetry_fracs  # noqa: E402
from .folding import wrap_centered  # noqa: E402

# --------------------------------------------------------------------------- #
# Style: OPTIONAL custom fonts / matplotlib style sheet. Both are purely
# cosmetic and guarded so their absence never breaks plotting -- no
# site-locked $HOME/fonts requirement, no repo-relative matplotlib.rc path.
# --------------------------------------------------------------------------- #
_fnt_dir = os.path.join(os.environ.get("HOME", ""), "fonts")
if os.path.isdir(_fnt_dir):
    for _fnt in fm.findSystemFonts(fontpaths=_fnt_dir, fontext="ttf"):
        fm.fontManager.addfont(_fnt)

_RC_PATH = os.environ.get("PZUNFOLD_MPLRC", "")
if _RC_PATH and os.path.exists(_RC_PATH):
    plt.style.use(_RC_PATH)


_GREEK = {"G": r"$\Gamma$", "Kp": "K$'$", "K'": "K$'$"}
_PROJ_CMAP = "coolwarm"  # diverging: low (proj-0 fraction 0) -> blue, high (1) -> red


def _label(name):
    return _GREEK.get(name, name)


# --------------------------------------------------------------------------- #
# Path/point reconstruction directly from the stored schema (no sc_cell, no
# XML): the canonical HS fractional coordinates are exact rationals
# (Gamma=(0,0), M=(0.5,0), K=(1/3,1/3), K'=(2/3,2/3)) so membership on a
# Gamma-M-K-Gamma segment is a purely fractional-space test against the
# stored `kfrac_pc`; physical (unevenly spaced) arc-length positions for the
# x-axis then come from the stored Cartesian `kcart`.
# --------------------------------------------------------------------------- #
def _wrap_frac(frac2):
    """Map a fractional 2D point onto its BZ-centered representative (each
    component wrapped into (-0.5, +0.5]), matching the convention Folding
    uses to build the stored kfrac_pc. Needed because high_symmetry_fracs()
    gives K'=(2/3, 2/3), while the schema stores that same physical point as
    (-1/3, -1/3) (equivalent mod 1).

    This DELEGATES to :func:`pzunfold.folding.wrap_centered` -- it is not a
    second implementation. It previously used ``frac - np.round(frac)``, which
    is ties-to-EVEN and therefore sends the M point (0.5) to +0.5 but 1.5 and
    -0.5 to -0.5, i.e. it disagrees with wrap_centered at the BZ boundary. Two
    canonicalisers is the divergence the single-convention rule exists to
    prevent: the plotter would then look for a stored point that the writer
    labelled with the opposite boundary representative.
    """
    return wrap_centered(np.asarray(frac2, dtype=float))


def _nearest_frac_index(kfrac2, target2, tol):
    """Index of the stored point nearest `target2` (2D, already in the
    BZ-centered convention), or (None, dist) if none is within `tol`."""
    d = np.linalg.norm(kfrac2 - np.asarray(target2, dtype=float), axis=1)
    i = int(np.argmin(d))
    return (i, float(d[i])) if d[i] <= tol else (None, float(d[i]))


def build_hs_path(kfrac_pc, kcart, corners=("G", "M", "K", "G"), tol=1e-6):
    """Reconstruct the Gamma-M-K-Gamma HS path from stored kfrac_pc/kcart.

    Returns {"idx", "xpath", "labels", "corner_names"} (same contract as
    Folding.high_symmetry_path), computed purely from the two per-point
    arrays the HDF5 schema stores -- no sc_cell/M reconstruction needed.
    For the canonical M=diag(6,6,1) this reduces to exactly the well-known
    bins Gamma=0, M=18, K=14 as segment corners.
    """
    hs = high_symmetry_fracs()
    kfrac2 = np.asarray(kfrac_pc, dtype=float)[:, :2]
    kcart2 = np.asarray(kcart, dtype=float)[:, :2]
    nk = kfrac2.shape[0]

    corner_frac = [_wrap_frac(hs[c][:2]) for c in corners]
    corner_idx = []
    for name, frac in zip(corners, corner_frac):
        idx, dist = _nearest_frac_index(kfrac2, frac, max(tol, 1e-4))
        if idx is None:
            raise ValueError(
                f"build_hs_path: no stored folding k-point within tol of HS "
                f"point {name}={tuple(frac)} (closest distance {dist:.3e}); "
                "this M does not place that corner exactly on the folding grid."
            )
        corner_idx.append(idx)
    corner_cart = [kcart2[i] for i in corner_idx]

    picked, ticks, x0 = [], [], 0.0
    for seg in range(len(corners) - 1):
        pf, qf = corner_frac[seg], corner_frac[seg + 1]
        pc, qc = corner_cart[seg], corner_cart[seg + 1]
        seg_vec_frac = qf - pf
        seg_len_frac = float(np.linalg.norm(seg_vec_frac))
        seg_len_cart = float(np.linalg.norm(qc - pc))
        ticks.append((x0, corners[seg]))
        if seg_len_frac < tol:
            x0 += seg_len_cart
            continue
        u_frac = seg_vec_frac / seg_len_frac
        u_cart = (qc - pc) / seg_len_cart if seg_len_cart > tol else np.zeros(2)
        on_seg = []
        for i in range(nk):
            r_frac = kfrac2[i] - pf
            t_frac = float(r_frac @ u_frac)
            perp = np.linalg.norm(r_frac - t_frac * u_frac)
            if -tol <= t_frac <= seg_len_frac + tol and perp < 1e-4:
                t_cart = float((kcart2[i] - pc) @ u_cart)
                on_seg.append((t_cart, i))
        on_seg.sort(key=lambda z: z[0])
        for t_cart, i in on_seg:
            x = x0 + t_cart
            if picked and picked[-1][1] == i and abs(picked[-1][0] - x) < 1e-8:
                continue
            picked.append((x, i))
        x0 += seg_len_cart
    ticks.append((x0, corners[-1]))

    dedup = []
    for x, i in picked:
        if dedup and dedup[-1][1] == i and abs(dedup[-1][0] - x) < 1e-8:
            continue
        dedup.append((x, i))

    return {
        "idx": np.array([i for _, i in dedup], dtype=int),
        "xpath": np.array([x for x, _ in dedup], dtype=float),
        "labels": ticks,
        "corner_names": list(corners),
    }


def get_hs_points(kfrac_pc, kcart, corners=("G", "M", "K", "Kp"), tol=1e-4):
    """Cartesian (x,y) positions of Gamma/M/K/K' for annotating the grid map.

    Looked up directly in the stored kfrac_pc/kcart (nearest exact match).
    An HS point that does not land on the folding grid for this M (e.g. K'
    for some non-canonical M) is silently omitted -- these are annotations
    only, never required for the grid map itself to render.
    """
    hs = high_symmetry_fracs()
    kfrac2 = np.asarray(kfrac_pc, dtype=float)[:, :2]
    kcart2 = np.asarray(kcart, dtype=float)[:, :2]
    out = {}
    for name in corners:
        idx, _dist = _nearest_frac_index(kfrac2, _wrap_frac(hs[name][:2]), tol)
        if idx is not None:
            out[name] = (float(kcart2[idx, 0]), float(kcart2[idx, 1]))
    return out


# --------------------------------------------------------------------------- #
# Small metadata helpers
# --------------------------------------------------------------------------- #
def infer_tag(input_path, attrs):
    prefix_attr = attrs.get("prefix")
    if isinstance(prefix_attr, bytes):
        prefix_attr = prefix_attr.decode()
    if prefix_attr:
        return os.path.basename(str(prefix_attr))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if stem.startswith("unfold_weights_"):
        stem = stem[len("unfold_weights_"):]
    return stem or "ebs"


# --------------------------------------------------------------------------- #
# Energy axis / windows
# --------------------------------------------------------------------------- #
def compute_energy_axis(energy_raw, e_vbm_eV, absolute=False):
    return energy_raw.copy() if absolute else (energy_raw - e_vbm_eV)


def resolve_ewindow(args, e_vbm_eV, absolute=False):
    emin = getattr(args, "emin", None)
    emax = getattr(args, "emax", None)
    if absolute:
        emin = emin if emin is not None else e_vbm_eV - 3.0
        emax = emax if emax is not None else e_vbm_eV + 3.0
    else:
        emin = emin if emin is not None else -3.0
        emax = emax if emax is not None else 3.0
    return float(emin), float(emax)


# --------------------------------------------------------------------------- #
# Broadening helpers
# --------------------------------------------------------------------------- #
def gaussian_broaden(egrid, energies, weights_col, sigma):
    """Sum weights_col[i] * Gaussian(egrid - energies[i], sigma)."""
    if energies.size == 0:
        return np.zeros_like(egrid)
    norm = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
    diff = (egrid[:, None] - energies[None, :]) / sigma
    g = np.exp(-0.5 * diff * diff) * norm
    return g @ weights_col


def build_path_heatmap(energies, weight_path, emin, emax, sigma, ngrid=400):
    egrid = np.linspace(emin, emax, ngrid)
    npath = weight_path.shape[1]
    inten = np.zeros((ngrid, npath))
    for k in range(npath):
        w = weight_path[:, k]
        nz = w > 1e-10
        if not np.any(nz):
            continue
        inten[:, k] = gaussian_broaden(egrid, energies[nz], w[nz], sigma)
    return egrid, inten


def cell_edges(x):
    """Bin edges for pcolormesh from cell-center coordinates x (handles the
    unevenly spaced path x-axis correctly, unlike a plain imshow extent)."""
    x = np.asarray(x, dtype=float)
    if x.size == 1:
        return np.array([x[0] - 0.5, x[0] + 0.5])
    mid = 0.5 * (x[:-1] + x[1:])
    first = x[0] - (mid[0] - x[0])
    last = x[-1] + (x[-1] - mid[-1])
    return np.concatenate(([first], mid, [last]))


def _draw_path_corners(ax, ticks, line_color, absolute):
    for x, _name in ticks:
        ax.axvline(x, color=line_color, lw=0.8, alpha=0.6, zorder=5)
    ax.set_xticks([x for x, _ in ticks])
    ax.set_xticklabels([_label(name) for _, name in ticks])
    if not absolute:
        ax.axhline(0.0, color="gray", lw=1.0, ls="--", alpha=0.6, zorder=1)


# --------------------------------------------------------------------------- #
# Figure: Gamma-M-K-Gamma path EBS (scatter primary, broadened heatmap secondary)
# --------------------------------------------------------------------------- #
def plot_path_ebs(h5data, path, energy_axis, emin, emax, sigma, wmin, ngrid,
                   outpath, dpi, absolute):
    idx = path["idx"]
    xpath = path["xpath"]
    ticks = path["labels"]

    weight_path = h5data["weight"][:, idx]  # (nbnd, npath)

    band_mask = (energy_axis >= emin - 10 * sigma) & (energy_axis <= emax + 10 * sigma)
    e_sel = energy_axis[band_mask]
    w_sel = weight_path[band_mask]

    fig, (ax_sc, ax_hm) = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)

    # --- (a) scatter: marker size + alpha + color all proportional to weight ---
    xs, ys, ws = [], [], []
    for kcol in range(w_sel.shape[1]):
        w = w_sel[:, kcol]
        keep = w >= wmin
        n = int(np.count_nonzero(keep))
        if n == 0:
            continue
        xs.append(np.full(n, xpath[kcol]))
        ys.append(e_sel[keep])
        ws.append(w[keep])
    if xs:
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)
        ws = np.concatenate(ws)
    else:
        xs = np.array([]); ys = np.array([]); ws = np.array([])

    cmap_w = plt.get_cmap("viridis")
    norm_w = Normalize(vmin=0.0, vmax=1.0)
    sizes = 4.0 + 220.0 * ws
    alphas = np.clip(0.15 + 0.85 * ws, 0.15, 1.0)
    rgba = cmap_w(norm_w(ws))
    if rgba.shape[0]:
        rgba[:, 3] = alphas
    ax_sc.scatter(xs, ys, s=sizes, c=rgba, linewidths=0, zorder=3)

    _draw_path_corners(ax_sc, ticks, "k", absolute)
    ax_sc.set_xlim(xpath.min(), xpath.max())
    ax_sc.set_ylim(emin, emax)
    ylabel = "Energy (eV)" if absolute else r"Energy $-\, E_{\mathrm{VBM}}$ (eV)"
    ax_sc.set_ylabel(ylabel)
    ax_sc.set_title(f"Spectral weight (scatter, $w \\geq$ {wmin:g})")
    sm = plt.cm.ScalarMappable(cmap=cmap_w, norm=norm_w)
    sm.set_array([])
    cb1 = fig.colorbar(sm, ax=ax_sc, pad=0.02)
    cb1.set_label(r"weight $P_m(k)$")

    # --- (b) broadened heatmap (secondary rendering) ---
    egrid, inten = build_path_heatmap(e_sel, w_sel, emin, emax, sigma, ngrid=ngrid)
    xedges = cell_edges(xpath)
    yedges = cell_edges(egrid)
    vmax = float(np.percentile(inten, 99.5)) if inten.max() > 0 else 1.0
    pcm = ax_hm.pcolormesh(xedges, yedges, inten, cmap="inferno", shading="flat",
                            vmin=0.0, vmax=vmax)
    _draw_path_corners(ax_hm, ticks, "w", absolute)
    ax_hm.set_xlim(xpath.min(), xpath.max())
    ax_hm.set_title(rf"Broadened intensity ($\sigma$={sigma * 1000:.0f} meV)")
    cb2 = fig.colorbar(pcm, ax=ax_hm, pad=0.02)
    cb2.set_label("intensity (arb. units)")
    # NOTE: rendered with pcolormesh (not imshow) using true bin edges, since
    # the Gamma-only sparse folding-k path is unevenly spaced in x (e.g. only
    # 2 points on the M-K segment for M=diag(6,6,1)) -- a plain imshow would
    # assume uniform spacing and visually distort the path.

    fig.suptitle(r"$\Gamma$-only supercell EBS:  $\Gamma$-M-K-$\Gamma$")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# --------------------------------------------------------------------------- #
# Figure: 2D BZ folding-k-point grid map
# --------------------------------------------------------------------------- #
def plot_grid_map(h5data, hs_points, grid_window, outpath, dpi):
    kcart = h5data["kcart"]
    weight = h5data["weight"]
    energy_raw = h5data["energy"]
    attrs = h5data["attrs"]
    e_vbm = float(attrs["e_vbm_eV"])
    vbm_index = int(attrs["vbm_index"])
    e_rel = energy_raw - e_vbm

    val_mask = (e_rel >= -grid_window) & (e_rel <= 0.0)

    if 0 <= vbm_index + 1 < len(energy_raw):
        e_cbm_rel = float(energy_raw[vbm_index + 1] - e_vbm)
        cond_mask = (e_rel >= e_cbm_rel) & (e_rel <= e_cbm_rel + grid_window)
    else:
        cond_mask = np.zeros_like(val_mask)

    W_val = weight[val_mask].sum(axis=0) if np.any(val_mask) else np.zeros(weight.shape[1])
    W_cond = weight[cond_mask].sum(axis=0) if np.any(cond_mask) else np.zeros(weight.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4))
    panels = [
        (axes[0], W_val, f"Valence: VBM$-${grid_window:g} to VBM eV "
                          f"(n={int(val_mask.sum())} bands)"),
        (axes[1], W_cond, f"Conduction: CBM to CBM+{grid_window:g} eV "
                           f"(n={int(cond_mask.sum())} bands)"),
    ]
    for ax, Wtot, title in panels:
        vmax = max(float(Wtot.max()), 1e-12)
        # Draw the high-symmetry star markers BEHIND the data (lower zorder)
        # so a bright data point sitting exactly at Gamma/M/K/K' (common,
        # since those are often the most localized states) is not hidden
        # under the red annotation marker -- only the star's outer points
        # (which extend past the data circle's radius) show, as a halo.
        for name, (px, py) in hs_points.items():
            ax.scatter([px], [py], marker="*", s=320, facecolor="none",
                       edgecolor="red", linewidths=1.5, zorder=2)
            ax.annotate(_label(name), (px, py), textcoords="offset points",
                        xytext=(7, 7), fontsize=10, color="red", zorder=5)
        sca = ax.scatter(kcart[:, 0], kcart[:, 1], c=Wtot, cmap="viridis", s=160,
                          vmin=0.0, vmax=vmax, edgecolors="k", linewidths=0.4, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$k_x$ (1/Bohr)")
        ax.set_ylabel(r"$k_y$ (1/Bohr)")
        ax.set_title(title, fontsize=10)
        cb = fig.colorbar(sca, ax=ax, pad=0.03, fraction=0.046)
        cb.set_label(r"$\sum$ weight")

    fig.suptitle("Folding k-point grid: energy-integrated spectral weight")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# --------------------------------------------------------------------------- #
# Figure: Sz-resolved path EBS
# --------------------------------------------------------------------------- #
def plot_path_spin(h5data, path, energy_axis, emin, emax, wmin, outpath, dpi, absolute):
    idx = path["idx"]
    xpath = path["xpath"]
    ticks = path["labels"]

    weight_path = h5data["weight"][:, idx]
    weight_sz_path = h5data["weight_sz"][:, idx]

    band_mask = (energy_axis >= emin) & (energy_axis <= emax)
    e_sel = energy_axis[band_mask]
    w_sel = weight_path[band_mask]
    wsz_sel = weight_sz_path[band_mask]

    xs, ys, ws, pol = [], [], [], []
    for kcol in range(w_sel.shape[1]):
        w = w_sel[:, kcol]
        keep = w >= wmin
        n = int(np.count_nonzero(keep))
        if n == 0:
            continue
        wk = w[keep]
        p = wsz_sel[keep, kcol] / wk
        p = np.clip(p, -1.0, 1.0)
        xs.append(np.full(n, xpath[kcol]))
        ys.append(e_sel[keep])
        ws.append(wk)
        pol.append(p)
    if xs:
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)
        ws = np.concatenate(ws)
        pol = np.concatenate(pol)
    else:
        xs = np.array([]); ys = np.array([]); ws = np.array([]); pol = np.array([])

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    sizes = 4.0 + 220.0 * ws
    sc = ax.scatter(xs, ys, s=sizes, c=pol, cmap="coolwarm", norm=norm,
                     alpha=0.9, linewidths=0.2, edgecolors="k", zorder=3)

    _draw_path_corners(ax, ticks, "k", absolute)
    ax.set_xlim(xpath.min(), xpath.max())
    ax.set_ylim(emin, emax)
    ylabel = "Energy (eV)" if absolute else r"Energy $-\, E_{\mathrm{VBM}}$ (eV)"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Sz-resolved spectral weight ($w \\geq$ {wmin:g})")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$S_z$ polarization  $P^{S_z}_m(k) / P_m(k)$")

    fig.suptitle(r"$\Gamma$-only supercell EBS, spin texture:  $\Gamma$-M-K-$\Gamma$")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# --------------------------------------------------------------------------- #
# Projector-resolved colorbar helper (shared by the "proj" path/grid figures)
# --------------------------------------------------------------------------- #
def _add_proj_colorbar(fig, mappable, ax, proj_labels):
    """Colorbar for the first-projector fraction f = weight_proj[...,0]/weight
    in [0,1], unambiguously labeled at both ends using `proj_labels` so the
    diverging colormap orientation can't be misread."""
    hi = proj_labels[0] if len(proj_labels) > 0 else "proj0"
    lo = proj_labels[1] if len(proj_labels) > 1 else "other"
    cb = fig.colorbar(mappable, ax=ax, pad=0.02)
    cb.set_label(rf"{lo} $\leftarrow$ projector fraction $f$ $\rightarrow$ {hi}")
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.set_yticklabels([f"0.00\n({lo})", "0.25", "0.50", "0.75", f"1.00\n({hi})"])
    return cb


# --------------------------------------------------------------------------- #
# Figure: Gamma-M-K-Gamma path EBS, colored by first-projector fraction
# --------------------------------------------------------------------------- #
def plot_proj_path_ebs(h5data, path, energy_axis, emin, emax, wmin, outpath,
                        dpi, absolute):
    idx = path["idx"]
    xpath = path["xpath"]
    ticks = path["labels"]
    eps = 1e-12
    proj_labels = h5data["proj_labels"]

    weight_path = h5data["weight"][:, idx]                # (nbnd, npath)
    weight_proj_path = h5data["weight_proj"][:, idx, :]    # (nbnd, npath, nproj)

    band_mask = (energy_axis >= emin) & (energy_axis <= emax)
    e_sel = energy_axis[band_mask]
    w_sel = weight_path[band_mask]
    wp_sel = weight_proj_path[band_mask]

    xs, ys, ws, fracs = [], [], [], []
    for kcol in range(w_sel.shape[1]):
        w = w_sel[:, kcol]
        keep = w >= wmin
        n = int(np.count_nonzero(keep))
        if n == 0:
            continue
        wk = w[keep]
        p0 = wp_sel[keep, kcol, 0]
        f = np.clip(p0 / np.maximum(wk, eps), 0.0, 1.0)
        xs.append(np.full(n, xpath[kcol]))
        ys.append(e_sel[keep])
        ws.append(wk)
        fracs.append(f)
    if xs:
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)
        ws = np.concatenate(ws)
        fracs = np.concatenate(fracs)
    else:
        xs = np.array([]); ys = np.array([]); ws = np.array([]); fracs = np.array([])

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    norm = Normalize(vmin=0.0, vmax=1.0)
    sizes = 4.0 + 220.0 * ws
    sc = ax.scatter(xs, ys, s=sizes, c=fracs, cmap=_PROJ_CMAP, norm=norm,
                     alpha=0.9, linewidths=0.2, edgecolors="k", zorder=3)

    _draw_path_corners(ax, ticks, "k", absolute)
    ax.set_xlim(xpath.min(), xpath.max())
    ax.set_ylim(emin, emax)
    ylabel = "Energy (eV)" if absolute else r"Energy $-\, E_{\mathrm{VBM}}$ (eV)"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Projector-resolved spectral weight ($w \\geq$ {wmin:g}); "
                  "marker size $\\propto$ total weight")
    _add_proj_colorbar(fig, sc, ax, proj_labels)

    fig.suptitle(r"$\Gamma$-only supercell EBS, projector character:"
                 r"  $\Gamma$-M-K-$\Gamma$")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# --------------------------------------------------------------------------- #
# Figure: PC-reference overlay -- connected PC bands (layer-colored, borrowed
# from the SC unfolded weights) + unfolded SC states as horizontal bars
# --------------------------------------------------------------------------- #
# soft WSe2(blue, f=0) -> deep purple (0.5) -> MoS2(red, f=1)
_OVERLAY_CMAP = LinearSegmentedColormap.from_list(
    "pz_layer", [(0.0, (0.26, 0.45, 0.78)), (0.5, (0.33, 0.10, 0.45)),
                 (1.0, (0.84, 0.30, 0.31))])


def _f_to_rgb(f):
    f = np.clip(np.asarray(f, dtype=float), 0.0, 1.0)
    return np.asarray(_OVERLAY_CMAP(f))[..., :3]


def plot_overlay(h5data, connected, path, e_vbm_eV, emin, emax,
                 wthr, ematch, tick_hw, outpath, dpi):
    """Connected PC bands (layer-colored, borrowed+interpolated from SC) +
    unfolded SC states as horizontal layer-colored bars."""
    eps = 1e-12
    weight = h5data["weight"]; wp = h5data["weight_proj"]
    proj_labels = h5data["proj_labels"]
    Esc = h5data["energy"] - e_vbm_eV
    xk = path["xpath"]; idx = path["idx"]; ticks = path["labels"]

    # connected PC bands, VBM-aligned, PC kdist rescaled onto the SC path length
    kd = np.asarray(connected["kdist"], dtype=float)
    Epc = np.asarray(connected["energy_eV"], dtype=float) - float(connected["attrs"]["pc_vbm_eV"])
    x_lo, x_hi = float(xk.min()), float(xk.max())
    if kd.max() == kd.min():
        raise SystemExit("plot_overlay: connected-bands kdist has zero range; cannot rescale onto the k-path")
    kd_scaled = x_lo + (kd - kd.min()) * (x_hi - x_lo) / (kd.max() - kd.min())
    nk, nb = Epc.shape

    # borrow SC layer fraction at each folding point, per connected band
    kf_idx = np.array([int(np.argmin(np.abs(kd_scaled - x))) for x in xk])
    f_node = np.full((nb, len(xk)), np.nan)
    for i, col in enumerate(idx):
        sc = np.where(weight[:, col] > wthr)[0]
        if sc.size == 0:
            continue
        sc_f = wp[sc, col, 0] / np.maximum(weight[sc, col], eps)
        for b in range(nb):
            de = np.abs(Esc[sc] - Epc[kf_idx[i], b])
            m = int(np.argmin(de))
            if de[m] <= ematch:
                f_node[b, i] = sc_f[m]
    # interpolate f along each band between known folding x
    f_k = np.full((nk, nb), np.nan)
    for b in range(nb):
        known = np.where(np.isfinite(f_node[b]))[0]
        if known.size == 0:
            continue
        xk_known = xk[known]; f_known = f_node[b, known]
        order = np.argsort(xk_known); xk_known, f_known = xk_known[order], f_known[order]
        inside = (kd_scaled >= xk_known[0] - 1e-9) & (kd_scaled <= xk_known[-1] + 1e-9)
        f_k[inside, b] = (f_known[0] if known.size == 1
                          else np.interp(kd_scaled[inside], xk_known, f_known))

    fig, ax = plt.subplots(figsize=(7.8, 8.2))
    grey = (0.72, 0.72, 0.72)
    for b in range(nb):
        pts = np.column_stack([kd_scaled, Epc[:, b]])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        fmid = 0.5 * (f_k[:-1, b] + f_k[1:, b])
        cols = np.empty((segs.shape[0], 3)); valid = np.isfinite(fmid)
        cols[valid] = _f_to_rgb(fmid[valid]); cols[~valid] = grey
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.6, zorder=2))

    for i, col in enumerate(idx):
        sc = np.where(weight[:, col] > wthr)[0]
        for b in sc:
            E = Esc[b]
            if not (emin <= E <= emax):
                continue
            fr = wp[b, col, 0] / max(weight[b, col], eps)
            ax.plot([xk[i] - tick_hw, xk[i] + tick_hw], [E, E],
                    color=_f_to_rgb(np.array(fr)), lw=3.0, solid_capstyle="butt", zorder=4)

    _draw_path_corners(ax, ticks, "k", absolute=False)
    ax.set_xlim(xk.min(), xk.max()); ax.set_ylim(emin, emax)
    ax.set_ylabel(r"Energy $-\, E_{\mathrm{VBM}}$ (eV)")
    ax.set_title("PC-reference overlay: connected PC bands + unfolded bars (layer-colored)")
    hi = proj_labels[0]; lo = proj_labels[1]
    sm = plt.cm.ScalarMappable(cmap=_OVERLAY_CMAP, norm=Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.02); cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels([lo, "50/50", hi]); cb.set_label("layer fraction")
    fig.tight_layout(); fig.savefig(outpath, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    return outpath


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
DEFAULT_SIGMA = 0.03
DEFAULT_WMIN = 1e-3
DEFAULT_NGRID = 400
DEFAULT_DPI = 300
DEFAULT_GRID_WINDOW = 0.5


def _require(h5data, key, input_path, kind):
    if key not in h5data:
        raise SystemExit(
            f"ERROR: --kind={kind} requires '{key}' in {input_path!r}, but "
            "this input does not have it (see docs/schema.md for when it is "
            "written -- e.g. weight_proj/proj_labels require running "
            "`pzunfold unfold` with a spatial Projector such as --layer, "
            "and weight_sz requires npol>=2)."
        )


def run_plot(args):
    """Dispatch on `args.kind`; write ebs_<kind>_<tag>.png to args.outdir
    (default: alongside args.input). Returns 0 on success."""
    h5data = read_h5(args.input)
    attrs = h5data["attrs"]
    e_vbm_eV = float(attrs["e_vbm_eV"])

    outdir = args.outdir or (os.path.dirname(os.path.abspath(args.input)) or ".")
    os.makedirs(outdir, exist_ok=True)
    tag = infer_tag(args.input, attrs)

    kind = args.kind
    outpath = os.path.join(outdir, f"ebs_{kind}_{tag}.png")
    print(f"pzunfold plot: input={args.input}  kind={kind}  tag={tag}")

    if kind == "path":
        path = build_hs_path(h5data["kfrac_pc"], h5data["kcart"])
        energy_axis = compute_energy_axis(h5data["energy"], e_vbm_eV)
        emin, emax = resolve_ewindow(args, e_vbm_eV)
        plot_path_ebs(h5data, path, energy_axis, emin, emax, DEFAULT_SIGMA,
                      DEFAULT_WMIN, DEFAULT_NGRID, outpath, DEFAULT_DPI,
                      absolute=False)
    elif kind == "grid":
        hs_points = get_hs_points(h5data["kfrac_pc"], h5data["kcart"])
        plot_grid_map(h5data, hs_points, DEFAULT_GRID_WINDOW, outpath, DEFAULT_DPI)
    elif kind == "spin":
        _require(h5data, "weight_sz", args.input, kind)
        path = build_hs_path(h5data["kfrac_pc"], h5data["kcart"])
        energy_axis = compute_energy_axis(h5data["energy"], e_vbm_eV)
        emin, emax = resolve_ewindow(args, e_vbm_eV)
        plot_path_spin(h5data, path, energy_axis, emin, emax, DEFAULT_WMIN,
                       outpath, DEFAULT_DPI, absolute=False)
    elif kind == "proj":
        _require(h5data, "weight_proj", args.input, kind)
        _require(h5data, "proj_labels", args.input, kind)
        path = build_hs_path(h5data["kfrac_pc"], h5data["kcart"])
        energy_axis = compute_energy_axis(h5data["energy"], e_vbm_eV)
        emin, emax = resolve_ewindow(args, e_vbm_eV)
        plot_proj_path_ebs(h5data, path, energy_axis, emin, emax, DEFAULT_WMIN,
                           outpath, DEFAULT_DPI, absolute=False)
    elif kind == "overlay":
        if getattr(args, "connected", None) is None:
            raise SystemExit("--kind overlay requires --connected <connected-bands.h5> "
                             "(produce it with `pzunfold pc-connect`)")
        _require(h5data, "weight_proj", args.input, kind)
        _require(h5data, "proj_labels", args.input, kind)
        if len(h5data["proj_labels"]) != 2:
            raise SystemExit("overlay layer coloring needs exactly 2 projectors "
                             f"(got {len(h5data['proj_labels'])}); rerun unfold with a 2-layer projector")
        from .pc_connect import read_connected_h5
        connected = read_connected_h5(args.connected)
        path = build_hs_path(h5data["kfrac_pc"], h5data["kcart"])
        emin, emax = resolve_ewindow(args, e_vbm_eV)
        tick_hw = args.tick_halfwidth if getattr(args, "tick_halfwidth", None) \
            else 0.02 * (float(path["xpath"].max()) - float(path["xpath"].min()))
        plot_overlay(h5data, connected, path, e_vbm_eV, emin, emax,
                     getattr(args, "wthr", 0.2), getattr(args, "ematch", 0.05),
                     tick_hw, outpath, DEFAULT_DPI)
    else:
        raise SystemExit(f"unknown --kind {kind!r}")

    print(f"Saved: {outpath}")
    return 0

from pathlib import Path
from typing import Iterable
import platform, os
import re
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv

ELECTROSURF_ROOT = Path(__file__).resolve().parents[2] / "ElectroSurf"
if ELECTROSURF_ROOT.exists() and str(ELECTROSURF_ROOT) not in sys.path:
    sys.path.insert(0, str(ELECTROSURF_ROOT))
SCAN_CODE_ROOT = Path(__file__).resolve().parent
if str(SCAN_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCAN_CODE_ROOT))

from electrosurf.surface_projection import Atlas, projectAtlas
from src.SCAN_SingleSessionAnalysis import SCAN_SingleSessionAnalysis
from src.functions.graphics import circle_gradient_key, default_gradient

localEnv = platform.system()
userPath = Path(os.path.expanduser("~"))
if localEnv == "Windows":
    boxPath = userPath / "Box"
else:
    boxPath = userPath / "Library/CloudStorage/Box-Box"
DATA_ROOT = boxPath / "Brunner Lab/DATA/SCAN_Mayo"

# SUBJECT = "DSMC003"
SUBJECT = "BJH041"
SESSION = 'pre_ablation'
# SESSION = "aggregate_day2_ipsi"
# SESSION = "aggregate_allContra"

if SESSION.find('imagery')>-1:
    print('Motor Imagery Session')
    EPOCH_EMG = False
else:
    EPOCH_EMG = True


PLOT_SHARED_REPRESENTATION = True
# PLOT_SOMATOTOPIC_TUNING = True
# PLOT_SIGNIFICANT_CHANNELS = True
# PLOT_INTEREFFECTOR_CHANNELS = True
PLOT_NON_SPECIFIC_CHANNELS = True
PLOT_PATIENT_SCAN_ROI = True
# EXPORT_TRAJECTORY_MOTOR_MAPS = True

PLOT_SHARED_REPRESENTATION = False
PLOT_SOMATOTOPIC_TUNING = False
PLOT_SIGNIFICANT_CHANNELS = False
PLOT_INTEREFFECTOR_CHANNELS = False
# PLOT_NON_SPECIFIC_CHANNELS = False
# PLOT_PATIENT_SCAN_ROI = False
EXPORT_TRAJECTORY_MOTOR_MAPS = False

SEGMENTATION_DIR = userPath / 'Documents' / 'NCAN' / 'patients' / SUBJECT / 'segmentation'
ELECTRODE_DIR = SEGMENTATION_DIR.parent / 'electrodes_renamed'
if not os.path.exists(ELECTRODE_DIR):
    ELECTRODE_DIR = SEGMENTATION_DIR.parent / 'electrodes_clean'
if not os.path.exists(ELECTRODE_DIR):
    ELECTRODE_DIR = SEGMENTATION_DIR.parent / 'electrodes'
    
FLATMAP_FILETREE = None
OUTPUT_DIR = DATA_ROOT / SUBJECT / f'motormaps_{SESSION}'

ATLAS_RESOLUTION = "32k"
ATLAS_SPHERE_NAME = "sphere.reg.surf.gii"
# GAMMA_RANGE = [65, 115]
GAMMA_RANGE = [70, 170]
REREFERENCE = "bipolar"
LOAD_ANALYSIS_DATA = True
RUN_ANALYSIS_SAVE = False
ALPHA = 0.05
POINT_SIZE = 120.0
SURFACE_VIEW_ANGLE_DEGREES = 30
BIPOLAR_ELECTRODES = REREFERENCE.lower().find("bip") > -1
REMOVE_TRAJECTORIES: list[str] = []

FLATMAP_XLIM = [-100, 100]
FLATMAP_YLIM = [-105, 170]

OPTIONAL_CIFTI_ROIS: dict[str, Path] = {}
OPTIONAL_LABEL_ROIS: dict[str, Path] = {}
ROI_COLORS: dict[str, tuple[float, float, float]] = {}

PATIENT_SCAN_ROIS: dict[str, Path] = {
    "BJH041": (
        boxPath
        / "Brunner Lab/patients/BJH041/Freesurfer&Workbench/MSC18_SCANROIs.dtseries.nii"
    ),
}
PATIENT_SCAN_ROI_KEY = "patient_SCAN_ROI"

def clean_channel_name(channel: str) -> str:
    return channel.replace("_", "")


def build_flatmap() -> projectAtlas:
    atlas: Atlas = Atlas.fs_LR_from_fsav(ATLAS_RESOLUTION)
    atlas.pt_sphere_name = ATLAS_SPHERE_NAME

    flatmap = projectAtlas(
        segmentation_dir=SEGMENTATION_DIR,
        atlas=atlas,
        process_fs=False,
        process_gifti=False,
        buildFileTree=FLATMAP_FILETREE,
    )

    if BIPOLAR_ELECTRODES:
        flatmap.project_bipolar_electrodes(ELECTRODE_DIR)
    else:
        flatmap.project_electrodes(ELECTRODE_DIR)

    for roi_key, cifti_path in OPTIONAL_CIFTI_ROIS.items():
        flatmap.load_cifti_as_ROI(str(cifti_path), roi_key)
        if roi_key in ROI_COLORS:
            flatmap.update_ROI_cmap(roi_key, {roi_key: ROI_COLORS[roi_key]})

    for roi_key, label_path in OPTIONAL_LABEL_ROIS.items():
        lesion_paths = flatmap.project_freesurfer_labels(
            label_files=[str(label_path)],
            process=False,
        )
        if roi_key in lesion_paths:
            for hemi_paths in lesion_paths[roi_key].values():
                flatmap.load_binary_gifti_as_ROI(hemi_paths["fs_LR"], roi_key)
        if roi_key in ROI_COLORS:
            flatmap.update_ROI_cmap(roi_key, {roi_key: ROI_COLORS[roi_key]})

    patient_scan_roi = PATIENT_SCAN_ROIS.get(SUBJECT)
    if patient_scan_roi is not None:
        flatmap.load_cifti_as_ROI(str(patient_scan_roi), PATIENT_SCAN_ROI_KEY)
        flatmap.update_ROI_cmap(
            PATIENT_SCAN_ROI_KEY,
            {PATIENT_SCAN_ROI_KEY: (1.0, 1.0, 1.0)},
        )

    return flatmap


def flat_electrode_dataframe(flatmap: projectAtlas) -> pd.DataFrame:
    rows = []
    for hemi in ["lh", "rh"]:
        electrodes = flatmap.load_flat_electrodes(hemi, BIPOLAR_ELECTRODES)
        for name, values in electrodes.items():
            rows.append(
                {
                    "names": clean_channel_name(name),
                    "source_name": name,
                    "hemi": hemi,
                    "flat_x": values["flatcoords"][0],
                    "flat_y": values["flatcoords"][1],
                    "vertex": values.get("vert"),
                    "distance": values.get("dist"),
                    "region": values.get("region"),
                }
            )
    return pd.DataFrame(rows)


def make_effect_plot_df(
    flatmap: projectAtlas,
    effect_df: pd.DataFrame,
) -> pd.DataFrame:
    electrode_df = flat_electrode_dataframe(flatmap)

    effect_df = effect_df.copy()
    effect_df["names"] = effect_df["names"].map(clean_channel_name)
    merged = effect_df.merge(electrode_df, on="names", how="inner")
    if merged.empty:
        missing = sorted(set(effect_df["names"]) - set(electrode_df["names"]))
        print(f"No electrode matches for {len(missing)} channels: {missing[:20]}")
    return merged


def scale_metric_to_alpha(
    effect_df: pd.DataFrame,
    metric_column: str,
    significant_column: str | None = None,
    nonsig_alpha: float = 0.1,
    min_alpha: float = 0.4,
    max_alpha: float = 0.95,
) -> dict[str, float]:
    metric = effect_df[metric_column].astype(float)
    metric_min = float(metric.min())
    metric_max = float(metric.max())
    if np.isclose(metric_min, metric_max):
        scaled = np.ones(len(metric))
    else:
        scaled = (metric - metric_min) / (metric_max - metric_min)

    alpha_lookup = {}
    for row, frac in zip(effect_df.itertuples(index=False), scaled):
        name = clean_channel_name(getattr(row, "names"))
        if significant_column is not None and not bool(getattr(row, significant_column)):
            alpha_lookup[name] = float(nonsig_alpha)
        else:
            alpha_lookup[name] = float(min_alpha + frac * (max_alpha - min_alpha))
    return alpha_lookup


def constant_alpha_lookup(names: Iterable[str], alpha: float) -> dict[str, float]:
    return {clean_channel_name(name): alpha for name in names}


def non_specific_responder_channels(channel_classification: dict[str, str]) -> list[str]:
    non_specific_labels = {"inter", "foot-face", "hand-face", "hand-foot"}
    return [
        clean_channel_name(channel)
        for channel, label in channel_classification.items()
        if label in non_specific_labels
    ]


def metric_to_color_lookup(
    effect_df: pd.DataFrame,
    metric_column: str,
    cmap: mcolors.Colormap,
) -> dict[str, tuple[float, float, float, float]]:
    metric = effect_df[metric_column].astype(float)
    metric_min = float(metric.min())
    metric_max = float(metric.max())
    if np.isclose(metric_min, metric_max):
        scaled = np.ones(len(metric))
    else:
        scaled = (metric - metric_min) / (metric_max - metric_min)

    return {
        clean_channel_name(name): cmap(float(frac))
        for name, frac in zip(effect_df["names"].to_list(), scaled)
    }


def figure_to_rgba_array(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


def tuning_colorwheel_image(outputs: dict[str, object]) -> np.ndarray:
    angle_key = outputs["angle_key"]
    target_names = list(angle_key.keys())
    target_colors = [item["color"] for item in angle_key.values()]
    fig = circle_gradient_key(
        outputs["color_array"],
        target_names=target_names,
        target_colors=target_colors,
    )
    image = figure_to_rgba_array(fig)
    plt.close(fig)
    return image


def get_conte_inflated_surfaces() -> dict[str, Path]:
    conte_tag = "very_inflated"
    conte_root = Path("/Users/nkb/Documents/NCAN/atlases/surface_atlases/CONTE69/32k/surfaces")
    return {
        "lh": conte_root / "fs_LR.32k.L_hemi" / f"Conte69.L.{conte_tag}.32k_fs_LR.surf.gii",
        "rh": conte_root / "fs_LR.32k.R_hemi" / f"Conte69.R.{conte_tag}.32k_fs_LR.surf.gii",
    }


def load_surface_vertices(surface_path: Path) -> np.ndarray:
    surface = nib.load(str(surface_path))
    return np.asarray(surface.agg_data("pointset"))


def movement_key_lookup(effect_dict: dict) -> dict[str, str]:
    targets = {
        "hand": ["hand"],
        "foot": ["foot"],
        "face": ["face", "tongue"],
    }
    output = {}
    for target, aliases in targets.items():
        matches = [
            key for key in effect_dict
            if any(alias in key.lower() for alias in aliases)
        ]
        if len(matches) == 0:
            print(f"No movement effect found for {target}: checked {aliases}")
            continue
        output[target] = matches[0]
    return output


def movement_effect_df(effect_dict: dict, movement_key: str) -> pd.DataFrame:
    effect_df = pd.DataFrame(
        {
            "names": list(effect_dict[movement_key].keys()),
            "Effect": list(effect_dict[movement_key].values()),
        }
    )
    effect_df["names"] = effect_df["names"].map(clean_channel_name)
    return effect_df


def filter_effects_by_channels(
    effect_dict: dict,
    channel_names: Iterable[str],
) -> dict:
    normalized_channels = {clean_channel_name(name) for name in channel_names}
    return {
        movement: {
            channel: effect
            for channel, effect in channel_effects.items()
            if clean_channel_name(channel) in normalized_channels
        }
        for movement, channel_effects in effect_dict.items()
    }


def filename_safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")


def effect_color_alpha_lookup(
    effect_df: pd.DataFrame,
    max_abs_effect: float,
    cmap: mcolors.Colormap = plt.cm.coolwarm,
    min_alpha: float = 0.25,
    max_alpha: float = 0.95,
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float]]:
    if np.isclose(max_abs_effect, 0):
        max_abs_effect = 1.0

    norm = mcolors.Normalize(vmin=-max_abs_effect, vmax=max_abs_effect)
    color_lookup = {
        row.names: cmap(norm(float(row.Effect)))
        for row in effect_df.itertuples(index=False)
    }
    alpha_lookup = {
        row.names: float(min_alpha + (abs(float(row.Effect)) / max_abs_effect) * (max_alpha - min_alpha))
        for row in effect_df.itertuples(index=False)
    }
    return color_lookup, alpha_lookup


def plot_effect_flatmaps(
    flatmap: projectAtlas,
    effect_df: pd.DataFrame,
    outdir: Path,
    stem: str,
    title: str,
    color_lookup: dict[str, tuple[float, float, float] | tuple[float, float, float, float]],
    alpha_lookup: dict[str, float],
    roi_keys: Iterable[str] | None = None,
    roi_opacity: float = 0.35,
    center_image: np.ndarray | None = None,
) -> None:
    plot_df = make_effect_plot_df(flatmap, effect_df)
    plot_df["color"] = plot_df["names"].map(color_lookup)
    plot_df["alpha"] = plot_df["names"].map(alpha_lookup)
    plot_df = plot_df.dropna(subset=["color", "alpha"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    side_map = [("L", "lh"), ("R", "rh")]

    for ax, (side, hemi) in zip(axes, side_map):
        # flatmap.flatmap_plot(side, ["S_central", "G_precentral"], legend=False, ax=ax)
        flatmap.flatmap_plot(side, annot=False, legend=False, ax=ax)

        if roi_keys is not None:
            for roi_key in roi_keys:
                flatmap.flatplot_additional_ROI(
                    roi_key,
                    side,
                    ax=ax,
                    showLegend=False,
                    opacity=roi_opacity,
                )

        hemi_df = plot_df.loc[plot_df["hemi"] == hemi].copy()
        if not hemi_df.empty:
            rgba_colors = [
                mcolors.to_rgba(color, alpha=alpha)
                for color, alpha in zip(hemi_df["color"], hemi_df["alpha"])
            ]
            ax.scatter(
                hemi_df["flat_x"].to_numpy(),
                hemi_df["flat_y"].to_numpy(),
                c=rgba_colors,
                s=POINT_SIZE,
                zorder=10,
            )
            print(
                f"{hemi}: {len(hemi_df)} effect electrodes mapped "
                f"({len(plot_df.loc[plot_df['hemi'] == hemi])} available)"
            )

        ax.set_xlim(FLATMAP_XLIM)
        ax.set_ylim(FLATMAP_YLIM)
        ax.set_title(f"{title} {side}")

    if center_image is not None:
        center_ax = fig.add_axes([0.455, 0.35, 0.09, 0.28])
        center_ax.imshow(center_image)
        center_ax.axis("off")

    fig.subplots_adjust(
        left=0.05,
        right=0.98,
        bottom=0.06,
        top=0.9,
        wspace=0.16 if center_image is not None else 0.08,
    )
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_movement_effect_triptych(
    flatmap: projectAtlas,
    effect_dict: dict,
    outdir: Path,
    stem: str,
    roi_keys: Iterable[str] | None = None,
) -> None:
    movement_lookup = movement_key_lookup(effect_dict)
    movement_order = ["hand", "foot", "face"]
    effect_dfs = {
        movement: movement_effect_df(effect_dict, movement_key)
        for movement, movement_key in movement_lookup.items()
    }
    if len(effect_dfs) == 0:
        print("No movement effects available for triptych plot")
        return

    nonempty_effect_dfs = [df for df in effect_dfs.values() if not df.empty]
    if len(nonempty_effect_dfs) == 0:
        print("Movement effects are empty for triptych plot")
        return

    max_abs_effect = max(
        float(df["Effect"].abs().max())
        for df in nonempty_effect_dfs
    )

    for side, hemi in [("L", "lh"), ("R", "rh")]:
        fig, axes = plt.subplots(1, 3, figsize=(21, 7), squeeze=False)
        axes = axes.ravel()

        for ax, movement in zip(axes, movement_order):
            if movement not in effect_dfs:
                ax.axis("off")
                ax.set_title(movement.title())
                continue

            effect_df = effect_dfs[movement]
            color_lookup, alpha_lookup = effect_color_alpha_lookup(effect_df, max_abs_effect)
            plot_df = make_effect_plot_df(flatmap, effect_df)
            plot_df["color"] = plot_df["names"].map(color_lookup)
            plot_df["alpha"] = plot_df["names"].map(alpha_lookup)
            plot_df = plot_df.dropna(subset=["color", "alpha"])

            # flatmap.flatmap_plot(side, ["S_central", "G_precentral"], legend=False, ax=ax)
            flatmap.flatmap_plot(side, annot=False, legend=False, ax=ax)
            if roi_keys is not None:
                for roi_key in roi_keys:
                    flatmap.flatplot_additional_ROI(roi_key, side, ax=ax, showLegend=False, opacity=0.25)

            hemi_df = plot_df.loc[plot_df["hemi"] == hemi].copy()
            if not hemi_df.empty:
                rgba_colors = [
                    mcolors.to_rgba(color, alpha=alpha)
                    for color, alpha in zip(hemi_df["color"], hemi_df["alpha"])
                ]
                ax.scatter(
                    hemi_df["flat_x"].to_numpy(),
                    hemi_df["flat_y"].to_numpy(),
                    c=rgba_colors,
                    s=POINT_SIZE,
                    zorder=10,
                )

            ax.set_xlim(FLATMAP_XLIM)
            ax.set_ylim(FLATMAP_YLIM)
            ax.set_title(movement.title())
            ax.text(0.02, 0.95, side, transform=ax.transAxes, va="top", ha="left")

        scalar_map = plt.cm.ScalarMappable(
            norm=mcolors.Normalize(vmin=-max_abs_effect, vmax=max_abs_effect),
            cmap=plt.cm.coolwarm,
        )
        fig.subplots_adjust(left=0.04, right=0.88, bottom=0.08, top=0.9, wspace=0.02)
        cbar_ax = fig.add_axes([0.91, 0.18, 0.015, 0.64])
        fig.colorbar(scalar_map, cax=cbar_ax, label="Effect (r^2)")
        outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(outdir / f"{stem}_{hemi}.png", dpi=300, bbox_inches="tight")
        fig.savefig(outdir / f"{stem}_{hemi}.svg", bbox_inches="tight")
        plt.tight_layout()
        plt.close(fig)


def add_surface_effect_electrodes(
    plotter: pv.Plotter,
    vertices: np.ndarray,
    hemi_df: pd.DataFrame,
) -> None:
    if hemi_df.empty:
        return

    coords = vertices[hemi_df["vertex"].to_numpy(dtype=int)]
    rgba_colors = [
        mcolors.to_rgba(color, alpha=max(float(alpha), 0.75))
        for color, alpha in zip(hemi_df["color"], hemi_df["alpha"])
    ]
    poly = pv.PolyData(coords)
    poly["rgba"] = np.asarray(rgba_colors)
    plotter.add_mesh(
        poly,
        scalars="rgba",
        rgba=True,
        render_points_as_spheres=True,
        point_size=POINT_SIZE / 2,
    )


def surface_view_vector(hemi: str) -> tuple[float, float, float]:
    """Return a lateral view tilted toward the anterior and superior surfaces."""
    angle = np.deg2rad(SURFACE_VIEW_ANGLE_DEGREES)
    lateral = np.cos(angle) * np.cos(angle)
    anterior = np.cos(angle) * np.sin(angle)
    superior = np.sin(angle)
    return (-lateral if hemi == "lh" else lateral, anterior, superior)


def plot_movement_effect_inflated_surfaces(
    flatmap: projectAtlas,
    effect_dict: dict,
    outdir: Path,
    stem: str,
    roi_keys: Iterable[str] | None = None,
) -> None:
    movement_lookup = movement_key_lookup(effect_dict)
    movement_order = ["hand", "foot", "face"]
    effect_dfs = {
        movement: movement_effect_df(effect_dict, movement_key)
        for movement, movement_key in movement_lookup.items()
    }
    if len(effect_dfs) == 0:
        print("No movement effects available for inflated surface plot")
        return

    nonempty_effect_dfs = [df for df in effect_dfs.values() if not df.empty]
    if len(nonempty_effect_dfs) == 0:
        print("Movement effects are empty for inflated surface plot")
        return

    max_abs_effect = max(float(df["Effect"].abs().max()) for df in nonempty_effect_dfs)
    conte_surfaces = get_conte_inflated_surfaces()
    flatmap.set_plotter_surfaces(conte_surfaces)
    surface_vertices = {
        hemi: load_surface_vertices(surface_path)
        for hemi, surface_path in conte_surfaces.items()
    }

    for hemi in ("lh", "rh"):
        view_vector = surface_view_vector(hemi)
        plotter = pv.Plotter(shape=(1, 3), window_size=(2700, 900), off_screen=True)

        for col, movement in enumerate(movement_order):
            plotter.subplot(0, col)
            if movement not in effect_dfs:
                plotter.add_text(movement.title(), font_size=14)
                plotter.view_vector(view_vector)
                continue

            effect_df = effect_dfs[movement]
            color_lookup, alpha_lookup = effect_color_alpha_lookup(effect_df, max_abs_effect)
            plot_df = make_effect_plot_df(flatmap, effect_df)
            plot_df["color"] = plot_df["names"].map(color_lookup)
            plot_df["alpha"] = plot_df["names"].map(alpha_lookup)
            plot_df = plot_df.dropna(subset=["color", "alpha"])

            flatmap.generic_surface_plot(hemi, ax=plotter)
            if roi_keys is not None:
                for roi_key in roi_keys:
                    flatmap.surfaceplot_additional_ROI(roi_key, hemi, ax=plotter, roi_opacity=0.25)

            hemi_df = plot_df.loc[plot_df["hemi"] == hemi].copy()
            add_surface_effect_electrodes(plotter, surface_vertices[hemi], hemi_df)
            plotter.add_text(movement.title(), font_size=14)
            plotter.view_vector(view_vector)

        outdir.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(outdir / f"{stem}_{hemi}_inflated_lateral.png"), scale=3)
        plotter.save_graphic(outdir / f"{stem}_{hemi}_inflated_lateral.svg")
        plotter.close()


def export_motor_maps_by_trajectory(
    flatmap: projectAtlas,
    effect_dict: dict,
    trajectory_channels: dict[str, dict],
    outdir: Path,
    stem: str,
    roi_keys: Iterable[str] | None = None,
) -> None:
    for trajectory, channels in sorted(trajectory_channels.items()):
        trajectory_effects = filter_effects_by_channels(effect_dict, channels.keys())
        if not any(trajectory_effects.values()):
            print(f"No movement effects available for trajectory {trajectory}")
            continue

        trajectory_label = filename_safe_label(trajectory)
        trajectory_outdir = outdir / trajectory_label
        trajectory_stem = f"{stem}_{trajectory_label}"
        plot_movement_effect_triptych(
            flatmap=flatmap,
            effect_dict=trajectory_effects,
            outdir=trajectory_outdir,
            stem=trajectory_stem,
            roi_keys=roi_keys,
        )
        plot_movement_effect_inflated_surfaces(
            flatmap=flatmap,
            effect_dict=trajectory_effects,
            outdir=trajectory_outdir,
            stem=trajectory_stem,
            roi_keys=roi_keys,
        )


def run_pipeline() -> dict[str, object]:
    analysis = SCAN_SingleSessionAnalysis(
        DATA_ROOT,
        SUBJECT,
        SESSION,
        remove_trajectories=REMOVE_TRAJECTORIES,
        load=LOAD_ANALYSIS_DATA,
        plot_stimuli=False,
        gammaRange=GAMMA_RANGE,
        refType=REREFERENCE,
        epoch_by_movement=EPOCH_EMG
    )
    r_sq, p_vals, u_res, d_res, roc_res = analysis.task_power_analysis(save=RUN_ANALYSIS_SAVE)
    sig_chans, nonsig_chans, channel_descriptions = analysis.returnSignificantLocations(
        p_vals,
        alpha=ALPHA,
    )
    tuning_colors, _ = default_gradient(1)
    tuning, chan_tuning_colors, angle_key, color_array = analysis.somatotopic_tuning(
        r_sq,
        tuning_colors=tuning_colors,
        plotCMAP=True,
    )
    shared_rep = analysis.shared_representation(r_sq, sig_chans)
    intereffectors, channel_classification, nonspecifics = analysis.parse_results_for_triple_responders(
        r_sq,
        sig_chans,
        save=False,
        label="significant",
        thresh=0.1,
        comparison="",
    )

    return {
        "analysis": analysis,
        "r_sq": r_sq,
        "p_vals": p_vals,
        "u_res": u_res,
        "d_res": d_res,
        "roc_res": roc_res,
        "sig_chans": sig_chans,
        "nonsig_chans": nonsig_chans,
        "channel_descriptions": channel_descriptions,
        "tuning": tuning,
        "chan_tuning_colors": chan_tuning_colors,
        "angle_key": angle_key,
        "color_array": color_array,
        "shared_rep": shared_rep,
        "intereffectors": intereffectors,
        "channel_classification": channel_classification,
        "nonspecifics": nonspecifics,
    }


def main() -> None:
    flatmap = build_flatmap()
    outputs = run_pipeline()
    roi_keys = list(OPTIONAL_CIFTI_ROIS.keys()) + list(OPTIONAL_LABEL_ROIS.keys())
    colorwheel_image = tuning_colorwheel_image(outputs)

    plot_movement_effect_triptych(
        flatmap=flatmap,
        effect_dict=outputs["r_sq"],
        outdir=OUTPUT_DIR / "movement_effects",
        stem=f"{SUBJECT}_{SESSION}_hand_foot_face_effects",
        roi_keys=roi_keys,
    )
    plot_movement_effect_inflated_surfaces(
        flatmap=flatmap,
        effect_dict=outputs["r_sq"],
        outdir=OUTPUT_DIR / "movement_effects",
        stem=f"{SUBJECT}_{SESSION}_hand_foot_face_effects",
        roi_keys=roi_keys,
    )

    if EXPORT_TRAJECTORY_MOTOR_MAPS:
        analysis = outputs["analysis"]
        export_motor_maps_by_trajectory(
            flatmap=flatmap,
            effect_dict=outputs["r_sq"],
            trajectory_channels=analysis.data["sEEG"],
            outdir=OUTPUT_DIR / "movement_effects_by_trajectory",
            stem=f"{SUBJECT}_{SESSION}_hand_foot_face_effects",
            roi_keys=roi_keys,
        )

    if PLOT_SHARED_REPRESENTATION:
        shared_rep = outputs["shared_rep"].rename(columns={"channel": "names"})
        plot_effect_flatmaps(
            flatmap=flatmap,
            effect_df=shared_rep,
            outdir=OUTPUT_DIR / "shared_representation",
            stem=f"{SUBJECT}_{SESSION}_shared_representation",
            title="Shared Representation",
            color_lookup=metric_to_color_lookup(shared_rep, "Shared Rep", plt.cm.viridis),
            alpha_lookup=scale_metric_to_alpha(shared_rep, "Shared Rep", "Significant"),
            roi_keys=roi_keys,
            center_image=colorwheel_image,
        )

    if PLOT_SOMATOTOPIC_TUNING:
        tuning = outputs["tuning"].rename(columns={"channel": "names"})
        shared_rep = outputs["shared_rep"].rename(columns={"channel": "names"})
        tuning_plot_df = tuning.merge(
            shared_rep[["names", "Shared Rep", "Significant"]],
            on="names",
            how="left",
        )
        chan_tuning_colors = outputs["chan_tuning_colors"]
        tuning_color_lookup = {
            clean_channel_name(row.names): chan_tuning_colors[row.names]
            for row in tuning_plot_df.itertuples(index=False)
            if row.names in chan_tuning_colors
        }
        plot_effect_flatmaps(
            flatmap=flatmap,
            effect_df=tuning_plot_df,
            outdir=OUTPUT_DIR / "somatotopic_tuning",
            stem=f"{SUBJECT}_{SESSION}_somatotopic_tuning",
            title="Somatotopic Tuning",
            color_lookup=tuning_color_lookup,
            alpha_lookup=scale_metric_to_alpha(tuning_plot_df, "Shared Rep", "Significant"),
            roi_keys=roi_keys,
            center_image=colorwheel_image,
        )

        angle_key = outputs["angle_key"]
        target_names = list(angle_key.keys())
        target_colors = [item["color"] for item in angle_key.values()]
        fig = circle_gradient_key(outputs["color_array"], target_names=target_names, target_colors=target_colors)
        outdir = OUTPUT_DIR / "somatotopic_tuning"
        outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(outdir / f"{SUBJECT}_{SESSION}_tuning_colorwheel.svg", bbox_inches="tight")
        plt.close(fig)

    if PLOT_SIGNIFICANT_CHANNELS:
        sig_chans = [clean_channel_name(channel) for channel in outputs["sig_chans"]]
        sig_df = pd.DataFrame({"names": sig_chans})
        sig_color = (0.86, 0.12, 0.16)
        plot_effect_flatmaps(
            flatmap=flatmap,
            effect_df=sig_df,
            outdir=OUTPUT_DIR / "significant_channels",
            stem=f"{SUBJECT}_{SESSION}_significant_channels",
            title="Significant Channels",
            color_lookup={name: sig_color for name in sig_chans},
            alpha_lookup=constant_alpha_lookup(sig_chans, 0.95),
            roi_keys=roi_keys,
        )

    if PLOT_INTEREFFECTOR_CHANNELS:
        intereffectors = [clean_channel_name(channel) for channel in outputs["intereffectors"]]
        rma_df = pd.DataFrame({"names": intereffectors})
        rma_color = (0.0, 0.62, 0.74)
        plot_effect_flatmaps(
            flatmap=flatmap,
            effect_df=rma_df,
            outdir=OUTPUT_DIR / "multi_effector_channels",
            stem=f"{SUBJECT}_{SESSION}_multi_effector_channels",
            title="Multi-Effector Channels",
            color_lookup={name: rma_color for name in intereffectors},
            alpha_lookup=constant_alpha_lookup(intereffectors, 0.95),
            roi_keys=roi_keys,
        )
        
    if PLOT_NON_SPECIFIC_CHANNELS:
        non_specific_channels = non_specific_responder_channels(outputs["channel_classification"])
        non_specific_df = pd.DataFrame({"names": non_specific_channels})
        non_specific_color = (0.58, 0.16, 0.82)
        plot_effect_flatmaps(
            flatmap=flatmap,
            effect_df=non_specific_df,
            outdir=OUTPUT_DIR / "non_specific_channels",
            stem=f"{SUBJECT}_{SESSION}_non_specific_channels",
            title="Non-Specific Channels",
            color_lookup={name: non_specific_color for name in non_specific_channels},
            alpha_lookup=constant_alpha_lookup(non_specific_channels, 0.95),
            roi_keys=roi_keys,
        )

        if PLOT_PATIENT_SCAN_ROI and SUBJECT in PATIENT_SCAN_ROIS:
            print('exporting SCAN maps')
            plot_effect_flatmaps(
                flatmap=flatmap,
                effect_df=non_specific_df,
                outdir=OUTPUT_DIR / "non_specific_channels" / "patient_SCAN_ROI",
                stem=f"{SUBJECT}_{SESSION}_non_specific_channels_with_SCAN_ROI",
                title="Non-Specific Channels with Patient SCAN ROI",
                color_lookup={name: non_specific_color for name in non_specific_channels},
                alpha_lookup=constant_alpha_lookup(non_specific_channels, 0.95),
                roi_keys=[PATIENT_SCAN_ROI_KEY],
                roi_opacity=1.0,
            )


if __name__ == "__main__":
    main()

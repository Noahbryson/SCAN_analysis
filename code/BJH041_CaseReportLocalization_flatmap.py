import glob
import os
import platform
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable

electrosurf_root = Path(__file__).resolve().parents[2] / "ElectroSurf"
if (electrosurf_root / "electrosurf").is_dir():
    sys.path.insert(0, str(electrosurf_root))

from electrosurf._response_field_rendering import SIGNIFICANCE_CMAP, TUNING_PALETTE
from electrosurf.somatotopic import TUNING_ANGLES, activation_weighted_tuning_rgba
from electrosurf.surface_projection import Atlas, projectAtlas
from _response_field_inputs import NEGLOGP_COLUMNS, load_response_columns
from response_field_defaults import P_THRESHOLD, RADIUS, SIGMA
from src.SCAN_SingleSessionAnalysis import SCAN_SingleSessionAnalysis
from src.functions.graphics import circle_gradient_key, default_gradient
from src.modules.colorOps import colorOps


localEnv = platform.system()
userPath = Path(os.path.expanduser("~"))
if localEnv == "Windows":
    boxPath = userPath / "Box"
else:
    boxPath = userPath / "Library/CloudStorage/Box-Box"
dataPath = boxPath / "Brunner Lab/DATA/SCAN_Mayo"

SUBJECT = "BJH041"
GAMMA_RANGE = [70, 170]
SESSION = "pre_ablation"
atlas_res = "32k"
SCAN_ROI = (
    boxPath
    / "Brunner Lab/patients/BJH041/Freesurfer&Workbench/MSC18_SCANROIs.dtseries.nii"
)
lookup_keys = ["interop_RFA_FLAIR", "LITT"]
og_ablation_keys = ["RF_Volume", "RF_edema", "RF_M12-14", "RF_L14-16"]
RF_color = mcolors.to_rgb(r"#FFDA03")
flatmap_xlim = [-80, 80]
flatmap_ylim = [-105, 170]
point_size = 120.0
RESPONSE_EFFECTS = ("hand", "foot", "face")
MOVEMENTS = {"hand": "Hand", "foot": "Foot", "face": "Tongue"}

laplacian = False
bipolar = True
loadData = False
save = True
save_figures = True

if bipolar:
    reref = "bipolar"
elif laplacian:
    reref = "laplacian"
else:
    reref = "common"


def build_subject_flatmap(subject_id: str) -> tuple[projectAtlas, str | None, list[str]]:
    atlas: Atlas = Atlas.fs_LR_from_fsav(atlas_res)
    atlas.pt_sphere_name = "sphere.reg.surf.gii"
    subject_root = userPath / "Documents/NCAN/patients" / subject_id
    label_path = subject_root / "imaging/labels"
    pattern = glob.glob(str(label_path / "*RF*")) + glob.glob(str(label_path / "*LITT*"))
    filetree = boxPath / subject_id

    flatmap = projectAtlas(
        subject_root / "segmentation",
        atlas=atlas,
        process_fs=False,
        process_gifti=False,
        buildFileTree=filetree,
        correct_affine=False,
    )
    lesion_paths = flatmap.project_freesurfer_labels(label_files=pattern, process=False)
    target_key = None
    if lesion_paths:
        target_matches = [key for key in lesion_paths for tag in lookup_keys if tag in key]
        if target_matches:
            target_key = target_matches[0]
            for hemi_paths in lesion_paths[target_key].values():
                flatmap.load_binary_gifti_as_ROI(hemi_paths["fs_LR"], target_key)
            flatmap.update_ROI_cmap(target_key, {target_key: RF_color})
    other_lesion_keys = [
        key
        for key in lesion_paths
        if key != target_key and any(tag in key for tag in og_ablation_keys)
    ]
    for lesion_key in other_lesion_keys:
        for hemi_paths in lesion_paths[lesion_key].values():
            flatmap.load_binary_gifti_as_ROI(hemi_paths["fs_LR"], lesion_key)
        flatmap.update_ROI_cmap(lesion_key, {lesion_key: (0.6, 0.6, 0.6)})

    flatmap.load_cifti_as_ROI(str(SCAN_ROI), "SCAN")
    flatmap.update_ROI_cmap("SCAN", {"SCAN": (1, 1, 1)})
    return flatmap, target_key, other_lesion_keys


def load_projected_contacts(flatmap: projectAtlas) -> pd.DataFrame:
    """Read subject electrode projections and retain their on-disk names for plotting."""
    rows = []
    for hemi in ("lh", "rh"):
        try:
            projections = flatmap.load_flat_electrodes(hemi, bipolar=bipolar)
        except FileNotFoundError as error:
            print(f"Skipping {hemi}: {error}")
            continue
        for source_name, projection in projections.items():
            rows.append({
                "names": source_name.replace("_", ""),
                "source_name": source_name,
                "hemi": hemi,
                "vert": projection["vert"],
            })
    if not rows:
        raise FileNotFoundError(f"No projected contacts under {flatmap.resamp_root}")
    return pd.DataFrame(rows)


def make_effect_plot_df(
    electrode_df: pd.DataFrame,
    effect_df: pd.DataFrame,
    color_lookup: dict[str, tuple[float, float, float] | tuple[float, float, float, float]],
    alpha_lookup: dict[str, float],
) -> pd.DataFrame:
    effect_df = effect_df.assign(
        color=effect_df["names"].map(color_lookup),
        alpha=effect_df["names"].map(alpha_lookup),
        names=effect_df["names"].str.replace("_", "", regex=False),
    )
    return effect_df.dropna(subset=["color", "alpha"]).merge(electrode_df, on="names")


def scale_metric_to_alpha(
    effect_df: pd.DataFrame,
    metric_column: str,
    significant_column: str = "Significant",
    nonsig_alpha: float = 0.1,
    min_sig_alpha: float = 0.4,
    max_sig_alpha: float = 0.95,
) -> dict[str, float]:
    metric = effect_df[metric_column].astype(float)
    metric_min = float(metric.min())
    metric_max = float(metric.max())
    if np.isclose(metric_min, metric_max):
        scaled = np.ones(len(metric))
    else:
        scaled = (metric - metric_min) / (metric_max - metric_min)
    out: dict[str, float] = {}
    for row, frac in zip(effect_df.itertuples(index=False), scaled):
        is_sig = bool(getattr(row, significant_column))
        if is_sig:
            out[getattr(row, "names")] = float(min_sig_alpha + frac * (max_sig_alpha - min_sig_alpha))
        else:
            out[getattr(row, "names")] = float(nonsig_alpha)
    return out


def constant_alpha_lookup(names: list[str], alpha: float) -> dict[str, float]:
    return {name: alpha for name in names}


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
        name: cmap(float(frac))
        for name, frac in zip(effect_df["names"].to_list(), scaled)
    }


def build_response_fields(
    flatmap: projectAtlas,
    electrode_df: pd.DataFrame,
    effects: dict[str, dict[str, float]],
    pvalues: dict[str, dict[str, float]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Map signed effects and within-session BH-adjusted significance to the surface."""
    movement_effects = {movement: effect for effect, movement in MOVEMENTS.items()}
    effect_names = {
        f"{name}_r-sq": movement_effects[movement]
        for name in effects
        if (movement := name.rsplit("_", 1)[-1]) in movement_effects
    }
    export = pd.concat(
        [pd.DataFrame(effects).add_suffix("_r-sq"), pd.DataFrame(pvalues).add_suffix("_p")],
        axis=1,
    )
    response_df = load_response_columns(export, effect_names, correct_fdr=True)
    response_df.index = response_df.index.str.replace("_", "", regex=False)
    response_df = response_df.rename_axis("names").reset_index()
    localized = response_df.merge(electrode_df, on="names")
    complete = np.isfinite(localized[list(RESPONSE_EFFECTS)].to_numpy(dtype=float)).all(axis=1)
    if not complete.any():
        raise ValueError("No projected contacts matched all three response effects.")

    kernel = flatmap.build_response_field_kernel(localized.loc[complete], sigma=SIGMA, radius=RADIUS)
    hemispheres = flatmap.aggregate_subject_response_fields(kernel, RESPONSE_EFFECTS)
    rsq = {
        hemi: np.stack([result["fields"][effect][0] for effect in RESPONSE_EFFECTS])
        for hemi, result in hemispheres.items()
        if len(result["subjects"])
    }
    significance = flatmap.subject_significance_fields(
        kernel, NEGLOGP_COLUMNS, RESPONSE_EFFECTS, p_threshold=P_THRESHOLD
    )
    neglogp = {
        hemi: np.stack([result["fields"][effect] for effect in RESPONSE_EFFECTS])
        for hemi, result in significance.items()
    }
    return rsq, neglogp


def plot_response_field_flatmap(
    flatmap: projectAtlas,
    fields: dict[str, np.ndarray],
    outdir: Path,
    stem: str,
    title: str,
    *,
    scalar_range: tuple[float, float] = (-1, 1),
    scalar_cmap: str | mcolors.Colormap = "RdBu_r",
    scalar_label: str | None = None,
) -> None:
    """Plot bilateral response fields with the subject-specific SCAN ROI on top."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (side, hemi) in zip(axes, (("L", "lh"), ("R", "rh"))):
        flatmap.flatmap_plot(side, ["S_central", "G_precentral"], legend=False, ax=ax)
        # Rasterize sulcal shading while keeping ROI boundaries and labels as vectors.
        ax.set_rasterization_zorder(1)
        if hemi in fields:
            existing_collections = len(ax.collections)
            flatmap.flatplot_response_field(
                side, fields[hemi], ax=ax, scalar_range=scalar_range, scalar_cmap=scalar_cmap
            )
            for collection in ax.collections[existing_collections:]:
                collection.set_rasterized(True)
                collection.set_zorder(4)
        existing_collections = len(ax.collections)
        flatmap.flatplot_additional_ROI(
            "SCAN", side, ax=ax, showLegend=False, outline=True, opacity=1.0
        )
        for collection in ax.collections[existing_collections:]:
            collection.set_zorder(6)
        ax.set_xlim(flatmap_xlim)
        ax.set_ylim(flatmap_ylim)
        ax.set_title(f"{title} {side}")

    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.06, top=0.9, wspace=0.08)
    if scalar_label is not None:
        fig.colorbar(
            ScalarMappable(norm=mcolors.Normalize(*scalar_range), cmap=scalar_cmap),
            ax=axes, orientation="horizontal", shrink=0.45, pad=0.06, label=scalar_label,
        )
    outdir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(outdir / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_response_field_flatmaps(
    flatmap: projectAtlas,
    rsq: dict[str, np.ndarray],
    neglogp: dict[str, np.ndarray],
    outdir: Path,
) -> None:
    """Export aggregate tuning and bilateral scalar maps for the three movements."""
    tuning = {hemi: activation_weighted_tuning_rgba(values, TUNING_PALETTE) for hemi, values in rsq.items()}
    plot_response_field_flatmap(
        flatmap, tuning, outdir, "somatotopic_response_field_SCAN", "Somatotopic Response Field"
    )
    fig = circle_gradient_key(
        TUNING_PALETTE,
        target_names=["Hand", "Foot", "Tongue"],
        target_colors=[TUNING_PALETTE[angle * len(TUNING_PALETTE) // 360] for angle in TUNING_ANGLES],
    )
    fig.savefig(outdir / "colorwheel.svg", format="svg")
    plt.close(fig)

    score_max = max(
        (float(scores[np.isfinite(scores)].max(initial=0)) for scores in neglogp.values()),
        default=0.0,
    ) or 1.0
    for index, effect in enumerate(RESPONSE_EFFECTS):
        movement = MOVEMENTS[effect]
        plot_response_field_flatmap(
            flatmap, {hemi: values[index] for hemi, values in rsq.items()}, outdir / "r-sq",
            f"response_{movement.lower()}_flatmap_SCAN", movement, scalar_label="Signed R²",
        )
        plot_response_field_flatmap(
            flatmap, {hemi: values[index] for hemi, values in neglogp.items()}, outdir / "neglogp",
            f"neglogp_{movement.lower()}_flatmap_SCAN", f"{movement} significance",
            scalar_range=(0, score_max), scalar_cmap=SIGNIFICANCE_CMAP,
            scalar_label="Smoothed −log10(FDR-adjusted p)",
        )


def plot_effect_flatmaps(
    flatmap: projectAtlas,
    electrode_df: pd.DataFrame,
    effect_df: pd.DataFrame,
    outdir: Path,
    stem: str,
    title: str,
    color_lookup: dict[str, tuple[float, float, float] | tuple[float, float, float, float]],
    alpha_lookup: dict[str, float],
    target_key: str | None = None,
    other_lesion_keys: list[str] | None = None,
) -> None:
    plot_df = make_effect_plot_df(electrode_df, effect_df, color_lookup, alpha_lookup)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    side_map = [("L", "lh"), ("R", "rh")]

    for ax, (side, hemi) in zip(axes, side_map):
        flatmap.flatmap_plot(side, ["S_central", "G_precentral"], legend=False, ax=ax)
        flatmap.flatplot_additional_ROI("SCAN", side, ax=ax, showLegend=False, opacity=1.0)
        if target_key is not None:
            flatmap.flatplot_additional_ROI(target_key, side, ax=ax, showLegend=False, opacity=0.35)
        if other_lesion_keys is not None:
            for lesion_key in other_lesion_keys:
                flatmap.flatplot_additional_ROI(
                    lesion_key, side, ax=ax, showLegend=False, opacity=0.25, outline=True
                )

        hemi_df = plot_df.loc[plot_df["hemi"] == hemi].copy()
        if not hemi_df.empty:
            colors = {
                row.source_name: mcolors.to_rgba(row.color, alpha=row.alpha)
                for row in hemi_df.itertuples(index=False)
            }
            flatmap.plot_electrodes(
                ax=ax,
                hemi=hemi,
                bipolar=bipolar,
                subset=["names", list(colors)],
                color=colors,
                size=point_size,
            )
        ax.set_xlim(flatmap_xlim)
        ax.set_ylim(flatmap_ylim)
        ax.set_title(f"{title} {side}")

    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.06, top=0.9, wspace=0.08)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


bp = dataPath / SUBJECT / "brain" / "brain_cortex.mat"
flatmap, target_key, other_lesion_keys = build_subject_flatmap(SUBJECT)

a = SCAN_SingleSessionAnalysis(
    dataPath,
    SUBJECT,
    SESSION,
    remove_trajectories=["OR"],
    load=loadData,
    plot_stimuli=False,
    gammaRange=GAMMA_RANGE,
    refType=reref,
)
r_sq, p_vals, U_res, d_res, roc_res = a.task_power_analysis(save=save)
sig_chans, nonsig_chans, channel_descriptions = a.returnSignificantLocations(p_vals, alpha=0.05)
cmap_resolution = 1
tuning_colors, target_colors = default_gradient(cmap_resolution)
tuning, chan_tuning_colors, angle_key, color_array = a.somatotopic_tuning(
    r_sq, tuning_colors=tuning_colors, plotCMAP=True
)

colorLab = list(angle_key.keys())
labColor = [i["color"] for i in angle_key.values()]
t_ = [[i, j["color"]] for i, j in angle_key.items()]
t_names = [i[0] for i in t_]
t_colors = [i[1] for i in t_]

metric = r_sq
datasubset = sig_chans
shared_rep = a.shared_representation(metric, sig_chans)
intereffectors, channel_classifcation, nonspecifics = a.parse_results_for_triple_responders(
    metric, datasubset, save=save, label="significant", thresh=0.1, comparison=""
)
intereffectors = [i.replace("_", "") for i in intereffectors]
nonspecifics = [i.replace("_", "") for i in nonspecifics]

print("intereffectors")
for name in intereffectors:
    print(name)
print("','".join(intereffectors))

print("\n\nnonspecifics")
non_specific = ["inter", "foot-face", "hand-face", "hand-foot"]
multiMotor = [[i, j] for i, j in channel_classifcation.items() if j in non_specific]
targets = []
for name, label in multiMotor:
    print(name, label)
    targets.append(name)

allChans = tuning["channel"].to_list()
tuning_plot_df = tuning.rename(columns={"channel": "names"}).merge(
    shared_rep.rename(columns={"channel": "names"})[["names", "Shared Rep", "Significant"]],
    on="names",
    how="left",
)
shared_rep_plot_df = shared_rep.rename(columns={"channel": "names"})

if save_figures:
    electrode_df = load_projected_contacts(flatmap)
    figure_root = (
        boxPath
        / f"Brunner Lab/Figures/SCAN/{SUBJECT}"
    )
    os.makedirs(figure_root,exist_ok=True)
    shared_rep_path = figure_root / "shared_rep"
    tuning_path = figure_root / "tuning"
    RMA_path = figure_root / "RMA"
    response_field_path = figure_root / "response_field"
    for outdir in [shared_rep_path, tuning_path, RMA_path, response_field_path]:
        outdir.mkdir(parents=True, exist_ok=True)

    tcolor = colorOps().cmyk2rgb([4.17, 23.72, 0.06, 0])

    shared_rep_colors = metric_to_color_lookup(shared_rep_plot_df, "Shared Rep", plt.cm.viridis)
    shared_rep_alpha = scale_metric_to_alpha(shared_rep_plot_df, "Shared Rep")
    plot_effect_flatmaps(
        flatmap=flatmap,
        electrode_df=electrode_df,
        effect_df=shared_rep_plot_df,
        outdir=shared_rep_path,
        stem="shared_representation_flatmap",
        title="Shared Representation",
        color_lookup=shared_rep_colors,
        alpha_lookup=shared_rep_alpha,
        target_key=target_key,
        other_lesion_keys=other_lesion_keys,
    )

    fig = circle_gradient_key(tuning_colors, target_names=t_names, target_colors=t_colors)
    fig.savefig(tuning_path / "colorwheel.svg", format="svg")
    plt.close(fig)

    response_fields, significance_fields = build_response_fields(flatmap, electrode_df, r_sq, p_vals)
    export_response_field_flatmaps(flatmap, response_fields, significance_fields, response_field_path)

    tuning_colors_lookup = {row.names: chan_tuning_colors[row.names] for row in tuning_plot_df.itertuples(index=False)}
    tuning_alpha = scale_metric_to_alpha(tuning_plot_df, "Shared Rep")
    plot_effect_flatmaps(
        flatmap=flatmap,
        electrode_df=electrode_df,
        effect_df=tuning_plot_df,
        outdir=tuning_path,
        stem="somatotopic_tuning_flatmap",
        title="Somatotopic Tuning",
        color_lookup=tuning_colors_lookup,
        alpha_lookup=tuning_alpha,
        target_key=target_key,
        other_lesion_keys=other_lesion_keys,
    )

    rma_target_df = pd.DataFrame({"names": intereffectors})
    rma_color_lookup = {name: tcolor for name in intereffectors}
    plot_effect_flatmaps(
        flatmap=flatmap,
        electrode_df=electrode_df,
        effect_df=rma_target_df,
        outdir=RMA_path,
        stem="RMA_locs_flatmap",
        title="RMA Locations",
        color_lookup=rma_color_lookup,
        alpha_lookup=constant_alpha_lookup(intereffectors, 0.95),
        target_key=target_key,
        other_lesion_keys=other_lesion_keys,
    )

    target_rma = [name for name in intereffectors if "KL" in name]
    target_rma_df = pd.DataFrame({"names": target_rma})
    target_rma_colors = {name: chan_tuning_colors[name] for name in target_rma if name in chan_tuning_colors}
    plot_effect_flatmaps(
        flatmap=flatmap,
        electrode_df=electrode_df,
        effect_df=target_rma_df,
        outdir=RMA_path,
        stem="target_RMA_tuning_flatmap",
        title="Target RMA Tuning",
        color_lookup=target_rma_colors,
        alpha_lookup=constant_alpha_lookup(target_rma, 0.95),
        target_key=target_key,
        other_lesion_keys=other_lesion_keys,
    )

    all_rma_df = pd.DataFrame({"names": intereffectors})
    all_rma_colors = {name: chan_tuning_colors[name] for name in intereffectors if name in chan_tuning_colors}
    plot_effect_flatmaps(
        flatmap=flatmap,
        electrode_df=electrode_df,
        effect_df=all_rma_df,
        outdir=RMA_path,
        stem="RMA_tuning_flatmap",
        title="RMA Tuning",
        color_lookup=all_rma_colors,
        alpha_lookup=constant_alpha_lookup(intereffectors, 0.95),
        target_key=target_key,
        other_lesion_keys=other_lesion_keys,
    )

    print(f"Saved BJH041 flatmap figures to {figure_root}")

import argparse
import json
import subprocess
import sys
from pathlib import Path
from platform import system

import numpy as np
import pandas as pd

# Prefer the sibling ElectroSurf checkout when running from the NCAN workspace.
electrosurf_root = Path(__file__).resolve().parents[2] / 'ElectroSurf'
if (electrosurf_root / 'electrosurf').is_dir():
      sys.path.insert(0, str(electrosurf_root))

from electrosurf._response_field_rendering import (
      export_activation_figures, export_activation_giftis, export_significance_figures,
)
from electrosurf._response_field_rois import (
      SCAN_ROI_RESOLUTION, add_roi_arguments, load_scan_rois, restrict_motor_contacts,
      roi_figure_suffix, roi_output_tag,
)
from electrosurf.somatotopic import ACTIVATION_MEASURE_LABELS
from electrosurf.surface_projection import Atlas, groupAtlas
from _response_field_inputs import NEGLOGP_COLUMNS, load_response_columns
from response_field_defaults import ATLAS_RES, P_THRESHOLD, RADIUS, SCAN_ROI_FILE, SIGMA, THRESHOLD

"""User Arguments"""

userpath = Path.home()
patients_root = userpath / 'Documents/NCAN/patients'


# SIGMA = 3.5  # mm
# RADIUS = 7.0  # mm
# Signed R² compares movement with rest on a common [-1, 1] scale.
# Retain its sign and scale across subjects. Tongue movement supplies the face response.
metric = 'r-sq'
effect_names = {
      f'1_Hand_{metric}': 'hand',
      f'3_Foot_{metric}': 'foot',
      f'2_Tongue_{metric}': 'face',
}
effect_columns = ('hand', 'foot', 'face')


def default_dataroot() -> Path:
      """Return the default SCAN Mayo data directory."""
      boxpath = userpath if system() == 'Windows' else userpath / 'Library/CloudStorage/Box-Box'
      return boxpath / 'Brunner Lab/DATA/SCAN_Mayo'


parser = argparse.ArgumentParser(description='Export continuous group response fields and figures for the SCAN cohort.')
parser.add_argument(
      '--data-root', type=Path, default=default_dataroot(),
      help='Local SCAN_Mayo data directory.',
)
parser.add_argument(
      '--subjects-file', type=Path, default=None,
      help='Defaults to the runnable cohort list in the data root.',
)
parser.add_argument(
      '--out-dir', type=Path, default=None,
      help='Output base directory. Defaults to <data-root>/GroupAnalysis/ResponseFields/<metric>/group_<weighting>. '
           'Each run adds <roi-selection>/<measure>. With a custom base, per-patient kernel figures '
           'go under <out-dir>/single_subjects.',
)
parser.add_argument('--weighting', choices=('pooled', 'equal', 'partial', 'proximity', 'saturating'), default='equal')
parser.add_argument(
      '--surface-format', choices=('both', 'png', 'html'), default='both',
      help='Surface export format. HTML-only mode works without a native OpenGL context.',
)
parser.add_argument(
      '--measure', choices=tuple(ACTIVATION_MEASURE_LABELS), default='mean',
      help='Aggregate positive R² using mean (arithmetic, default), geom (geometric), or median.',
)
add_roi_arguments(parser)
args = parser.parse_args()
if args.scan and ATLAS_RES != SCAN_ROI_RESOLUTION:
      parser.error(f'--SCAN requires the {SCAN_ROI_RESOLUTION} atlas (configured atlas: {ATLAS_RES}).')
dataroot = args.data_root
subjects_file = args.subjects_file or dataroot / 'subjects_runnable.json'
if args.subjects_file is None and not subjects_file.exists():
      subjects_file = dataroot / 'subjects_runable.json'

"""Load task power exports"""

with subjects_file.open() as fp:
      subjects_info = json.load(fp)
subject_sessions = list(dict.fromkeys(zip(subjects_info['subjects'], subjects_info['sessions'], strict=True)))
if not subject_sessions:
      parser.error(f'No subject/session pairs in {subjects_file}')

session_effects = []
for subject, session in subject_sessions:
      metrics_file = dataroot / 'Aggregate/task_power' / f'{subject}_{session}' / f'{metric}_{subject}_metrics.json'
      if not metrics_file.is_file():
            print(f'Skipping {subject} / {session}: missing {metrics_file.name}')
            continue
      with metrics_file.open() as fp:
            effects = pd.DataFrame.from_dict(json.loads(json.load(fp)))
      effects = load_response_columns(effects, effect_names)
      effects.index = effects.index.str.upper().str.replace('-B-', '-b-', regex=False)
      effects = effects.rename_axis('channel').reset_index()
      effects['subject'] = subject
      # Require all three effects on each row so the maps have identical contact support.
      complete = np.isfinite(effects[list(effect_columns)].to_numpy(dtype=float)).all(axis=1)
      print(f'{subject} / {session}: {complete.sum()}/{len(effects)} contacts have all three effects')
      session_effects.append(effects.loc[complete])

if not session_effects:
      raise SystemExit('No task power exports found for the selected subjects.')
# Give each contact one observation by averaging its eligible repeated sessions.
power = pd.concat(session_effects).groupby(['subject', 'channel'])[list(effect_columns + NEGLOGP_COLUMNS)].mean()
if power.empty:
      raise SystemExit('No contacts have complete effect values.')


"""Map the subject fields and aggregate them on the group template"""

atlas = Atlas.fs_LR_from_fsav(ATLAS_RES)
projected_subjects = []
for subject in power.index.get_level_values('subject').unique():
      projection_dir = patients_root / subject / 'gifti/pt-space' / f'fs_LR.{ATLAS_RES}' / 'electrodes_bipolar'
      if not any(projection_dir.glob(f'*.{ATLAS_RES}.electrodes.json')):
            print(f'Skipping {subject}: no bipolar projections in {projection_dir}')
            continue
      projected_subjects.append(subject)

if not projected_subjects:
      raise SystemExit('No subjects have both complete task power and bipolar projections.')

template_seg = patients_root / 'fsaverage_wb/segmentation'
flatbrain = groupAtlas(subjects=projected_subjects, template_dir=template_seg, atlas=atlas)
localized = power.join(flatbrain.electrode_library[['hemi', 'vert', 'region']], how='inner', validate='one_to_one')
if localized.empty:
      raise SystemExit('No projected contacts matched task power for the cohort.')
localized = restrict_motor_contacts(localized, args)
figure_suffix = roi_figure_suffix(args)
scan_roi = load_scan_rois(flatbrain, dataroot / SCAN_ROI_FILE) if args.scan else None
map_suffix = f'{figure_suffix}_SCAN' if scan_roi is not None else figure_suffix

metric_dir = dataroot / 'GroupAnalysis/ResponseFields' / metric
run_subdir = Path(roi_output_tag(args)) / args.measure
out_dir = (args.out_dir or metric_dir / f'group_{args.weighting}') / run_subdir
patient_output_root = (args.out_dir or metric_dir) / 'single_subjects'
gifti_dir = out_dir / 'gifti'
figure_dir = out_dir / 'figures'
result = flatbrain.group_response_fields(
      localized, effect_columns=effect_columns, sigma=SIGMA, radius=RADIUS, weighting=args.weighting,
      patient_output_root=patient_output_root, patient_run_subdir=run_subdir,
      kernel_figure_suffix=figure_suffix, kernel_figure_subdir='kernel',
      neglogp_columns=NEGLOGP_COLUMNS, p_threshold=P_THRESHOLD, significance_measure=args.measure,
)
fields = {hemi: response['fields'] for hemi, response in result['group_fields'].items()}
written = flatbrain.export_response_field_overlays(result['group_fields'], gifti_dir / metric, organize=True)
written.extend(export_activation_giftis(fields, gifti_dir / metric, ATLAS_RES, measure=args.measure, organize=True))
written.extend(flatbrain.export_significance_field_overlays(
      result['neglogp_fields'], gifti_dir / 'neglogp', ATLAS_RES, organize=True,
))
subject_count = localized.index.get_level_values('subject').nunique()
print(f'Mapped {len(localized)} contacts across {subject_count} subjects and wrote {len(written)} overlays to {gifti_dir}')
flatbrain.set_plotter_surfaces({
      hemi: flatbrain.get_alternate_surface_paths('midthickness', hemi)
      for hemi in ('lh', 'rh')
})
figure_paths = export_activation_figures(
      flatbrain, fields, figure_dir / metric, f'group_{args.weighting}',
      surface_format=args.surface_format, coactivation_threshold=THRESHOLD,
      filename_suffix=map_suffix, roi_outline=scan_roi, measure=args.measure, organize=True,
      html_dir=out_dir / 'html' / metric / 'surfaces',
)
figure_paths.extend(export_significance_figures(
      flatbrain, result['neglogp_fields'], figure_dir / 'neglogp', out_dir / 'html' / 'neglogp' / 'surfaces',
      f'group_{args.weighting}', surface_format=args.surface_format, filename_suffix=map_suffix,
      roi_outline=scan_roi, summed=True, measure=args.measure,
))
print(f'Wrote group response field figures to {figure_dir}')
if args.surface_format in ('both', 'html'):
      print(f'Wrote interactive group response field surfaces to {out_dir / "html"}')

preview_paths = [
      path for path in figure_paths
      if (path.suffix == '.png' or args.surface_format == 'html') and '_tuning_key' not in path.stem
]
if preview_paths and system() == 'Darwin':
      subprocess.Popen(['open', *preview_paths])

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
from electrosurf.surface_projection import Atlas, projectAtlas
from _response_field_inputs import NEGLOGP_COLUMNS, load_response_columns
from response_field_defaults import ATLAS_RES, P_THRESHOLD, RADIUS, SCAN_ROI_FILE, SIGMA, THRESHOLD

"""User Arguments"""

userpath = Path.home()
patients_root = userpath / 'Documents/NCAN/patients'

# Signed R² compares movement with rest on a common [-1, 1] scale.
# Retain its sign and scale across subjects. Tongue movement supplies the face response.
METRIC = 'r-sq'
effect_names = {
      f'1_Hand_{METRIC}': 'hand',
      f'3_Foot_{METRIC}': 'foot',
      f'2_Tongue_{METRIC}': 'face',
}
effect_columns = ('hand', 'foot', 'face')


def default_dataroot() -> Path:
      """Return the default SCAN Mayo data directory."""
      boxpath = userpath if system() == 'Windows' else userpath / 'Library/CloudStorage/Box-Box'
      return boxpath / 'Brunner Lab/DATA/SCAN_Mayo'


parser = argparse.ArgumentParser(description='Export continuous response fields and overlap figures for one SCAN subject.')
parser.add_argument(
      '--subject', default=None,
      help='Subject ID. Defaults to the first subject in the cohort list.',
)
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
      help='Output base directory. Defaults to '
           '<data-root>/GroupAnalysis/ResponseFields/<metric>/single_subjects/<subject>. '
           'Each run adds <roi-selection>/<measure>.',
)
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

selected_subject = args.subject or subject_sessions[0][0]
if selected_subject not in subjects_info['subjects']:
      parser.error(f'{selected_subject} is absent from {subjects_file}')

session_exports = []
for subject, session in subject_sessions:
      if subject != selected_subject:
            continue
      metrics_file = dataroot / 'Aggregate/task_power' / f'{subject}_{session}' / f'{METRIC}_{subject}_metrics.json'
      if not metrics_file.is_file():
            print(f'Skipping {subject} / {session}: missing {metrics_file.name}')
            continue
      with metrics_file.open() as fp:
            export = pd.DataFrame.from_dict(json.loads(json.load(fp)))
      complete = np.isfinite(export[list(effect_names)].to_numpy(dtype=float)).all(axis=1)
      print(f'{subject} / {session}: {complete.sum()}/{len(export)} contacts have all three effects')
      session_exports.append(export)

if not session_exports:
      raise SystemExit('No task power exports found for the selected subjects.')
# Correct across the subject's sessions, contacts, and effectors before filtering or averaging.
effects = load_response_columns(pd.concat(session_exports), effect_names, correct_fdr=True)
effects.index = effects.index.str.upper().str.replace('-B-', '-b-', regex=False)
effects = effects.rename_axis('channel').reset_index()
effects['subject'] = selected_subject
# Require all three effects on each row so the maps have identical contact support.
complete = np.isfinite(effects[list(effect_columns)].to_numpy(dtype=float)).all(axis=1)
# Give each contact one observation by averaging its eligible repeated sessions.
power = effects.loc[complete].groupby(['subject', 'channel'])[list(effect_columns + NEGLOGP_COLUMNS)].mean()
if power.empty:
      raise SystemExit('No contacts have complete effect values.')


"""Map the patient response fields"""

atlas = Atlas.fs_LR_from_fsav(ATLAS_RES)
subject_root = patients_root / selected_subject
resampled_root = subject_root / 'gifti/pt-space' / f'fs_LR.{ATLAS_RES}'
surface_paths = {
      hemi: resampled_root / 'surf' / f'{ATLAS_RES}.{hemi}.midthickness.surf.gii'
      for hemi in ('lh', 'rh')
}
for surface in surface_paths.values():
      if not surface.is_file():
            raise SystemExit(f'Missing precomputed surface: {surface}')

# Bind the existing files without invoking the constructor's surface/label processing.
flatbrain = projectAtlas.__new__(projectAtlas)
flatbrain.atlas = atlas
flatbrain.root = subject_root
flatbrain.data_root = subject_root / 'gifti'
flatbrain.resamp_root = resampled_root
flatbrain.init_fsLR_template_paths()
flatbrain.set_plotter_surfaces(surface_paths)
projections = []
for hemi in ('lh', 'rh'):
      try:
            electrodes = flatbrain.load_flat_electrodes(hemi, bipolar=True)
      except FileNotFoundError as error:
            print(f'Skipping {hemi}: {error}')
            continue
      for name, projection in electrodes.items():
            # Match groupAtlas channel naming for saved bipolar projections.
            parts = name.split('_')
            channel = parts[0].split('-')[0].replace("'", 'L') + parts[-1]
            projections.append({
                  'subject': selected_subject, 'channel': channel, 'hemi': hemi,
                  'vert': projection['vert'], 'dist': projection['dist'], 'region': projection.get('region'),
            })

if not projections:
      raise SystemExit(f'No projected bipolar contacts for {selected_subject}.')
locations = pd.DataFrame(projections).sort_values('dist').drop_duplicates(['subject', 'channel'])
localized = power.join(locations.set_index(['subject', 'channel']), how='inner')
if localized.empty:
      raise SystemExit(f'No projected contacts matched task power for {selected_subject}.')
localized = restrict_motor_contacts(localized, args)
figure_suffix = roi_figure_suffix(args)
scan_roi = load_scan_rois(flatbrain, dataroot / SCAN_ROI_FILE) if args.scan else None
map_suffix = f'{figure_suffix}_SCAN' if scan_roi is not None else figure_suffix

output_base = args.out_dir or dataroot / 'GroupAnalysis/ResponseFields' / METRIC / 'single_subjects' / selected_subject
out_dir = output_base / roi_output_tag(args) / args.measure
gifti_dir = out_dir / 'gifti'
figure_dir = out_dir / 'figures'
result = flatbrain.subject_response_fields(
      localized, effect_columns=effect_columns, sigma=SIGMA, radius=RADIUS,
      kernel_figure_dir=figure_dir / 'kernel', kernel_figure_suffix=figure_suffix,
      neglogp_columns=NEGLOGP_COLUMNS, p_threshold=P_THRESHOLD, significance_measure=args.measure,
)
fields = {
      hemi: {name: values[0] for name, values in response['fields'].items()}
      for hemi, response in result['hemispheres'].items()
      if len(response['subjects'])
}
written = flatbrain.export_subject_response_field_overlays(result, gifti_dir / METRIC, organize=True)
written.extend(export_activation_giftis(
      fields, gifti_dir / METRIC, f'{ATLAS_RES}.{selected_subject}', measure=args.measure, organize=True,
))
written.extend(flatbrain.export_significance_field_overlays(
      result['neglogp_fields'], gifti_dir / 'neglogp', f'{ATLAS_RES}.{selected_subject}', organize=True,
))
print(f'{selected_subject}: mapped {len(localized)} contacts and wrote {len(written)} overlays to {gifti_dir}')
figure_paths = export_activation_figures(
      flatbrain, fields, figure_dir / METRIC, selected_subject,
      surface_format=args.surface_format, coactivation_threshold=THRESHOLD,
      filename_suffix=map_suffix, roi_outline=scan_roi, measure=args.measure, organize=True,
      html_dir=out_dir / 'html' / METRIC / 'surfaces',
)
figure_paths.extend(export_significance_figures(
      flatbrain, result['neglogp_fields'], figure_dir / 'neglogp', out_dir / 'html' / 'neglogp' / 'surfaces',
      selected_subject, surface_format=args.surface_format, filename_suffix=map_suffix, roi_outline=scan_roi,
      measure=args.measure,
))
print(f'Wrote response field figures to {figure_dir}')
if args.surface_format in ('both', 'html'):
      print(f'Wrote interactive response field surfaces to {out_dir / "html"}')

preview_paths = [
      path for path in figure_paths if path.suffix == '.png' or args.surface_format == 'html'
]
if preview_paths and system() == 'Darwin':
      subprocess.Popen(['open', *preview_paths])

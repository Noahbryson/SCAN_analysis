"""Decode paired effect and significance columns from SCAN task-power exports."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from electrosurf.surface_projection import projectAtlas


NEGLOGP_COLUMNS = ('hand_neglogp', 'foot_neglogp', 'face_neglogp')


def load_response_columns(
      export: pd.DataFrame, effect_names: dict[str, str], *, correct_fdr: bool = False,
) -> pd.DataFrame:
      """Keep signed effects and optionally apply BH across all valid input p-values."""
      p_columns = [f"{key.rsplit('_', 1)[0]}_p" for key in effect_names]
      pvalues = export.reindex(columns=p_columns).apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
      if correct_fdr:
            valid = np.isfinite(pvalues) & (pvalues >= 0) & (pvalues <= 1)
            if valid.any():
                  pvalues[valid] = false_discovery_control(pvalues[valid], method='bh')
      scores = projectAtlas.neglog10_pvalues(pvalues)
      scores[~np.isfinite(scores).all(axis=1)] = np.nan
      effects = export.loc[:, list(effect_names)].rename(columns=effect_names)
      effects[[f'{name}_neglogp' for name in effect_names.values()]] = scores
      return effects

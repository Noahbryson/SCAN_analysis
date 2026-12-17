Implement a continuous functional response-field mapping method as an alternative to the existing categorical Gaussian-weighted voting procedure.

### 1. Electrode-level inputs

Each bipolar electrode has a subject identifier, projected surface coordinates, and continuous effect magnitudes for hand, foot, and face. Retain the original signed effect magnitudes. Multiple electrodes assigned to the same vertex must remain independent observations during aggregation.

### 2. Spatial weighting

Retain the existing radius-limited Euclidean Gaussian kernel:

- d_i(v) = Euclidean distance between electrode i and vertex v
- w_i(v) = exp(-d_i(v)^2 / (2 * sigma^2)) if d_i(v) <= radius, otherwise 0
- Default sigma = 2.5 mm
- Default radius = 6 mm

Process each hemisphere independently.

### 3. Subject-level response fields

For each subject s, effector c, and vertex v, compute the weighted mean response:

F_s,c(v) = sum(w_i(v) * effect_i,c) / sum(w_i(v))

Sum only over electrodes belonging to subject s.

Additionally, retain the following subject-level spatial support metrics:

- T_s(v) = sum(w_i(v))
- Q_s(v) = max(w_i(v))
- N_s(v) = number of contributing electrodes

Vertices without contributing electrodes should remain NaN, not zero.

### 4. Group-level response fields

Aggregate the subject-level response fields using:

G_c(v) = sum(q_s(v) * F_s,c(v)) / sum(q_s(v))

Implement configurable subject-level weighting strategies:

- Pooled electrode weighting: q_s(v) = T_s(v)
- Equal subject weighting: q_s(v) = 1
- Partial normalization: q_s(v) = T_s(v)^(1 - alpha)
- Proximity-preserving normalization: q_s(v) = Q_s(v)
- Saturating normalization: q_s(v) = 1 - exp(-T_s(v) / tau)

Only include subjects with valid local coverage. Use identical electrode and subject support across effectors when comparing response magnitudes.

### 5. Within-electrode joint response fields

Before spatial aggregation, calculate pairwise joint responsiveness for each electrode:

- J_hand-foot = min(max(hand, 0), max(foot, 0))
- J_hand-face = min(max(hand, 0), max(face, 0))
- J_foot-face = min(max(foot, 0), max(face, 0))

Propagate these metrics using the same subject-level and group-level aggregation procedures. These fields distinguish within-electrode joint responsiveness from apparent co-activation introduced by spatial or group averaging.

### 6. Derived group-level metrics

Calculate the following from the continuous group response fields:

- Total positive activation: A(v) = sum(max(G_c(v), 0))
- Dominant response: D(v) = max(G_c(v))
- Dominant effector: C(v) = argmax(G_c(v))
- Selectivity margin: M(v) = largest response - second-largest response
- Relative response: P_c(v) = max(G_c(v), 0) / A(v)
- Normalized response entropy: H(v) = -sum(P_c(v) * log(P_c(v))) / log(3)

Entropy is undefined when total positive activation is zero.

### 7. Coverage and outputs

Retain electrode count, subject count, total spatial support, between-subject response variance, and effective subject count:

N_eff(v) = sum(q_s(v))^2 / sum(q_s(v)^2)

Generate the continuous response fields, joint response fields, derived metrics, and coverage maps as independent surface overlays.

Categorical functional maps should be derived downstream from the continuous fields using configurable activation and selectivity thresholds. Do not impose categorical classifications during spatial aggregation or extrapolate beyond empirical coverage.

Keep the spatial mapping, subject aggregation, and classification stages modular so that normalization and classification strategies can be modified without recomputing electrode-to-vertex distances.

response magnitudes should be clearly defined with given ranges and stable across subjects prior to their input to this method. be sure to mention that explicitly in the documentation. 
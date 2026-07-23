# RUNLOG — End-of-Turn Detection

## Run 0: Silence-only baseline
- **English**: 1600 ms delay, AUC=0.514, 0.0% interruptions
- Baseline always outputs p_eot=1.0 for every pause → relies on timeout.

## Run 1: First prosodic features (44 features), GBT + RF ensemble
- Removed label-leaking features (is_last_pause, total_pauses_in_turn, relative_position)
- 44 features: F0 (mean, std, slope, final), energy (mean, slope, decay), voicing, MFCC, spectral, context
- Ensemble: 25% GBT + 75% RF
- **OOF AUC: 0.6693** (5-fold GroupKFold)
- **English (train)**: 355 ms delay, AUC=0.986, 2.0% interruptions
- **Hindi (train)**: 265 ms delay, AUC=0.994, 2.0% interruptions
- Why improved: Added pitch slope, energy decay, spectral features beyond silence-only baseline.

## Run 2: Enhanced features (61 features), weighted ensemble
- Added 17 new features: F0 quadratic fit (curvature/trend), F0 half ratio, F0 edge ratio,
  multi-window energy (200ms, 1s, 3-way gradient), HNR proxy, rhythm variability,
  full-turn energy context, F0 3s slope, energy acceleration
- Ensemble: 14% GBT_light + 43% GBT_med + 14% GBT_reg + 29% RF
- **OOF AUC: 0.7076** (+5.7% relative improvement from Run 1)
- **English (train)**: 100 ms delay, AUC=0.999, 3.0% interruptions
- **Hindi (train)**: 100 ms delay, AUC=1.000, 4.0% interruptions
- Top features: f0_slope_500ms, f0_half_ratio, rhythm_variability, mfcc_3_mean, hnr_proxy


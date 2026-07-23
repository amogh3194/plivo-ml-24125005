# NOTES — End-of-Turn Detection Model

## Signal Used
The model relies on an ensemble of Gradient Boosted Trees and Random Forest classifiers over 61 hand-crafted prosodic features extracted **causally** from audio before each pause. The most discriminative features are **F0 (pitch) slope** over the last 500ms (statements fall, continuations stay level), **F0 contour shape** (half-ratio and edge-ratio capture falling vs rising terminals), **rhythm variability** (regular rhythm = continuing, irregular = ending), **harmonics-to-noise ratio proxy** (voice quality degrades at turn endings), **spectral centroid** (lower spectral energy at EOT), and **MFCC deltas** (spectral change dynamics).

## Where It Still Fails
The model struggles most with **long hesitation pauses** where the speaker pauses for 1-3 seconds mid-turn (e.g., thinking about a restaurant order) — these look like EOT acoustically but the speaker resumes. It also has difficulty with **short, decisive utterances** followed by genuine EOT (e.g., "yes" or "okay") where there isn't enough prosodic context. Cross-language generalization is limited (AUC drops from 0.71 OOF to ~0.63 cross-lingual) because pitch patterns differ between English and Hindi prosody.

## What I Would Do With One More Day
1. Add **language-adaptive features** that normalize F0 by speaker-specific statistics (mean, range) computed from the turn so far.
2. Implement a **sequential model** (LSTM or GRU on frame-level features) that captures temporal dynamics better than hand-crafted statistics.
3. Use **data augmentation** (pitch shifting, speed perturbation, noise addition) to increase effective training set size from 200 turns to ~2000.
4. Add **spectral flux** and **formant transition** features to capture coarticulatory patterns at phrase boundaries.
5. Implement **Platt scaling** or isotonic regression for better probability calibration on the ensemble outputs.

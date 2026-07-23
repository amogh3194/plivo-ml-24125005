"""Extended prosodic feature extraction for End-of-Turn detection.

All features are extracted CAUSALLY — only from audio[0 : pause_start].
No future information (pause_end, pause duration) is ever used.

Feature groups:
  1. F0 (pitch) — slope, final value, mean, std, final-to-mean ratio
  2. Energy — slope, decay, final level, final-to-mean ratio
  3. Voicing — voiced ratio, final voiced stretch, segment stats
  4. Syllable lengthening — final vs average voiced segment duration
  5. Speaking rate — segments per second, mean segment duration
  6. Pause context — index, count so far, total speech time, position
  7. Spectral — centroid mean/slope, rolloff
  8. MFCC — first few coefficients, means and deltas
"""
import numpy as np
from scipy import signal as scipy_signal
from features import load_wav, speech_before, frames, frame_energy_db, f0_contour

# ─── Constants ───────────────────────────────────────────────────────
FEATURE_NAMES = None  # populated on first call


def _safe_linregress_slope(y):
    """Slope of a simple linear regression over array y (indexed by position)."""
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom < 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def _voiced_segments(f0):
    """Return list of (start_idx, end_idx) for contiguous voiced regions."""
    voiced = f0 > 0
    segments = []
    in_seg = False
    start = 0
    for i, v in enumerate(voiced):
        if v and not in_seg:
            start = i
            in_seg = True
        elif not v and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(f0)))
    return segments


def _spectral_centroid(fr, sr):
    """Spectral centroid per frame (fr is 2D: n_frames x frame_len)."""
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    # Power spectrum
    n_fft = fr.shape[1]
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    # Weighted mean frequency
    total = spec.sum(axis=1) + 1e-12
    centroid = (spec * freqs[None, :]).sum(axis=1) / total
    return centroid.astype(np.float32)


def _spectral_rolloff(fr, sr, roll_percent=0.85):
    """Spectral rolloff per frame."""
    if len(fr) == 0:
        return np.array([], dtype=np.float32)
    n_fft = fr.shape[1]
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    cumsum = np.cumsum(spec, axis=1)
    total = cumsum[:, -1:] + 1e-12
    threshold = roll_percent * total
    rolloff = np.zeros(len(fr), dtype=np.float32)
    for i in range(len(fr)):
        idx = np.searchsorted(cumsum[i], threshold[i, 0])
        idx = min(idx, len(freqs) - 1)
        rolloff[i] = freqs[idx]
    return rolloff


def _mfcc(fr, sr, n_mfcc=5):
    """Simple MFCC-like features using DCT of log mel-scaled power spectrum."""
    if len(fr) == 0:
        return np.zeros((0, n_mfcc), dtype=np.float32)
    n_fft = fr.shape[1]
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Create simple mel filterbank (26 filters)
    n_filters = 26
    low_mel = 2595 * np.log10(1 + 20 / 700)
    high_mel = 2595 * np.log10(1 + (sr / 2) / 700)
    mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)

    fbank = np.zeros((n_filters, len(freqs)), dtype=np.float64)
    for m in range(1, n_filters + 1):
        f_left = hz_points[m - 1]
        f_center = hz_points[m]
        f_right = hz_points[m + 1]
        for k, f in enumerate(freqs):
            if f_left <= f <= f_center and f_center > f_left:
                fbank[m - 1, k] = (f - f_left) / (f_center - f_left)
            elif f_center < f <= f_right and f_right > f_center:
                fbank[m - 1, k] = (f_right - f) / (f_right - f_center)

    # Apply filterbank
    mel_spec = np.dot(spec, fbank.T)
    log_mel = np.log(mel_spec + 1e-12)

    # DCT to get MFCCs
    from scipy.fft import dct
    mfcc_out = dct(log_mel, type=2, axis=1, norm='ortho')[:, :n_mfcc]
    return mfcc_out.astype(np.float32)


def extract_features(x, sr, pause_start, pause_index, total_pauses_in_turn,
                     all_pause_starts=None):
    """Extract a comprehensive feature vector for one pause.

    Parameters
    ----------
    x : np.ndarray — full audio waveform for the turn
    sr : int — sample rate
    pause_start : float — seconds, the moment speech stops for this pause
    pause_index : int — 0-based index of this pause within the turn
    total_pauses_in_turn : int — total number of pauses in this turn
    all_pause_starts : list[float] or None — all pause_start times in this turn

    Returns
    -------
    np.ndarray of shape (N_FEATURES,)
    """
    feats = []
    feat_names = []

    # ─── Audio segments ────────────────────────────────────────────
    seg_1_5 = speech_before(x, sr, pause_start, window_s=1.5)
    seg_0_5 = speech_before(x, sr, pause_start, window_s=0.5)
    seg_full = x[:int(pause_start * sr)]  # all audio before the pause

    has_audio = len(seg_1_5) >= sr // 10  # at least 100ms

    # ─── 1. F0 (Pitch) features ───────────────────────────────────
    if has_audio:
        f0 = f0_contour(seg_1_5, sr)
        voiced = f0[f0 > 0]
    else:
        f0 = np.array([0.0])
        voiced = np.array([])

    # F0 mean and std
    f0_mean = voiced.mean() if len(voiced) >= 1 else 0.0
    f0_std = voiced.std() if len(voiced) >= 2 else 0.0
    feats.extend([f0_mean, f0_std])
    feat_names.extend(['f0_mean', 'f0_std'])

    # Final F0 (last 3 voiced frames)
    f0_final = voiced[-3:].mean() if len(voiced) >= 3 else (voiced[-1] if len(voiced) >= 1 else 0.0)
    feats.append(f0_final)
    feat_names.append('f0_final')

    # F0 final-to-mean ratio
    f0_ratio = (f0_final / f0_mean) if f0_mean > 0 else 1.0
    feats.append(f0_ratio)
    feat_names.append('f0_final_to_mean')

    # F0 slope over last 500ms of voiced frames
    if has_audio:
        f0_short = f0_contour(seg_0_5, sr)
        voiced_short = f0_short[f0_short > 0]
    else:
        voiced_short = np.array([])

    f0_slope_500 = _safe_linregress_slope(voiced_short) if len(voiced_short) >= 3 else 0.0
    feats.append(f0_slope_500)
    feat_names.append('f0_slope_500ms')

    # F0 slope over last ~1.5s
    f0_slope_full = _safe_linregress_slope(voiced) if len(voiced) >= 3 else 0.0
    feats.append(f0_slope_full)
    feat_names.append('f0_slope_1500ms')

    # F0 range in last 500ms
    f0_range = (voiced_short.max() - voiced_short.min()) if len(voiced_short) >= 2 else 0.0
    feats.append(f0_range)
    feat_names.append('f0_range_500ms')

    # ─── 2. Energy features ───────────────────────────────────────
    if has_audio:
        e = frame_energy_db(seg_1_5, sr)
        e_short = frame_energy_db(seg_0_5, sr) if len(seg_0_5) >= sr // 10 else np.array([])
    else:
        e = np.array([-80.0])
        e_short = np.array([])

    # Energy mean and std
    e_mean = e.mean() if len(e) > 0 else -80.0
    e_std = e.std() if len(e) >= 2 else 0.0
    feats.extend([e_mean, e_std])
    feat_names.extend(['energy_mean', 'energy_std'])

    # Final energy (last 5 frames)
    e_final = e[-5:].mean() if len(e) >= 5 else (e.mean() if len(e) > 0 else -80.0)
    feats.append(e_final)
    feat_names.append('energy_final')

    # Energy final-to-mean ratio
    e_ratio = (e_final - e_mean)  # in dB, difference is ratio
    feats.append(e_ratio)
    feat_names.append('energy_final_to_mean_diff')

    # Energy slope last 500ms
    e_slope_500 = _safe_linregress_slope(e_short) if len(e_short) >= 3 else 0.0
    feats.append(e_slope_500)
    feat_names.append('energy_slope_500ms')

    # Energy slope last 1.5s
    e_slope_full = _safe_linregress_slope(e) if len(e) >= 3 else 0.0
    feats.append(e_slope_full)
    feat_names.append('energy_slope_1500ms')

    # Energy max
    e_max = e.max() if len(e) > 0 else -80.0
    feats.append(e_max)
    feat_names.append('energy_max')

    # ─── 3. Voicing features ──────────────────────────────────────
    if has_audio and len(f0) > 0:
        voiced_ratio = np.sum(f0 > 0) / len(f0)
    else:
        voiced_ratio = 0.0
    feats.append(voiced_ratio)
    feat_names.append('voiced_ratio')

    # Voiced segments analysis
    segments = _voiced_segments(f0) if has_audio else []
    n_voiced_segs = len(segments)
    feats.append(n_voiced_segs)
    feat_names.append('n_voiced_segments')

    # Final voiced stretch length (in frames)
    if segments:
        last_seg_len = segments[-1][1] - segments[-1][0]
    else:
        last_seg_len = 0
    feats.append(last_seg_len)
    feat_names.append('final_voiced_len')

    # Average voiced segment length
    if segments:
        avg_seg_len = np.mean([s[1] - s[0] for s in segments])
    else:
        avg_seg_len = 0.0
    feats.append(avg_seg_len)
    feat_names.append('avg_voiced_seg_len')

    # ─── 4. Syllable lengthening ──────────────────────────────────
    # Ratio of final voiced segment to average
    if segments and avg_seg_len > 0:
        lengthening_ratio = last_seg_len / avg_seg_len
    else:
        lengthening_ratio = 1.0
    feats.append(lengthening_ratio)
    feat_names.append('syllable_lengthening_ratio')

    # ─── 5. Speaking rate features ────────────────────────────────
    seg_duration_s = len(seg_1_5) / sr if sr > 0 else 0.0
    if seg_duration_s > 0 and n_voiced_segs > 0:
        speaking_rate = n_voiced_segs / seg_duration_s
    else:
        speaking_rate = 0.0
    feats.append(speaking_rate)
    feat_names.append('speaking_rate')

    # Total speech duration before this pause
    total_speech_s = pause_start
    feats.append(total_speech_s)
    feat_names.append('total_speech_duration')

    # Audio context length
    feats.append(seg_duration_s)
    feat_names.append('context_duration')

    # ─── 6. Pause context features (CAUSAL ONLY) ─────────────────
    # pause_index: how many pauses have occurred so far (known at pause time)
    feats.append(float(pause_index))
    feat_names.append('pause_index')

    # Time since last pause (causal — only uses past pause starts)
    if all_pause_starts is not None and pause_index > 0:
        inter_pause = pause_start - all_pause_starts[pause_index - 1]
    else:
        inter_pause = pause_start  # first pause: time from start
    feats.append(inter_pause)
    feat_names.append('time_since_last_pause')

    # Average inter-pause interval so far (causal)
    if all_pause_starts is not None and pause_index > 0:
        # Only use pause starts up to current index
        past_starts = all_pause_starts[:pause_index + 1]
        intervals = [past_starts[i] - past_starts[i-1] for i in range(1, len(past_starts))]
        avg_interval = np.mean(intervals) if intervals else pause_start
    else:
        avg_interval = pause_start
    feats.append(avg_interval)
    feat_names.append('avg_inter_pause_interval')

    # Ratio of current interval to average (deviation from speaking rhythm)
    interval_ratio = inter_pause / avg_interval if avg_interval > 0.1 else 1.0
    feats.append(interval_ratio)
    feat_names.append('interval_ratio')

    # Speech-to-total time ratio (how much of the turn so far is speech vs silence)
    # Approximate: total time is pause_start, silent time = sum of past pause durations
    # But we can't use pause_end (future info for hold pauses), so we just use pause_start
    # as a proxy for how long the speaker has been talking
    feats.append(pause_start)
    feat_names.append('turn_elapsed_time')

    # ─── 7. Spectral features ─────────────────────────────────────
    if has_audio:
        fr = frames(seg_1_5, sr)
        centroid = _spectral_centroid(fr, sr)
        rolloff = _spectral_rolloff(fr, sr)
    else:
        centroid = np.array([0.0])
        rolloff = np.array([0.0])

    # Spectral centroid: mean, final, slope
    sc_mean = centroid.mean() if len(centroid) > 0 else 0.0
    sc_final = centroid[-5:].mean() if len(centroid) >= 5 else centroid.mean() if len(centroid) > 0 else 0.0
    sc_slope = _safe_linregress_slope(centroid[-50:]) if len(centroid) >= 3 else 0.0
    feats.extend([sc_mean, sc_final, sc_slope])
    feat_names.extend(['spectral_centroid_mean', 'spectral_centroid_final', 'spectral_centroid_slope'])

    # Spectral rolloff: mean
    sr_mean = rolloff.mean() if len(rolloff) > 0 else 0.0
    feats.append(sr_mean)
    feat_names.append('spectral_rolloff_mean')

    # ─── 8. MFCC features ─────────────────────────────────────────
    if has_audio:
        fr_mfcc = frames(seg_1_5, sr)
        mfcc_vals = _mfcc(fr_mfcc, sr, n_mfcc=5)
    else:
        mfcc_vals = np.zeros((1, 5), dtype=np.float32)

    # MFCC means
    mfcc_means = mfcc_vals.mean(axis=0) if len(mfcc_vals) > 0 else np.zeros(5)
    for i in range(5):
        feats.append(mfcc_means[i])
        feat_names.append(f'mfcc_{i}_mean')

    # MFCC deltas (slope of each coefficient over time)
    for i in range(5):
        if len(mfcc_vals) >= 3:
            delta = _safe_linregress_slope(mfcc_vals[:, i])
        else:
            delta = 0.0
        feats.append(delta)
        feat_names.append(f'mfcc_{i}_delta')

    # ─── 9. Additional energy dynamics ─────────────────────────────
    # Energy in last 10 frames vs first 10 frames (of 1.5s window)
    if len(e) >= 20:
        e_head = e[:10].mean()
        e_tail = e[-10:].mean()
        e_head_tail_diff = e_tail - e_head
    else:
        e_head_tail_diff = 0.0
    feats.append(e_head_tail_diff)
    feat_names.append('energy_tail_minus_head')

    # Number of frames below -40dB in last 500ms (near-silence)
    if len(e_short) > 0:
        n_quiet = np.sum(e_short < -40) / len(e_short)
    else:
        n_quiet = 0.0
    feats.append(n_quiet)
    feat_names.append('quiet_frame_ratio_500ms')

    # ─── 10. Zero crossing rate ────────────────────────────────────
    if has_audio and len(seg_0_5) > 1:
        zcr = np.sum(np.abs(np.diff(np.sign(seg_0_5)))) / (2 * len(seg_0_5))
    else:
        zcr = 0.0
    feats.append(zcr)
    feat_names.append('zcr_500ms')

    # ─── 11. F0 contour shape (quadratic fit) ──────────────────────
    # Fit a parabola to the F0 contour: f0 = a*t^2 + b*t + c
    # The quadratic coefficient captures whether pitch is
    # accelerating down (a < 0 = EOT) or leveling/rising
    if len(voiced) >= 5:
        t_v = np.arange(len(voiced), dtype=np.float64)
        coeffs = np.polyfit(t_v, voiced, 2)
        f0_quad_a = coeffs[0]  # curvature
        f0_quad_b = coeffs[1]  # linear trend
    else:
        f0_quad_a = 0.0
        f0_quad_b = 0.0
    feats.extend([f0_quad_a, f0_quad_b])
    feat_names.extend(['f0_quad_curvature', 'f0_quad_trend'])

    # F0 last vs first half ratio
    if len(voiced) >= 4:
        mid = len(voiced) // 2
        f0_first_half = voiced[:mid].mean()
        f0_second_half = voiced[mid:].mean()
        f0_half_ratio = f0_second_half / (f0_first_half + 1e-6)
    else:
        f0_half_ratio = 1.0
    feats.append(f0_half_ratio)
    feat_names.append('f0_half_ratio')

    # F0 last 3 frames vs first 3 frames
    if len(voiced) >= 6:
        f0_start3 = voiced[:3].mean()
        f0_end3 = voiced[-3:].mean()
        f0_edge_ratio = f0_end3 / (f0_start3 + 1e-6)
    else:
        f0_edge_ratio = 1.0
    feats.append(f0_edge_ratio)
    feat_names.append('f0_edge_ratio')

    # ─── 12. Energy dynamics in multiple windows ───────────────────
    # Energy in last 200ms
    if has_audio:
        seg_0_2 = speech_before(x, sr, pause_start, window_s=0.2)
        if len(seg_0_2) >= sr // 50:  # at least 20ms
            e_200 = frame_energy_db(seg_0_2, sr)
            e_200_mean = e_200.mean() if len(e_200) > 0 else -80.0
        else:
            e_200_mean = -80.0
    else:
        e_200_mean = -80.0
    feats.append(e_200_mean)
    feat_names.append('energy_last_200ms')

    # Energy in last 1s
    if has_audio:
        seg_1_0 = speech_before(x, sr, pause_start, window_s=1.0)
        if len(seg_1_0) >= sr // 10:
            e_1000 = frame_energy_db(seg_1_0, sr)
            e_1000_mean = e_1000.mean() if len(e_1000) > 0 else -80.0
            e_1000_slope = _safe_linregress_slope(e_1000) if len(e_1000) >= 3 else 0.0
        else:
            e_1000_mean = -80.0
            e_1000_slope = 0.0
    else:
        e_1000_mean = -80.0
        e_1000_slope = 0.0
    feats.extend([e_1000_mean, e_1000_slope])
    feat_names.extend(['energy_last_1s', 'energy_slope_1s'])

    # Energy ratio: last 200ms vs last 1.5s (how much energy drops near pause)
    e_drop_ratio = e_200_mean - e_mean  # in dB
    feats.append(e_drop_ratio)
    feat_names.append('energy_drop_200ms_vs_1500ms')

    # ─── 13. Harmonics-to-Noise Ratio proxy ────────────────────────
    # Use autocorrelation peak height as a voicing quality measure
    if has_audio and len(f0) > 0:
        # Average autocorrelation peak for voiced frames (already computed in f0)
        # Use the ratio of voiced frames with strong peaks
        f0_strong = f0[f0 > 100]  # strongly voiced
        hnr_proxy = len(f0_strong) / (len(f0) + 1e-6)
    else:
        hnr_proxy = 0.0
    feats.append(hnr_proxy)
    feat_names.append('hnr_proxy')

    # ─── 14. Speaking rhythm features ──────────────────────────────
    # Variance in voiced segment lengths (regular = continuing, irregular = ending)
    if segments and len(segments) >= 2:
        seg_lens = [s[1] - s[0] for s in segments]
        rhythm_var = np.std(seg_lens) / (np.mean(seg_lens) + 1e-6)
    else:
        rhythm_var = 0.0
    feats.append(rhythm_var)
    feat_names.append('rhythm_variability')

    # Gap-to-voiced ratio (how much of the recent audio is silent vs voiced)
    if has_audio and len(f0) > 0:
        unvoiced_ratio = np.sum(f0 == 0) / len(f0)
    else:
        unvoiced_ratio = 1.0
    feats.append(unvoiced_ratio)
    feat_names.append('unvoiced_ratio')

    # ─── 15. Full-turn energy context ──────────────────────────────
    # Energy of the entire turn so far (not just 1.5s window)
    if len(seg_full) >= sr // 10:
        e_full = frame_energy_db(seg_full, sr)
        e_full_mean = e_full.mean()
        # How does the final energy compare to the entire turn?
        e_full_vs_local = e_final - e_full_mean
    else:
        e_full_mean = -80.0
        e_full_vs_local = 0.0
    feats.extend([e_full_mean, e_full_vs_local])
    feat_names.extend(['energy_full_turn_mean', 'energy_local_vs_full_turn'])

    # ─── 16. F0 based on full turn context ─────────────────────────
    # Compute F0 for a wider 3s window for better slope estimate
    if has_audio:
        seg_3_0 = speech_before(x, sr, pause_start, window_s=3.0)
        if len(seg_3_0) >= sr // 5:
            f0_3s = f0_contour(seg_3_0, sr)
            voiced_3s = f0_3s[f0_3s > 0]
            f0_slope_3s = _safe_linregress_slope(voiced_3s) if len(voiced_3s) >= 5 else 0.0
            f0_3s_mean = voiced_3s.mean() if len(voiced_3s) >= 1 else 0.0
            f0_3s_final_ratio = (f0_final / f0_3s_mean) if f0_3s_mean > 0 else 1.0
        else:
            f0_slope_3s = 0.0
            f0_3s_mean = 0.0
            f0_3s_final_ratio = 1.0
    else:
        f0_slope_3s = 0.0
        f0_3s_mean = 0.0
        f0_3s_final_ratio = 1.0
    feats.extend([f0_slope_3s, f0_3s_final_ratio])
    feat_names.extend(['f0_slope_3s', 'f0_final_to_3s_mean'])

    # ─── 17. Temporal energy gradient ──────────────────────────────
    # Split last 1.5s into 3 equal chunks, compute energy gradient
    if len(e) >= 9:
        third = len(e) // 3
        e_t1 = e[:third].mean()
        e_t2 = e[third:2*third].mean()
        e_t3 = e[2*third:].mean()
        e_gradient = (e_t3 - e_t1)  # overall drop
        e_accel = (e_t3 - e_t2) - (e_t2 - e_t1)  # acceleration
    else:
        e_gradient = 0.0
        e_accel = 0.0
    feats.extend([e_gradient, e_accel])
    feat_names.extend(['energy_gradient_3way', 'energy_acceleration'])

    # ─── Finalize ──────────────────────────────────────────────────
    global FEATURE_NAMES
    FEATURE_NAMES = feat_names

    result = np.array(feats, dtype=np.float32)
    # Replace NaN/Inf with 0
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result


def get_feature_names():
    """Return the list of feature names (available after first extract_features call)."""
    return FEATURE_NAMES

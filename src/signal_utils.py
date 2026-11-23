"""Reusable signal-processing utilities for accelerometer data."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch


def compute_rms(x):
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x ** 2)))


def compute_peak(x):
    x = np.asarray(x)
    return float(np.max(np.abs(x)))


def compute_peak_to_peak(x):
    x = np.asarray(x)
    return float(np.ptp(x))


def compute_crest_factor(x):
    rms = compute_rms(x)
    return float(compute_peak(x) / rms) if rms else float("nan")


def compute_fft(x, sample_rate_hz):
    x = np.asarray(x)
    n = len(x)
    if n < 2:
        raise ValueError("Need at least two samples for FFT.")
    window = np.hanning(n)
    xw = x * window
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    amp = np.abs(np.fft.rfft(xw)) * 2.0 / np.sum(window)
    return freqs, amp


def compute_welch_psd(x, sample_rate_hz, nperseg=4096):
    x = np.asarray(x)
    nperseg = min(nperseg, len(x))
    return welch(x, fs=sample_rate_hz, nperseg=nperseg, scaling="density")


def _validate_cutoff(cutoff_hz, sample_rate_hz):
    nyq = sample_rate_hz / 2.0
    if np.any(np.asarray(cutoff_hz) <= 0) or np.any(np.asarray(cutoff_hz) >= nyq):
        raise ValueError(f"Cutoff must be between 0 and Nyquist frequency ({nyq} Hz).")


def butter_lowpass_filter(x, cutoff_hz, sample_rate_hz, order=4):
    _validate_cutoff(cutoff_hz, sample_rate_hz)
    b, a = butter(order, cutoff_hz, btype="low", fs=sample_rate_hz)
    return filtfilt(b, a, x)


def butter_highpass_filter(x, cutoff_hz, sample_rate_hz, order=4):
    _validate_cutoff(cutoff_hz, sample_rate_hz)
    b, a = butter(order, cutoff_hz, btype="high", fs=sample_rate_hz)
    return filtfilt(b, a, x)


def butter_bandpass_filter(x, lowcut_hz, highcut_hz, sample_rate_hz, order=4):
    if lowcut_hz >= highcut_hz:
        raise ValueError("lowcut_hz must be less than highcut_hz.")
    _validate_cutoff([lowcut_hz, highcut_hz], sample_rate_hz)
    b, a = butter(order, [lowcut_hz, highcut_hz], btype="band", fs=sample_rate_hz)
    return filtfilt(b, a, x)


def dominant_frequency(x, sample_rate_hz):
    freqs, amp = compute_fft(x, sample_rate_hz)
    if len(freqs) <= 1:
        return float("nan")
    idx = np.argmax(amp[1:]) + 1
    return float(freqs[idx])

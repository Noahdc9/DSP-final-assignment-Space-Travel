import numpy as np
import scipy.signal as signal
import scipy.io.wavfile as wav

## Gradual interference entering an anomaly zone (narrowband noise 6-8 kHz) (assignment text)
## White noise, band-pass filtered to 6-8 kHz with an IIR Butterworth filter, saved as a 16-bit wav file.


def whiteNoise(duration: float, Fs: int = 44100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """White noise.

    Gaussian samples (mean 0, std 1), all independent, so the spectrum is flat.

    Args:
        duration (float): Length in seconds.
        Fs (int, default 44100): Sampling frequency.
        seed (int, default 0): Random seed so track is identical every run.

    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """
    N = int(round(duration * Fs))
    time_axis = np.arange(N) / Fs
    rng = np.random.default_rng(seed) # fixed seed -> same noise every run, so the final track is reproducible
    data = rng.standard_normal(N)

    return data, time_axis


def butterBandPass(f_low: float = 6000, f_high: float = 8000, order: int = 4, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """IIR Butterworth band-pass, designed as an analog filter and converted with the bilinear transform.

    The band edges are pre-warped first (6 kHz -> 6394 Hz, 8 kHz -> 8996 Hz), so after the
    bilinear transform the -3 dB points land on 6 and 8 kHz. Order 4 gives 8 poles, all inside
    the unit circle (largest |p| about 0.95), so the filter is stable.

    Args:
        f_low (float, default 6000): Lower band edge in Hz (-3 dB).
        f_high (float, default 8000): Upper band edge in Hz (-3 dB).
        order (int, default 4): Butterworth order.
        Fs (int, default 44100): Sampling frequency.

    Returns:
        tuple[np.ndarray, np.ndarray]: filter coefficients b, a.
    """
    T = 1 / Fs
    w_low = (2 / T) * np.tan(2 * np.pi * f_low * T / 2) # pre-warped, rad/s
    w_high = (2 / T) * np.tan(2 * np.pi * f_high * T / 2) # pre-warped, rad/s
    b_s, a_s = signal.butter(order, [w_low, w_high], btype="bandpass", analog=True)
    b, a = signal.bilinear(b_s, a_s, fs=Fs)

    return b, a


def bandPassNoise(noise: np.ndarray, Fs: int = 44100, order: int = 4) -> np.ndarray:
    """Band-pass filters noise to 6-8 kHz with the IIR Butterworth from butterBandPass.

    Args:
        noise (np.ndarray): Input noise from whiteNoise.
        Fs (int, default 44100): Sampling frequency.
        order (int, default 4): Butterworth order.

    Returns:
        np.ndarray: The filtered noise.
    """
    b, a = butterBandPass(6000, 8000, order, Fs)

    return signal.lfilter(b, a, noise)


def saveWav(file_name: str, x: np.ndarray, Fs: int = 44100, peak: float = 0.5) -> None:
    """Saves x as a 16-bit wav file, scaled to the given peak level (1 = full scale).

    Args:
        file_name (str): Name of the wav file.
        x (np.ndarray): Signal.
        Fs (int, default 44100): Sampling frequency.
        peak (float, default 0.5): Peak level.
    """
    x_out = peak * x / np.max(np.abs(x))
    wav.write(file_name, Fs, (x_out * 32767).astype(np.int16))
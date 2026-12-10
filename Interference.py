import numpy as np
import CommonFuncs as dsp
import scipy.signal as signal

## Gradual interference entering an anomaly zone (narrowband noise 6-8 kHz) (assignment text)
## White noise, and then bandpass filtered to 6-8 kHz, and then we need to add it to the radio music

def whiteNoise(duration: float, Fs: int = 44100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """White noise.
    
    Args:
        duration (float): Length in seconds.
        Fs (int, default 44100): Sampling frequency.
        seed (int, default 0): Random seed so track is identical every run.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """
    N = int(round(duration * Fs))
    time_axis = np.arange(N) / Fs
    rng = np.random.default_rng(seed) # fixed seed = same noise every run, so final track is the same ( just so BAstian doesn't get a file different from ours when generating)
    data = rng.standard_normal(N)
    
    return data, time_axis
    
def butterBandPass(f_low: float = 6000, f_high: float = 8000, order: int = 4, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """IIR Butterworth band-pass, designed as an analog filter and converted with the bilinear transform.

    Args:
        f_low (float, default 6000): Lower band edge in Hz (-3 dB).
        f_high (float, default 8000): Upper band edge in Hz (-3 dB).
        order (int, default 4): Butterworth order (a band-pass of order 4 has 8 poles).
        Fs (int, default 44100): Sampling frequency.

    Returns:
        tuple[np.ndarray, np.ndarray]: filter coefficients b, a.
    """
    T = 1 / Fs
    w_low = (2 / T) * np.tan(2 * np.pi * f_low * T / 2)
    w_high = (2 / T) * np.tan(2 * np.pi * f_high * T / 2)
    b_s, a_s = signal.butter(order, [w_low, w_high], btype="bandpass", analog=True)
    b, a = signal.bilinear(b_s, a_s, fs=Fs)
    
    return b, a


    
def bandPassNoise(noise: np.ndarray, Fs: int = 44100, order: int = 4) -> np.ndarray:
    """Band-pass filters noise to 6-8 kHz with an IIR Butterworth filter

    Args:
        noise (np.ndarray): Input noise from whiteNoise.
        Fs (int, default 44100): Sampling frequency.
        order (int, default 4): Butterworth order (a band-pass of order 4 has 8 poles).

    Returns:
        np.ndarray: The filtered noise.
    """
    b, a = butterBandPass(6000, 8000, order, Fs)
    
    return signal.lfilter(b, a, noise)

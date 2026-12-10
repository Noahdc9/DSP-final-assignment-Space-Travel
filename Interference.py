import numpy as np
import scipy.signal as signal

## Gradual interference entering an anomaly zone (narrowband noise 6-8 kHz) (assignment text)
## White noise band-passed to 6-8 kHz (IIR Butterworth), and an FIR band-stop that removes it again.

def whiteNoise(duration: float, Fs: int = 44100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """White noise.

    Gaussian samples (mean 0, std 1), all independent, so the spectrum is flat.
    Same white Gaussian noise as in Week 7 and Week 11 (rng.standard_normal).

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

def prewarp(f: float, Fs: int = 44100) -> float:
    """Pre-warp a digital frequency f (Hz) to the analog frequency (rad/s) used before the bilinear transform.

    The bilinear transform maps the whole analog frequency axis into 0 to Fs/2, so frequencies get
    shifted down, more the closer they are to Fs/2. Designing the analog filter at
    w_a = (2/T) * tan(w_d * T / 2) puts the edges back at the right digital frequency.

    Args:
        f (float): Digital frequency in Hz.
        Fs (int, default 44100): Sampling frequency.

    Returns:
        float: Pre-warped analog frequency in rad/s.
    """
    T = 1 / Fs
    return (2 / T) * np.tan(2 * np.pi * f * T / 2)

def butterBandPass(f_low: float = 6000, f_high: float = 8000, order: int = 4, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """IIR Butterworth band-pass, designed as an analog filter and converted with the bilinear transform.

    Butterworth because the passband is maximally flat, so all of 6-8 kHz gets the same level.
    Order 4 (8 poles): -28 dB at 5 kHz and -23 dB at 9 kHz, so the noise stays narrowband.
    Order 2 only gives -14/-12 dB there, and order 6 is steeper but puts the poles closer
    to the unit circle (0.97) without being needed.

    The band edges are pre-warped first (6 kHz -> 6394 Hz, 8 kHz -> 8996 Hz), so after the
    bilinear transform the -3 dB points land on 6 and 8 kHz. All 8 poles are inside
    the unit circle (largest |p| about 0.95), so the filter is stable.

    Args:
        f_low (float, default 6000): Lower band edge in Hz (-3 dB).
        f_high (float, default 8000): Upper band edge in Hz (-3 dB).
        order (int, default 4): Butterworth order.
        Fs (int, default 44100): Sampling frequency.

    Returns:
        tuple[np.ndarray, np.ndarray]: filter coefficients b, a.
    """
    w_low = prewarp(f_low, Fs)
    w_high = prewarp(f_high, Fs)
    b_s, a_s = signal.butter(order, [w_low, w_high], btype="bandpass", analog=True)
    b, a = signal.bilinear(b_s, a_s, fs=Fs)

    return b, a

def bandPassNoise(noise: np.ndarray, Fs: int = 44100, order: int = 4) -> np.ndarray:
    """Band-pass filters noise to 6-8 kHz with the IIR Butterworth from butterBandPass.

    White noise has a flat PSD, so after the filter the PSD is just |H(f)|^2: the noise
    only has power in 6-8 kHz, which is the narrowband noise of the anomaly.
    The band is 2 kHz of the 22.05 kHz up to Fs/2, so the std drops from 1 to about
    sqrt(2000 / 22050) = 0.3.
    
    Args:
        noise (np.ndarray): Input noise from whiteNoise.
        Fs (int, default 44100): Sampling frequency.
        order (int, default 4): Butterworth order.

    Returns:
        np.ndarray: The filtered noise.
    """
    b, a = butterBandPass(6000, 8000, order, Fs)

    return signal.lfilter(b, a, noise)

def firBandStop(f_low: float = 6000, f_high: float = 8000, N: int = 201, Fs: int = 44100) -> np.ndarray:
    """FIR band-stop, designed with the frequency sampling method.

    1. Set the ideal response on the N DFT bins: 1 everywhere, 0 in the stopband.
    2. ifft gives the impulse response, which is real because H is symmetric.
    3. np.roll by (N-1)/2 centres it, so the filter is causal with linear phase.
    4. Multiply by a Hamming window, so the stopband is deeper and the music gets less ripple.

    N = 201 (odd) gives a centre sample and linear phase, with a delay of (N-1)/2 = 100 samples
    (2.3 ms). The transition width is about 3.3 * Fs / N = 720 Hz.
    For the 5-9 kHz stopband: Hamming gives at least 56 dB attenuation in 6-8 kHz and 0.02 dB
    ripple below 4 kHz. Without a window (rectangular) it is only 32 dB, with 0.27 dB ripple.
    N = 101 gives 49 dB and a twice as wide transition.

    Args:
        f_low (float, default 6000): Lower edge of the stopband in Hz.
        f_high (float, default 8000): Upper edge of the stopband in Hz.
        N (int, default 201): Number of coefficients (odd, so the filter has a centre sample).
        Fs (int, default 44100): Sampling frequency.

    Returns:
        np.ndarray: filter coefficients h (use with signal.lfilter(h, 1, x)).
    """
    f = np.abs(np.fft.fftfreq(N, 1 / Fs))
    H = np.ones(N) # ideal response: pass everything
    H[(f >= f_low) & (f <= f_high)] = 0 # except the stopband
    h = np.fft.ifft(H) # impulse response (real, since H is symmetric)
    h = np.roll(h.real, (N - 1) // 2) # centre it -> causal, linear phase
    return h * np.hamming(N) # window to reduce the ripples

def removeInterference(x: np.ndarray, N: int = 201, Fs: int = 44100) -> np.ndarray:
    """Removes the 6-8 kHz interference with the FIR band-stop from firBandStop.

    FIR here and IIR for making the noise: the FIR has linear phase, so the music is only
    delayed (2.3 ms) and not phase distorted, and it is always stable. For making the noise
    phase doesn't matter, so the IIR is used there: 8 poles give a steep band-pass with few
    coefficients.
    The stopband is 5-9 kHz, 1 kHz wider than the interference on each side, because the
    IIR band-pass also leaves some noise just outside 6-8 kHz.

    Args:
        x (np.ndarray): Signal with interference.
        N (int, default 201): Number of FIR coefficients.
        Fs (int, default 44100): Sampling frequency.

    Returns:
        np.ndarray: The filtered signal.
    """
    h = firBandStop(5000, 9000, N, Fs) # 1 kHz wider on each side to also remove the edges
    return signal.lfilter(h, 1, x)

def reduction(before: np.ndarray, after: np.ndarray) -> float:
    """How much lower the power of after is than before, in dB.

    Args:
        before (np.ndarray): Signal before filtering (the interference alone).
        after (np.ndarray): The same signal after filtering.

    Returns:
        float: Reduction in dB.
    """
    return 10 * np.log10(np.mean(before**2) / np.mean(after**2))

def gradual(x: np.ndarray, ramp_time: float, Fs: int = 44100) -> np.ndarray:
    """Ramp x up from -60 dB to full level over the first ramp_time seconds.

    The ramp is linear in dB, so the level rises by the same number of dB every second.
    A linear ramp in amplitude would already be at -6 dB halfway, so most of the
    change would happen right at the start.

    Args:
        x (np.ndarray): Signal to ramp in, e.g. the interference.
        ramp_time (float): Length of the ramp in seconds.
        Fs (int, default 44100): Sampling frequency.

    Returns:
        np.ndarray: The ramped signal.
    """
    n = int(ramp_time * Fs)
    gain = np.ones(len(x))
    gain[:n] = 10 ** (np.linspace(-60, 0, n) / 20) # from -60 dB up to 0 dB
    return x * gain

def showPrewarping(f_low: float = 6000, f_high: float = 8000, order: int = 4, Fs: int = 44100) -> None:
    """Print the pre-warped edges and the gain at the edges with and without pre-warping.

    Args:
        f_low (float, default 6000): Lower band edge in Hz.
        f_high (float, default 8000): Upper band edge in Hz.
        order (int, default 4): Butterworth order.
        Fs (int, default 44100): Sampling frequency.
    """
    for fx in [f_low, f_high]:
        w_d = 2 * np.pi * fx
        w_a = prewarp(fx, Fs)
        print(fx, "Hz:", round(w_d), "rad/s ->", round(w_a), "rad/s =", round(w_a / (2 * np.pi)), "Hz")

    b, a = butterBandPass(f_low, f_high, order, Fs)                    # with pre-warping
    b_s, a_s = signal.butter(order, [2 * np.pi * f_low, 2 * np.pi * f_high], btype="bandpass", analog=True)
    b_np, a_np = signal.bilinear(b_s, a_s, fs=Fs)                      # without pre-warping

    f_check = [f_low, (f_low + f_high) / 2, f_high]
    _, H = signal.freqz(b, a, worN=f_check, fs=Fs)
    _, H_np = signal.freqz(b_np, a_np, worN=f_check, fs=Fs)
    print("with pre-warping:   ", np.round(20 * np.log10(np.abs(H)), 1), "dB at", f_check, "Hz")
    print("without pre-warping:", np.round(20 * np.log10(np.abs(H_np)), 1), "dB at", f_check, "Hz")
import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav
from scipy.signal import hilbert, convolve

## Camera feed: the ship's name on the hull, seen as a mirror image (assignment text)
## The name is recorded, its envelope is sampled into symmetric bars, and the bars are drawn as the "logo" on the hull.
## Based on the individual assignment 1 ("Sound is art").

def recordName(file_name: str, duration: float = 3, Fs: int = 44100) -> None:
    """Records the ship's name from the microphone and saves it as a 16-bit wav file.

    Args:
        file_name (str): Name of the wav file, e.g. "shipname.wav".
        duration (float, default 3): Length of the recording in seconds.
        Fs (int, default 44100): Sampling frequency.
    """
    import sounddevice as sd
    x = sd.rec(int(duration * Fs), samplerate=Fs, channels=1, dtype="float32")[:, 0]
    sd.wait()
    peak = np.max(np.abs(x))
    if peak == 0:
        raise ValueError("The recording is completely silent - check the microphone")
    x = x / peak * 0.9 # normalise, with some headroom so it can't clip
    wav.write(file_name, Fs, (x * 32767).astype(np.int16)) # 16 bit


def readName(file_name: str) -> tuple[np.ndarray, int]:
    """Reads the recording of the name as float between -1 and 1 (first channel if stereo).

    Args:
        file_name (str): Name of the wav file.

    Returns:
        tuple[np.ndarray, int]: signal and sampling frequency.
    """
    Fs, data = wav.read(file_name)
    if data.dtype == np.int16:
        x = data / 32768
    elif data.dtype == np.int32:
        x = data / 2147483648
    else:
        x = data.astype(float)
    if x.ndim > 1:
        x = x[:, 0] # stereo -> first channel
    return x, Fs


def envelope(x: np.ndarray) -> np.ndarray:
    """Envelope of x: the absolute value of the analytic signal (Hilbert transform).

    Args:
        x (np.ndarray): Signal.

    Returns:
        np.ndarray: The envelope, how loud the signal is at each sample.
    """
    return np.abs(hilbert(x))


def envelopeBars(env: np.ndarray, n_bars: int = 13) -> np.ndarray:
    """Samples the envelope into n_bars bar heights.

    The envelope is low-pass filtered with a moving average as long as one bar before downsampling,
    so each bar is the average of its segment and not just one sample (anti-aliasing).

    Args:
        env (np.ndarray): Envelope from envelope().
        n_bars (int, default 13): Number of bars.

    Returns:
        np.ndarray: Bar heights, normalised so the tallest bar is 1.
    """
    segment = int(len(env) / n_bars)
    env_smooth = convolve(env, np.ones(segment)) # moving average (sum) over one segment
    heights = env_smooth[segment - 1 : n_bars * segment : segment] # downsample: one value per segment
    return heights / np.max(heights)


def plotShipName(heights: np.ndarray, title: str = "") -> None:
    """Draws the bars symmetric around zero, next to their mirror image (what the outside camera shows).

    Args:
        heights (np.ndarray): Bar heights from envelopeBars.
        title (str, optional): Title, e.g. the ship's name.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, h, label in zip(axes, [heights, heights[::-1]], ["Name on the hull", "Camera feed (mirror image)"]):
        for n in range(len(h)):
            ax.plot([n + 1, n + 1], [-h[n], h[n]], color="black", linewidth=150 / len(h), solid_capstyle="round")
        ax.set_xlim(0, len(h) + 1)
        ax.set_ylim(-1.2, 1.2)
        ax.axis("off")
        ax.set_title(label)
    fig.suptitle(title)
    plt.show()

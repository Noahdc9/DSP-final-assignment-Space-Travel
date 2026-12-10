import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
#default case for our project.

#for pydocs
time_axis = np.ndarray
data = np.ndarray

def sineGen(bF: float, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """Sinusoid generation for continous playback.

    Args:
        bF (float): Base frequency.
        Fs (int, optional): Sampling frequency. Defaults to 44100.

    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """    
    time_axis = np.arange(Fs)/Fs
    data = np.sin(2 * np.pi * bF * time_axis)
    return data, time_axis


def squareGen(bF: float, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """Square generation for continous playback.

    Args:
        bF (float): Base frequency.
        Fs (int, optional): Sampling frequency. Defaults to 44100.

    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """
    time_axis = np.arange(Fs)/Fs
    data = np.sign(np.sin(2 * np.pi * bF * time_axis)) #sign turns value to either 1 or -1 :)
    return data, time_axis


def triangleGen(bF: float, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """A generator for triangle waves.

    Args:
        bF (float): Base frequency.
        Fs (int, optional): Sampling frequency. Defaults to 44100.

    Returns:
        tuple[np.ndarray, np.ndarray]: .
    """
    
    time_axis = np.arange(Fs)/Fs
    data = 2/np.pi * np.arcsin(np.sin((2*np.pi*time_axis*bF)))
    return data,time_axis


def sawtoothGen(bF: float, Fs: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """A generator for sawtooth waves.

    Args:
        bF (float): Base frequency.
        Fs (int, optional): Sampling frequency. Defaults to 44100.

    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """        
    
    time_axis = np.arange(Fs)/Fs
    data = 2 * ((time_axis * bF) % 1.0) - 1
    
    return data, time_axis

newData = np.ndarray
def ADSRGen(data, ADSR, Fs=44100, toneState=None,atklevel=1,susLevel=0.5,):
    data_1d = np.asarray(data, dtype=np.float64).ravel()
    n = len(data_1d)
    if n == 0:
        return data_1d


  ##if we have actual values of adsr, we need to know the total time the filter is handling, and the total time of the chord.

    atk_len = int(round(Fs * ADSR[0]))
    dec_len = int(round(Fs * ADSR[1]))
    sus_len = int(round(Fs * ADSR[2]))
    rel_len = int(round(Fs * ADSR[3]))

    attack_ramp = np.linspace(0.0, 1.0, atk_len, dtype=np.float64)
    decay_ramp = np.linspace(1.0, susLevel, dec_len, dtype=np.float64)
    sustain_ramp = np.full(sus_len, susLevel, dtype=np.float64)
    release_ramp = np.linspace(susLevel, 0.0, rel_len, dtype=np.float64)

    mask = np.concatenate([attack_ramp, decay_ramp, sustain_ramp, release_ramp])

    mask = mask[:n] if len(mask) >= n else np.concatenate([mask, np.zeros(n - len(mask))])
    return data_1d * mask
      
#for pydocs
fourierData = np.ndarray
frequencyBin = np.ndarray
def fourierHandle(data: np.ndarray, Fs = 44100, windowing: bool = False, chunks: int = 42) -> tuple[np.ndarray, np.ndarray]: # tuple[fourierData,frequencyBin]:# 42 because its the answer to everything
    """idk

    Args:
        data (np.array[int]): Input signal
        Fs (int, optional): Sampling fequency. Defaults to 44100.
        windowing (bool, optional): Does this window. Defaults to False.
        chunks (int, optional): How many chuncks/bins should be made. Defaults to 42.

    Returns:
        tuple[np.ndarray, np.ndarray]: Fourier data and freqency bins
    """    
    #we make windowing possible, but since we generate one second of data and dont expect it to be interrupted,
    #we dont really need windowing. We can indeed run it on the entire second of audio.
    if windowing:
        chunkSize = Fs / chunks 
        frames = chunks*2
        chunksList =[]
        for i in range(frames):
                chunksList.append(data[i*(chunkSize/2):])
        window = np.hamming(len(data))
        windowedData = window * data
    
        fourierData = np.fft.rfft(windowedData)
    
    else:
        fourierData = np.fft.rfft(data)
    
    freq = np.fft.rfftfreq(len(data), 1 / Fs)
    
    return fourierData, freq  
    
   
##FILTERIIINGG
#for pydocs
filteredData = np.ndarray
def filtering(data: np.ndarray, freq: np.ndarray, type: str,order: int, cutoff: int, upperCutoff: int = 0)->list[int]:
    """Takes non-DB convered, fourier-transformed, normalized data and the corresponding frequency components and filters it either using a low or highpass.
    Ensure that freq and data are same lengths; otherwise filtermask will pad the data, and you will have issues later.
    
    Args:
        data (np.array[int]): The fourier transformed data.
        freq (np.array[int]): The frequency components of the fft data.
        type (str): Can be 'low', 'both' and 'high'.
        order (int): The order of the exponential in the cutoff of the filter.
        cutoff (int): The desired cutoff frequency.
        upperCutoff (int, optional): _description_. Defaults to 0.

    Raises:
        ValueError: If 'type' is not valid.

    Returns:
        list[int]: the data array, now filtered.
    """    

    if (type == 'low'):
        filterMask = 1.0 / np.sqrt(1.0 + (freq / cutoff) ** (2 * order))
        filteredData = data * filterMask
        
    elif type == 'high':
        filterMask = np.zeros_like(freq, dtype=float)
        mask = freq != 0
        filterMask[mask] = 1.0 / np.sqrt(1.0 + (cutoff / freq[mask]) ** (2 * order))
        filteredData = data * filterMask
        
    elif type == 'both':
        lowMask = 1.0 / np.sqrt(1.0 + (freq / upperCutoff) ** (2 * order))
        highMask = 1.0 / np.sqrt(1.0 + (cutoff / freq) ** (2 * order))
        filterMask = lowMask*highMask
        filteredData = data*filterMask
    else:
        raise ValueError("Type was not 'low', 'both' or 'high'.")

    return filteredData



def bandPass(data: np.ndarray, freq: np.ndarray, lowerBandFreq: int, upperBandFreq: int, Q: int) -> list[int]:
    """Takes data, frequency bins in fourier and lower/upper bandfrequencies, aswell as a Q (sharpness) and returns filtered data.

    Args:
        data (np.array[int]): The fourier transformed data.
        freq (np.array[int]): The frequency bins.
        lowerBandFreq (int): The lower frequency of the bandpass.
        upperBandFreq (int): The upper frequency of the bandpass.
        Q (int): The steepness of the bandPass.

    Returns:
        list[int]: The filtered data
    """
    
    f0 = np.floor(((upperBandFreq + lowerBandFreq) / 2)) #find the central frequency - floor it so we get one frequency at all times.)
    std = f0 / (2 * Q)#std deviation
    filterMask = np.exp(-(freq - f0)**2/ (2*std**2)) #formula for bandpass dropoff.
    filteredData = data * filterMask
    return filteredData
    
def allPass(data: np.ndarray, freq: np.ndarray, type: str = "linear", center: float = 1_000.0, width: int = 500) -> list[int]:
    """An all pass filter

    Args:
        data (np.array[int]): The fourier transformed data.
        freq (np.array[int]): The frequency bins.
        type (str, optional): Determines the type. Can be 'pole' or 'linear'. Defaults to "linear".
        center (float, optional): IDK. Defaults to 1_000.0.
        width (int, optional): IDK. Defaults to 500.

    Raises:
        ValueError: If 'type' is not valid.

    Returns:
        list[int]: The data array, now filtered.
    """    
    if type == "pole":
        normDist = (freq - center) / width
        phase_curve = -2.0*np.arctan(normDist)
    elif type == "linear":
        phase_curve = np.linspace(0.0,1.0,len(freq))
    #elif type == "Phaser": maybe do later?
    else:
        raise ValueError("Type was not 'pole' or 'linear'.")

    
    phases = np.angle(data) + phase_curve 
    phases[0] = 0.0
    phases[-1] = 0.0
    
    filteredData = np.abs(data) * np.exp(1j*phases)   
        
    return filteredData

#just a function to get back to timedomain, which creates a time axis for convenience.
def backToTheFromTime(fourierData)-> tuple[time_axis,data]:
    out = np.fft.irfft(fourierData)
    t = np.linspace(0,1,len(out))
    return t,out


## interference stuff

def plotPSD(signals: list, labels: list, Fs: int = 44100, nperseg: int = 4096) -> None:
    """Plots the Welch PSD of one or more signals in the same figure.

    Args:
        signals (list): Signals to plot, e.g. [noise, bp].
        labels (list): Legend label for each signal.
        Fs (int, optional): Sampling frequency. Defaults to 44100.
        nperseg (int, optional): Samples per Welch segment. Defaults to 4096 (about 11 Hz resolution at 44.1 kHz).
    """
    for x, label in zip(signals, labels):
        f, P = signal.welch(x, Fs, nperseg=nperseg)
        plt.plot(f, 10 * np.log10(P), label=label)
    plt.xlabel("frequency / Hz"); plt.ylabel("PSD / dB/Hz")
    plt.legend(); plt.show()


def plotPoleZero(b: np.ndarray, a: np.ndarray) -> None:
    """Pole-zero plot of a filter with the unit circle. Prints the largest pole magnitude (< 1 means stable).

    Args:
        b (np.ndarray): Numerator coefficients.
        a (np.ndarray): Denominator coefficients.
    """
    zeros = np.roots(b)                                           # zeros: roots of the numerator
    poles = np.roots(a)                                           # poles: roots of the denominator
    theta = np.linspace(0, 2 * np.pi, 400)
    plt.plot(np.cos(theta), np.sin(theta), "k--", linewidth=0.8)  # unit circle
    plt.plot(zeros.real, zeros.imag, "o", fillstyle="none", label="zeros")
    plt.plot(poles.real, poles.imag, "x", label="poles")
    plt.axis("equal"); plt.legend()
    plt.xlabel("real part"); plt.ylabel("imaginary part")
    plt.show()
    print("largest pole magnitude:", np.max(np.abs(poles)))

def plotSpectrogram(x: np.ndarray, Fs: int = 44100, title: str = "", nperseg: int = 1024, f_max: float = 12000) -> None:
    """Spectrogram of x in dB (Hann window, 50 % overlap).

    nperseg sets the trade-off between frequency and time resolution: frequency resolution is
    Fs / nperseg and the frame length is nperseg / Fs. 1024 gives 43 Hz and 23 ms: fine enough
    to see the 6-8 kHz band edges and the harmonics of the notes, and short enough to see
    drop-outs. 4096 would give 11 Hz but 93 ms frames, so short drop-outs smear out.
    The PSD uses 4096 instead, because the noise doesn't change over time, so only
    frequency resolution matters there.

    Args:
        x (np.ndarray): Signal.
        Fs (int, optional): Sampling frequency. Defaults to 44100.
        title (str, optional): Plot title.
        nperseg (int, optional): Samples per frame. Defaults to 1024.
        f_max (float, optional): Highest frequency shown in Hz. Defaults to 12000.
    """
    f, t, S = signal.spectrogram(x, Fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    S_db = 10 * np.log10(S + 1e-12)
    plt.pcolormesh(t, f, S_db, shading="gouraud", vmin=S_db.max() - 80, vmax=S_db.max())
    plt.ylim(0, f_max)
    plt.xlabel("time / s"); plt.ylabel("frequency / Hz")
    plt.title(title)
    plt.colorbar(label="power / dB")
    plt.show()


def plotSpectrograms(signals: list, titles: list, Fs: int = 44100, nperseg: int = 1024, f_max: float = 12000) -> None:
    """Spectrograms of several signals next to each other, on the same dB scale.

    Same parameters as plotSpectrogram (Hann window, 50 % overlap, 1024 samples per frame).

    Args:
        signals (list): Signals to plot.
        titles (list): Title for each spectrogram.
        Fs (int, optional): Sampling frequency. Defaults to 44100.
        nperseg (int, optional): Samples per frame. Defaults to 1024.
        f_max (float, optional): Highest frequency shown in Hz. Defaults to 12000.
    """
    spectra = [signal.spectrogram(x, Fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2) for x in signals]
    top = max(np.max(10 * np.log10(S + 1e-12)) for _, _, S in spectra)    # common colour scale for all panels
    fig, axes = plt.subplots(1, len(signals), figsize=(5 * len(signals), 4), sharey=True, constrained_layout=True)
    for ax, (f, t, S), title in zip(axes, spectra, titles):
        mesh = ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="gouraud", vmin=top - 80, vmax=top)
        ax.set_ylim(0, f_max)
        ax.set_xlabel("time / s")
        ax.set_title(title)
    axes[0].set_ylabel("frequency / Hz")
    fig.colorbar(mesh, ax=axes, label="power / dB")
    plt.show()

def ramp(n: int) -> np.ndarray:
    """Raised-cosine ramp from 0 to 1. Flip it with [::-1] (in blackout function) to go from 1 to 0.

    Args:
        n (int): Length of the ramp in samples.

    Returns:
        np.ndarray: The ramp.
    """
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))

def blackout(x: np.ndarray, Fs: int = 44100, start: float = 0.0, fadeOut: float = 1, dead: float = 2, fadeIn: float = 1) -> tuple[np.ndarray, np.ndarray]:
    """Blackout: audio -> fade out -> dead (silence) -> fade in -> audio.

    Args:
        x (np.ndarray): Mono signal, e.g. the radio music or white noise.
        Fs (int, default 44100): Sampling frequency.
        start (float, default 0.0): Start of the fade out in seconds.
        fadeOut (float, default 1): Length of the fade out in seconds.
        dead (float, default 2): Length of the dead noise in seconds.
        fadeIn (float, default 1): Length of the fade in in seconds.

    Returns:
        tuple[np.ndarray, np.ndarray]: data and time axis.
    """
    gain = np.concatenate([
        ramp(int(fadeOut * Fs))[::-1], # fade out, 1 -> 0
        np.zeros(int(dead * Fs)), # dead, no signal
        ramp(int(fadeIn * Fs)), # fade in, 0 -> 1
    ])
    data = np.array(x, dtype=float) # copy, so we don't change the original
    i = int(start * Fs)
    j = min(i + len(gain), len(data)) # stop at the end of the signal
    data[i:j] *= gain[:j - i]
    time_axis = np.arange(len(data)) / Fs

    return data, time_axis
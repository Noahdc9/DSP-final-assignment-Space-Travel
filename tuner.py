#Imports
import numpy as np
#For signal processing
from scipy.io import wavfile
from scipy.signal import find_peaks, correlate, hilbert


#For reading all .wav files and build a dataset around it
import json
from pathlib import Path

DB_PATH = Path("instrument_features.json")

MATCH_FEATURES = ["odd_even", "attack_time", "release_time"]

notes = ["C0", "C#0","D0","D#0","E0","F0","F#0","G0","G#0","A0","A#0","B0",
         "C1", "C#1","D1","D#1","E1","F1","F#1","G1","G#1","A1","A#1","B1",
         "C2", "C#2","D2","D#2","E2","F2","F#2","G2","G#2","A2","A#2","B2",
         "C3", "C#3","D3","D#3","E3","F3","F#3","G3","G#3","A3","A#3","B3",
         "C4", "C#4","D4","D#4","E4","F4","F#4","G4","G#4","A4","A#4","B4",
         "C5", "C#5","D5","D#5","E5","F5","F#5","G5","G#5","A5","A#5","B5",
         "C6", "C#6","D6","D#6","E6","F6","F#6","G6","G#6","A6","A#6","B6",
         "C7", "C#7","D7","D#7","E7","F7","F#7","G7","G#7","A7","A#7","B7",
         "C8", "C#8","D8","D#8","E8","F8","F#8","G8","G#8","A8","A#8","B8"]

frequencies_notes = [
    # Octave 0
    16.35, 17.32, 18.35, 19.45, 20.60, 21.83, 23.12, 24.50, 25.96, 27.50, 29.14, 30.87,
    # Octave 1
    32.70, 34.65, 36.71, 38.89, 41.20, 43.65, 46.25, 49.00, 51.91, 55.00, 58.27, 61.74,
    # Octave 2
    65.41, 69.30, 73.42, 77.78, 82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47,
    # Octave 3
    130.81, 138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00, 207.65, 220.00, 233.08, 246.94,
    # Octave 4
    261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99, 392.00, 415.30, 440.00, 466.16, 493.88,
    # Octave 5
    523.25, 554.37, 587.33, 622.25, 659.25, 698.46, 739.99, 783.99, 830.61, 880.00, 932.33, 987.77,
    # Octave 6
    1046.50, 1108.73, 1174.66, 1244.51, 1318.51, 1396.91, 1479.98, 1567.98, 1661.22, 1760.00, 1864.66, 1975.53,
    # Octave 7
    2093.00, 2217.46, 2349.32, 2489.02, 2637.02, 2793.83, 2959.96, 3135.96, 3322.44, 3520.00, 3729.31, 3951.07,
    # Octave 8
    4186.01, 4434.92, 4698.64, 4978.03, 5274.04, 5587.65, 5919.91, 6271.93, 6644.88, 7040.00, 7458.62, 7902.13]

def closestNote(frequency):
    # Find the index closest element in the list of frequencies from C0 to B8.
    index_closest_note = np.abs(frequencies_notes - frequency).argmin() 
    
    #Equivalent node
    closest_node = frequencies_notes[index_closest_note]
    #Return both index and which note is closest.
    closest_node_name = notes[index_closest_note]
    #Deviation in cents
    deviation_cents = 1200 * np.log2(frequency / closest_node)
    
    return index_closest_note, closest_node, closest_node_name, deviation_cents



def fundamental_freq_finder(frame, fs):
    #The signal needs to be centered around 0 so it doesnt create an error in the correlation.
    frame = frame - np.mean(frame)
    
    
    # The mode is set to "full" so it goes over the whole signal
    # Because it is set to "full" it starts sliding it's signal from the far left
    # (Which technicaly is backwards in time) 
    # To the far right which is forward in time
    # This means our correlation array is 2X-1 the length of the original (Centered around 0)
    correlation = correlate(frame, frame, mode="full")
    
    # Since the mode is "full" we won't use any of the negative 'lags' or shifts
    # We will then only use the values from positive shifts which is the second half of the correlation values-
    correlation = correlation[int(len(correlation) / 2):]
    
    
    
    # Since each lag means 1 shift, which means 1/fs in period, we can define a search window based on
    # the lowest note (16.35Hz: C0) and the highest note (7902.13Hz: B8), and only try to find the fundamental frequency within these frequencies.
    # This works since each number in the correlation array corresponds to 1 more shift or lag. 
    # The minimum frequency 16.35 then corresponds to approx 2697 shifts (with fs=44100).
    
    
    min_lag = int(fs / 7902.13) # The lowest lag has the highest frequency
    max_lag = int(fs / 16.35) # The highest lag has the lowest frequency
    
    
    # I make sure only to search within valid ranges of lags 
    # since each index corresponds a lag, i can splice the array to only have the valid correlations using the min_lag and max_lag as edges for the splicing.
    correlation_search = correlation[min_lag:max_lag]
    # Though now i need to remember that index 0 does not equal a lag of 0, but a lag of min_lag.
    # This means i need to add the value of min_lag back, otherwise i would get a wrong index/lag
    
    
    
    #I will then use the find_peaks method from scipy to find a peak in the array. It returns the indexes of all the best peaks.
    
    peaks, _ = find_peaks(correlation_search)
    if len(peaks) == 0:# silent frame, or no periodicity in the lag range
        return None
    
    # The best peak (with the best correlation to the original signal) is then the index or lag, of the fundamental frequency
    # I find it by finding which peak (of the peaks found by find_peaks) is the highest. 
    
    best_peak = peaks[np.argmax(correlation_search[peaks])]
    
    #I will add the offset from splicing the array to min_lag:max_lag
    
    # This result is the amount of shifts that have the highest correlation to the original signal, and therefore (problably) the fundamental period
    true_peak = best_peak + min_lag
    
    # Convert the fundamental period into the fundamental frequenct
    f0 = fs / true_peak
    
    return f0




# Use the method above to find the best frequency over the whole sound instead of a single frame
# Do this by calculating for every frame of the signal
def fundamental_freq_finder_full(data, fs):
    #Frame_index or the search window
    frame_index = 0
    freq = []
    # As long as no overflow occurs, find the frequency for the next 4096 and add them to the found
    while (frame_index + 4096) < (len(data)):
        frame = fundamental_freq_finder(data[frame_index:frame_index+4096],fs)
        if frame is not None:
            freq.append(frame)
        frame_index += 4096

    # Since <4096 elements almost always arem't searched since it doesn't always line up. search these last elements
    if (frame_index != len(data)):
        freq.append(fundamental_freq_finder(data[frame_index:len(data)],fs))

    # Find the most common reoccuring fundamental frequency and return this
    f0 = max(set(freq),key=freq.count)

    return f0

def odd_even_harmonics(data_fft, freqs, f0):
    mag_data = 20 * np.log10(np.abs(data_fft) / np.abs(data_fft).max())
    amplitudes = []
    for i in range(1,11):
        fh = i * f0
        if fh >= freqs[-1]:# stay below Nyquist
            break
        
        band = (freqs >= fh * 0.95) & (freqs <= fh * 1.05)
        amplitudes.append(np.max(mag_data[band]))
    
    dev = [amplitudes[h - 1] - 0.5 * (amplitudes[h - 2] + amplitudes[h]) for h in range(2, len(amplitudes), 2)]
    d = float(np.mean(dev))
    return d

def attack_time(data, samplerate, low = 0.1, high = 0.9):
    delta_A = np.max(data) - data[0]#uses the amplitude at 0.00s as the baseline amplitude. to find the change in amplitude between silence and max
    above10 = np.min(data) + (low * delta_A) # Finds the value above 10%
    above90 = np.min(data) + (high * delta_A)# Value above 90%

    i10 = int(np.argmax(data >= above10)) #find first index above 10% amplitude relative to the start,
    i90 = int(np.argmax(data >= above90))# Find first 90% amplitude relative to the start.
    
    return (i90 - i10) / samplerate # Returns the att_time

def release_time(data,samplerate,high = 0.6, low = 0.1):
    delta_A = np.max(data) - data[0]#uses the amplitude at 0.00s as the baseline amplitude.
    
    below60 = np.min(data) + (high * delta_A)
    below10 = np.min(data) + (low * delta_A)
    
    #NOTE some AI use was used to find the release_time of a signal.
    peak_idx = int(np.argmax(data))
    tail = data[peak_idx:]# only look after the peak
    i_high = np.where(tail >= below60)[0][-1]# last sample still above 60%
    i_low = np.where(tail >= below10)[0][-1]
    
    return (i_low - i_high) / samplerate # Returns the rel_time

def load_wav(path):
    """Read a wav file as a mono float array scaled to about [-1, 1]."""
    fs, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        x = x.astype(float) / max(abs(info.min), info.max)
    else:
        x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)  # stereo -> mono
    return fs, x

def compute_envelope(x, fs, silence_s=0.05):
    """Hilbert envelope with the pre-note level at 0 and the peak at 1.
    """
    n0 = max(1, min(int(silence_s * fs), len(x) // 10))
    x = x - np.mean(x[:n0]) # remove DC offset
    env = np.abs(hilbert(x))
    floor = np.mean(env[:n0])
    env = (env - floor) / (env.max() - floor)
    return np.clip(env, 0, 1)

def extract_features(path):
    """Compute all features for one wav file."""
    fs, x = load_wav(path)
    env = compute_envelope(x, fs)

    f0 = fundamental_freq_finder_full(x, fs)
    n = len(x)
    data_fft = np.fft.rfft(x * np.hanning(n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    return {
        "f0": float(f0),
        "odd_even":float(odd_even_harmonics(data_fft, freqs, f0)),
        "attack_time": float(attack_time(env, fs)),
        "release_time": float(release_time(env, fs)),
    }
    


def classify(path, db_path=DB_PATH):
    """Rank instruments by distance to the stored feature vectors.

    Features are z-scored using the table's mean/std so that seconds and
    ratios carry comparable weight, then the nearest stored note per
    instrument is found.
    Returns a list of (instrument, distance, closest_file), best first.
    """
    records = json.loads(Path(db_path).read_text())
    records = [r for r in records if all(np.isfinite(r[k]) for k in MATCH_FEATURES)]
    if not records:
        raise SystemExit("The lookup table has no usable entries.")

    ref = np.array([[r[k] for k in MATCH_FEATURES] for r in records])
    mean, std = ref.mean(axis=0), ref.std(axis=0)
    std[std == 0] = 1.0  # avoid dividing by zero for constant features

    feats = extract_features(path)
    query = np.array([feats[k] for k in MATCH_FEATURES])

    dist = np.linalg.norm((ref - mean) / std - (query - mean) / std, axis=1)

    best = {}
    for r, d in zip(records, dist):
        if r["instrument"] not in best or d < best[r["instrument"]][0]:
            best[r["instrument"]] = (d, r["file"])

    return sorted(
        ((inst, d, f) for inst, (d, f) in best.items()),
        key=lambda t: t[1],
    )

def analyseTimeframe(x, fs):
    wavfile.write('soundanalysed.wav',fs,x)
    return classify("soundanalysed.wav")



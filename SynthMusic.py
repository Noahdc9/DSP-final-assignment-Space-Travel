import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from IPython.display import Audio, display
import CommonFuncs as CF


###TONETABLE
SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def build_tone_map(start_octave: int = 2, end_octave: int = 8, a4_hz: float = 440.0) -> dict[str, float]:
    tone_map: dict[str, float] = {}
    for octave in range(start_octave, end_octave + 1):
        for semitone, note in enumerate(SHARPS):
            # A4 is MIDI note 69; C4 is MIDI note 60
            midi_note = (octave + 1) * 12 + semitone
            freq = a4_hz * (2.0 ** ((midi_note - 69) / 12.0))
            tone_map[f"{note}{octave}"] = round(freq, 3)
    return tone_map
    #generate audio for all chords. make audio of chords
    #chords are as follows:
    #[Tone#1, Tone#1_type(sin/sq/tri/saw), Tone#2, Tone#2_type(sin/sq/tri/saw), etc.]
    
toneMap = build_tone_map() 
    
    
def audioGeneration(loop=30, chords=[], intervals=[], adsr=[], passType =[]):
    """
    Audiogenerator. Generates audio at a certain length, from given chords, intervals, and lengths.
    Also handles ADSR and filtering, based on inputs.
    
    Args:
        loop(int). how long the final audio to be generated has to be.
        chords(list((str, int,str,int,...),(str,int,str,int,....))). what tones to play in each chord (str), and what tonegenerator (int from 1-4).
        chordLengths(list(float)). How long to play each chord.
        intervals(list(float)). How long to pause between chords.
        adsr(list(float)). the parameters of ADSR.
        passType(list(str,int)). the type of filter (low, high or both) and the cutoff frequency.
    """
    
    ##if we dont pass enough adsr and filter types equivalent to the chords we want, then we pad them with the last entry.
    while(len(adsr) < len(chords)):
        adsr.append(adsr[-1])
    while((len(passType)//2)<len(chords)):
        passType.append(passType[-1])
    #first ensure equal chords and chordlengths count.


    chordLengths = []
    if(len(chords)>len(adsr)):
        print("not enough defined lengths, assuming pure sustain(half volume) for a second.")
        for i in range(len(chords) - len(adsr)):
            adsr.append([0,0,1,0])
    if(len(adsr)>len(chords)):
        for i in range(len(adsr)-len(chords)):
            adsr.pop()

    for i in range(len(chords)):
        chordLengths.append( adsr[i][0] + adsr[i][1]+adsr[i][2] + adsr[i][3])

#    if(len(chordLengths)>len(chords)):
 #       print("too many chordlengths. truncating")
  #      for i in range(len(chords)-len(chordLengths)):
   #         chordLengths.pop()
    
    #second we ensure we have a common amount of chords to intervals.
    #count if intervals should be exactly (chords - 1).
    if(len(chords)> (len(intervals)+1)):
        print("more chords than intervals; truncating final chords.")
        for i in range(len(chords)-len(intervals)):
            chords.pop()
    if(len(intervals) >= len(chords)):
        print("more intervals than needed, truncating list")
        for i in range((len(intervals)+1)-len(chords)):
            intervals.pop()            
    
    
    

    d = np.array([], dtype=np.float64)
    
    for i in range(len(chords)):
        chordLengths[i] = adsr[i][0] + adsr[i][1]+adsr[i][2] + adsr[i][3]
        #if chord is poorly made...
        if len(chords)% 2 != 0:
            print("chord was uneven length, exiting...")
            return -1,-1
        
        
        tones = CF.sineGen(0,44100)  
        for k in range(len(chords[i])//2):
            #make a list of the tones
            
            ##append to tones        
            #dependent on what second param is(1=sin,2=sq,3=tri,4=saw)
            
            match (chords[i][(k*2+1)]):
                case 1:
                    temp, _ = (CF.sineGen(toneMap[chords[i][(k*2)]]))    
                    temp = temp / (len(chords[i])/2)                   
                case 2:
                    temp, _ = (CF.squareGen(toneMap[chords[i][(k*2)]]))          
                    temp = temp / (len(chords[i])/2)                   
                                   
                case 3:
                    temp, _ = (CF.triangleGen(toneMap[chords[i][(k*2)]]))
                    temp = temp / (len(chords[i])/2)                   
                    
                case 4:
                    temp, _ = (CF.sawtoothGen(toneMap[chords[i][(k*2)]]))
                    temp = temp / (len(chords[i])/2)                   
                    
            tones += temp
            
            
            
        ##multiply to chord length
        chord_wave = np.asarray(np.tile(tones, int(chordLengths[i]//1)),dtype=np.float64).ravel()[:int(chordLengths[i]*44100)]
            ##filtering on audio - hardcoded for now, but can be changed.
        tones = chord_wave
        time_tones = tones
        if(len(adsr[i]) > 0):
            tones = CF.ADSRGen(tones,adsr[i],44100)
            fourier_tones, tones_bin = CF.fourierHandle(tones)
            if(passType[i*2] in ["low","high","both"] and (20000 > passType[i*2+1] > 10)): ##ensure it is a valid string and a valid pass (between 20k and 10hz...)
                fourier_tones = CF.filtering(fourier_tones,tones_bin,passType[i*2],order=2,cutoff=passType[i*2+1])
                _,time_tones = CF.backToTheFromTime(fourier_tones)
            else:
                fourier_tones = CF.filtering(fourier_tones,tones_bin,"low",order=10,cutoff=5000)
                _,time_tones = CF.backToTheFromTime(fourier_tones)
        
        
        ###not anymore, done before ADSR and filter
        # multiply with chord length.
        #chord_wave = np.asarray(np.tile(time_tones, chordLengths[i] if chordLengths[i]%1 == 0 else chordLengths[i]+1 ),dtype=np.float64).ravel()[:chordLengths[i]*44100]
        d = np.concatenate([d, time_tones])
        #append spacing between chords.
        if(i != len(intervals)):
            d = np.concatenate([d, (np.zeros(44100*intervals[i]))])
    totalTime = 0
    for i in range(len(chordLengths)):
        totalTime += chordLengths[i]
    print(totalTime)   
    
    ###now loop until time needed is reached.
    while(totalTime < loop):
        d = np.concatenate([d,d])
        totalTime += totalTime
        
    
    if (totalTime > loop):
        d = d[:loop*44100]
    
    t = np.arange(len(d))/44100
    return t,d   
    

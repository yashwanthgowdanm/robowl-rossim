"""Offline voice input: pocketsphinx with a small cricket grammar (no internet, no API key)."""
import wave
import numpy as np

GRAMMAR = """#JSGF V1.0;
grammar robowl;
public <order> = [please] bowl (a | an) [old ball | new ball] <delivery> [at <num>] [on <line>] [on a <pitch> pitch] [with the (left | right) arm];
<delivery> = out swinger | in swinger | reverse swing | yorker | bouncer | off cutter | leg cutter |
             off break | leg break | straight ball;
<num> = sixty | seventy | seventy five | eighty | eighty five | ninety | ninety five | one hundred |
        one hundred and (five | ten | fifteen | twenty);
<line> = off stump | leg stump | middle stump;
<pitch> = green | dusty | hard;
"""
WORDS = {"sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
         "five": 5, "ten": 10, "fifteen": 15, "twenty": 20}


def _digits(text):
    """'at one hundred and ten' -> 'at 110'"""
    out, n = [], None
    for w in text.split():
        if w in WORDS:
            n = (n or 0) + WORDS[w]
            if n in (10, 20) and out and out[-1] == "one":
                n += 100
            continue
        if w == "and" and n:
            continue
        if n is not None:
            if out and out[-1] == "one":
                out.pop()
            out.append(str(n)); n = None
        out.append(w)
    if n is not None:
        if out and out[-1] == "one":
            out.pop()
        out.append(str(n))
    return " ".join(out)


PRONOUNCE = {"yorker": "Y AO R K ER", "bouncer": "B AW N S ER", "swinger": "S W IH NG ER",
             "cutter": "K AH T ER", "dusty": "D AH S T IY", "stump": "S T AH M P"}
LEVELS = (100, 40, 250)        # room-tone levels tried in turn


def _decoder():
    from pocketsphinx import Decoder
    dec = Decoder(samprate=16000, lm=None, loglevel="FATAL",
                  wip=0.2)
    for w, ph in PRONOUNCE.items():
        if dec.lookup_word(w) is None:
            dec.add_word(w, ph, False)
    # British and Indian English: no r after a vowel, rounder o
    for w, ph in (("yorker", "Y AO K AH"), ("swinger", "S W IH NG AH"), ("bouncer", "B AW N S AH"), ("cutter", "K AH T AH"),
                  ("off", "AO F"), ("arm", "AA M"), ("hard", "HH AA D"), ("on", "AA N"), ("reverse", "R IH V AH S"), ("hundred", "HH AH N D R AH D"), ("dusty", "D AH S T IH")):
        dec.add_word(w + "(9)", ph, False)
    dec.add_word("a(9)", "AH", True)
    dec.add_jsgf_string("robowl", GRAMMAR)
    dec.activate_search("robowl")
    return dec


def _decode(pcm):
    """Listens several times with slightly different settings and takes the majority view."""
    a0 = np.frombuffer(pcm, np.int16).astype(float)
    peak = np.abs(a0).max() if len(a0) else 0
    if peak < 300:
        return ""
    votes = []
    for i, level in enumerate(LEVELS):
        dec = _decoder()
        # room tone either side: without it the decoder clips the last words of the sentence
        a = np.concatenate([np.zeros(6000), a0*(18000/peak), np.zeros(8000)])
        a = a + np.random.default_rng(i).normal(0, level, len(a))
        dec.start_utt(); dec.process_raw(a.clip(-32767, 32767).astype(np.int16).tobytes(), full_utt=True); dec.end_utt()
        h = dec.hyp()
        if h and h.hypstr:
            votes.append((_digits(h.hypstr), h.score))
    if not votes:
        return ""
    texts = [v[0] for v in votes]
    return max(votes, key=lambda v: (texts.count(v[0]), v[1]))[0]


def from_wav(path):
    """Transcribe a 16 kHz mono 16-bit WAV file."""
    with wave.open(path if hasattr(path, "read") else str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError("need a 16 kHz mono 16-bit WAV (ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)")
        return _decode(w.readframes(w.getnframes()))


def from_mic(seconds=5):
    """Record from the default microphone, then transcribe. Needs `pip install sounddevice`."""
    import sounddevice as sd
    print(f"Listening for {seconds} s...")
    a = sd.rec(int(seconds*16000), samplerate=16000, channels=1, dtype="int16")
    sd.wait()
    return _decode(a.tobytes())

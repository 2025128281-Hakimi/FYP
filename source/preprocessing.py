import librosa
import noisereduce as nr
import numpy as np

TARGET_SR = 16000


def load_audio(path: str, target_sr: int = TARGET_SR):
    audio, sr = librosa.load(path, sr=target_sr)
    return audio, sr


def reduce_noise(audio: np.ndarray, sr: int) -> np.ndarray:
    return nr.reduce_noise(y=audio, sr=sr)


def trim_silence(audio: np.ndarray, top_db: int = 25) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed


def normalize(audio: np.ndarray) -> np.ndarray:
    return librosa.util.normalize(audio)


def clean_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """The same cleaning steps the server applies to a live recording."""
    audio = reduce_noise(audio, sr)
    audio = trim_silence(audio)
    audio = normalize(audio)
    return audio


def preprocess_audio(path: str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    audio, sr = load_audio(path, target_sr)
    return clean_audio(audio, sr), sr


def _colored_noise(n: int, rng: np.random.RandomState) -> np.ndarray:
    """White, pink or brown noise (like a fan, room hum or a laptop's own noise)."""
    white = rng.randn(n)
    kind = rng.choice(["white", "pink", "brown"])
    if kind == "white":
        return white
    spectrum = np.fft.rfft(white)
    freqs = np.maximum(np.fft.rfftfreq(n), 1.0 / n)
    spectrum /= np.sqrt(freqs) if kind == "pink" else freqs
    return np.fft.irfft(spectrum, n)


def augment_audio(audio: np.ndarray, sr: int, rng: np.random.RandomState) -> np.ndarray:
    """Makes a clean TED clip sound like it was played through a speaker and recorded by a
    laptop mic in a room, so the model learns from audio like what the website receives.
    Speed and pitch are NOT changed, because they decide the clip's rubric label."""
    from scipy.signal import butter, fftconvolve, sosfilt

    audio = audio.astype(np.float64)

    # 1. Room echo (reverb): a short decaying random impulse response, 0.15-0.6 s long.
    if rng.rand() < 0.7:
        rt = rng.uniform(0.15, 0.6)
        t = np.arange(int(rt * sr)) / sr
        ir = rng.randn(len(t)) * np.exp(-6.9 * t / rt)
        ir[0] = 1.0
        wet = fftconvolve(audio, ir)[:len(audio)]
        audio = wet * (np.max(np.abs(audio)) / (np.max(np.abs(wet)) + 1e-9))

    # 2. Small speaker / laptop mic: cuts the deep bass and the very high treble.
    if rng.rand() < 0.7:
        low = rng.uniform(150, 300)
        high = rng.uniform(4000, 7000)
        sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
        audio = sosfilt(sos, audio)

    # 3. Background noise at a signal-to-noise ratio of 10-30 dB (10 = noisy, 30 = quiet).
    snr_db = rng.uniform(10, 30)
    noise = _colored_noise(len(audio), rng)
    speech_power = np.mean(audio ** 2) + 1e-12
    noise_power = np.mean(noise ** 2) + 1e-12
    audio = audio + noise * np.sqrt(speech_power / (noise_power * 10 ** (snr_db / 10)))

    # 4. Volume change (some speakers are loud, some soft).
    audio = audio * rng.uniform(0.3, 1.0)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <path_to_audio.wav>")
        sys.exit(1)

    audio, sr = preprocess_audio(sys.argv[1])
    print(f"Processed audio: {len(audio) / sr:.2f} seconds at {sr} Hz")

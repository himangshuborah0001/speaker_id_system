import time
import librosa
import torch
from transformers import AutoProcessor, AutoModelForAudioFrameClassification

MODEL_ID = "nvidia/Nemotron-3-Diarization"
AUDIO_FILE = "hard_radio.wav"

print("1. Loading audio...")
audio, sr = librosa.load(AUDIO_FILE, sr=16000, mono=True)
duration = len(audio) / sr
print(f"   Audio length: {duration:.2f} seconds")

print("2. Loading Nemotron 3 Diarization on CPU (first run downloads ~400 MB)...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForAudioFrameClassification.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32
).to("cpu")
model.eval()
print(f"   Model loaded in {time.time() - t0:.2f} seconds")

print("3. Running diarization on CPU...")
t1 = time.time()
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
inputs = {k: v.to("cpu") for k, v in inputs.items()}

with torch.inference_mode():
    outputs = model(**inputs)

segments = processor.extract_speaker_dict(outputs.logits)[0]
elapsed = time.time() - t1
print(f"   Done in {elapsed:.2f} seconds (Speed: {duration / elapsed:.2f}x real-time)\n")

# Sort and check for overlapping speech
segments.sort(key=lambda s: float(s["Start"]))
for i, seg in enumerate(segments):
    start = float(seg["Start"])
    end = float(seg["End"])
    spk = seg["Speaker"]
    overlap = any(
        i != j and start < float(other["End"]) and end > float(other["Start"])
        for j, other in enumerate(segments)
    )
    tag = " [OVERLAP]" if overlap else ""
    print(f"SPEAKER_{spk:02d} | {start:6.2f}s -> {end:6.2f}s{tag}")
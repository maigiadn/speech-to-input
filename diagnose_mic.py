r"""
Voice Dictation - Mic + VAD diagnostic

Chay: venv\Scripts\python.exe diagnose_mic.py [device_index]
Noi vao micro va xem cot RMS / VAD co nhay len khong.
"""

import sys
import time
import numpy as np
import sounddevice as sd
import torch

from config import Config

DURATION = 20   # giay ghi am
LEAD_IN = 10    # giay dem nguoc truoc khi ghi

CR = "\r"


def main():
    cfg = Config()
    sr = cfg.sample_rate
    chunk = cfg.chunk_size
    device = int(sys.argv[1]) if len(sys.argv) > 1 else None

    print("=== Input devices ===")
    default_in = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            active = i == device if device is not None else i == default_in
            print(f" {'*' if active else ' '} [{i:>2}] {d['name']}")
    print()

    dev_info = sd.query_devices(device if device is not None else default_in)
    print(f"Dang dung : {dev_info['name']}")
    print(f"SR={sr} chunk={chunk} vad_threshold={cfg.vad_threshold}")
    print("Loading Silero VAD...")
    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )

    for i in range(LEAD_IN, 0, -1):
        print(CR + f"Bat dau ghi sau {i:>2}s... ", end="", flush=True)
        time.sleep(1)
    print(CR + f"NOI VAO MICRO NGAY BAY GIO ({DURATION}s)..." + " " * 10)
    print()

    n_chunks = int(DURATION * sr / chunk)
    speech_chunks = 0
    peak_seen = 0.0
    rms_top = []
    last_print = 0.0

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                        blocksize=chunk, device=device) as stream:
        for _ in range(n_chunks):
            audio, _over = stream.read(chunk)
            audio = audio.flatten()
            ac = audio - audio.mean()          # bo DC offset
            rms = float(np.sqrt((ac ** 2).mean()))
            rms_top.append(rms)
            peak_seen = max(peak_seen, float(np.abs(ac).max()))
            prob = model(torch.from_numpy(audio), sr).item()
            if prob >= cfg.vad_threshold:
                speech_chunks += 1

            now = time.time()
            if now - last_print > 0.12:
                last_print = now
                bars = int(min(rms / 0.05, 1.0) * 40)
                flag = "SPEECH" if prob >= cfg.vad_threshold else "      "
                line = f"RMS {rms:.4f} |{'#' * bars:<40}| VAD {prob:.2f} {flag}"
                print(CR + line, end="", flush=True)

    rms_top.sort()
    p95 = rms_top[int(len(rms_top) * 0.95)]

    print()
    print()
    print("=== KET QUA ===")
    print(f"Peak (da bo DC)  : {peak_seen:.4f}")
    print(f"RMS p95          : {p95:.4f}")
    print(f"Chunk co speech  : {speech_chunks}/{n_chunks}")

    if peak_seen < 0.02:
        print()
        print("=> MICRO GAN NHU KHONG CO TIN HIEU.")
        print("   Windows Settings > System > Sound > Input:")
        print("   chon dung thiet bi, bo mute, keo Input volume len 80-100.")
        print("   Hoac thu index khac: python diagnose_mic.py 14")
    elif speech_chunks == 0:
        print()
        print("=> CO TIN HIEU NHUNG VAD KHONG NHAN RA GIONG NOI.")
        print(f"   Ha vad_threshold trong ~/.voice-dictation/config.json")
        print(f"   tu {cfg.vad_threshold} xuong 0.25.")
    else:
        print()
        print("=> MICRO VA VAD HOAT DONG BINH THUONG.")
        print("   Loi nam o buoc sau (Whisper hoac paste text).")


if __name__ == "__main__":
    main()

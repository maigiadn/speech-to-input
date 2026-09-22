"""
Voice Dictation - Configuration Module
Quản lý cấu hình ứng dụng, lưu/load từ file JSON.
"""

import json
import os

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".voice-dictation")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

DEFAULT_CONFIG = {
    # Model settings
    "model_size": "small",
    "language": "vi",
    "device": "cuda",          # "cuda" | "cpu" | "auto"
    "compute_type": "auto",    # "auto" = chon loai tot nhat GPU/CPU ho tro

    # Hotkey
    "hotkey": "ctrl+shift+a",

    # VAD settings
    "vad_threshold": 0.45,
    "silence_duration": 0.7,
    "min_speech_duration": 0.3,

    # Audio settings
    "sample_rate": 16000,
    "chunk_duration_ms": 32,
    # Ten thiet bi thu am (None = thiet bi mac dinh cua Windows).
    # Luu theo ten thay vi index vi index thay doi moi khi cam/rut thiet bi.
    "input_device": None,
    # Canh bao neu micro khong nghe thay gi sau ngan nay giay (0 = tat)
    "silence_warning_seconds": 60,

    # Loc ket qua Whisper khong dang tin (chong hallucination)
    # Whisper bia ra cau quang cao YouTube khi audio qua yeu; hai nguong duoi
    # dung chinh do tu tin cua model de loai chung.
    "max_no_speech_prob": 0.6,
    "min_avg_logprob": -1.0,

    # Performance
    "beam_size": 3,
    "max_segment_duration": 30,

    # System settings
    "run_at_startup": False,
}


class Config:
    """Application configuration with persistence."""

    def __init__(self):
        self._config = DEFAULT_CONFIG.copy()
        self.load()

    @property
    def chunk_size(self):
        return int(self._config["sample_rate"] * self._config["chunk_duration_ms"] / 1000)

    def load(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    self._config.update(saved)
            except (json.JSONDecodeError, IOError):
                pass

    def save(self):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(self._config, f, indent=2, ensure_ascii=False)

    def get(self, key, default=None):
        return self._config.get(key, default)

    def set(self, key, value):
        self._config[key] = value

    def __getattr__(self, name):
        if name.startswith("_"):
            return super().__getattribute__(name)
        if name in ("load", "save", "get", "set", "chunk_size"):
            return super().__getattribute__(name)
        return self._config.get(name)

    def __repr__(self):
        return f"Config({self._config})"

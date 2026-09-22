"""
Voice Dictation - STT Engine
faster-whisper model cho speech-to-text.
Auto-detects CUDA availability and falls back to CPU.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


# Thu tu uu tien khi compute_type trong config khong dung duoc
_COMPUTE_PREFERENCE = {
    "cuda": ("float16", "int8_float16", "int8", "float32"),
    "cpu": ("int8", "float32"),
}


def _supported_compute_types(device):
    import ctranslate2
    return set(ctranslate2.get_supported_compute_types(device))


def _resolve_device(config):
    """
    Chon device + compute_type, uu tien dung config truoc.

    config.device = "auto" -> tu do chon. Nguoc lai thu dung device duoc yeu
    cau; neu compute_type yeu cau khong duoc ho tro thi ha xuong loai tot nhat
    con dung duoc va ghi ro trong log (thay vi im lang bo qua config).
    """
    requested_device = (config.device or "auto").strip().lower()
    requested_ct = (config.compute_type or "").strip().lower()
    if requested_ct == "auto":
        requested_ct = ""

    if requested_device == "cpu":
        candidates = ["cpu"]
    else:
        candidates = ["cuda", "cpu"]

    for device in candidates:
        try:
            supported = _supported_compute_types(device)
        except Exception as e:
            logger.warning(f"CTranslate2 {device} not available: {e}")
            continue
        if not supported:
            continue

        honours_request = requested_device in (device, "auto")

        if honours_request and requested_ct in supported:
            logger.info(f"Using {device} ({requested_ct}) from config.")
            return device, requested_ct

        for compute_type in _COMPUTE_PREFERENCE[device]:
            if compute_type not in supported:
                continue
            if honours_request and requested_ct:
                logger.warning(
                    f"compute_type '{requested_ct}' khong duoc ho tro tren "
                    f"{device} (co: {sorted(supported)}), dung '{compute_type}'."
                )
            elif device == requested_device or requested_device == "auto":
                logger.info(
                    f"Using {device} ({compute_type}) - loai tot nhat duoc ho tro."
                )
            else:
                logger.warning(
                    f"{requested_device} khong dung duoc, chuyen sang "
                    f"{device} ({compute_type})."
                )
            return device, compute_type

    logger.warning("No supported compute type found, defaulting to cpu/int8.")
    return "cpu", "int8"


class STTEngine:
    """Speech-to-Text engine using faster-whisper."""

    def __init__(self, config):
        self.config = config
        self.model = None
        self._loaded = False
        self._actual_device = None
        self._actual_compute_type = None

    def load_model(self):
        """Lazy-load the Whisper model with auto device detection."""
        if self._loaded:
            return

        from faster_whisper import WhisperModel

        # Resolve device from config, falling back only when needed
        device, compute_type = _resolve_device(self.config)
        self._actual_device = device
        self._actual_compute_type = compute_type

        logger.info(
            f"Loading faster-whisper '{self.config.model_size}' "
            f"on {device} ({compute_type})..."
        )

        try:
            self.model = WhisperModel(
                self.config.model_size,
                device=device,
                compute_type=compute_type,
            )
            self._loaded = True
            logger.info(f"Model loaded successfully on {device}!")

        except Exception as e:
            logger.warning(f"Failed to load on {device}: {e}")

            # Fallback to CPU if GPU failed
            if device != "cpu":
                logger.info("Falling back to CPU...")
                self._actual_device = "cpu"
                self._actual_compute_type = "int8"
                self.model = WhisperModel(
                    self.config.model_size,
                    device="cpu",
                    compute_type="int8",
                )
                self._loaded = True
                logger.info("Model loaded successfully on CPU!")

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio segment to text."""
        if not self._loaded:
            self.load_model()

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        duration = len(audio) / self.config.sample_rate
        if duration < self.config.min_speech_duration:
            return ""

        try:
            segments, info = self.model.transcribe(
                audio,
                language=self.config.language,
                beam_size=self.config.beam_size,
                vad_filter=False,
                without_timestamps=True,
                condition_on_previous_text=False,
            )

            texts = []
            for segment in segments:
                text = segment.text.strip()
                if text:
                    texts.append(text)

            result = " ".join(texts)
            if result:
                logger.info(f"[{duration:.1f}s] {result}")
            return result

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""

    def is_loaded(self) -> bool:
        return self._loaded

    def describe(self) -> str:
        """Mo ta device dang thuc su dung (de log dung su that)."""
        if not self._loaded:
            return "chua nap"
        return f"{self._actual_device} ({self._actual_compute_type})"

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            logger.info("Model unloaded.")

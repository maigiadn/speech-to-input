"""
Voice Dictation - STT Engine
faster-whisper model cho speech-to-text.
Auto-detects CUDA availability and falls back to CPU.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


def _detect_best_device():
    """Detect the best device and compute type for CTranslate2."""
    try:
        import ctranslate2
        supported = ctranslate2.get_supported_compute_types("cuda")
        if "float16" in supported:
            logger.info("CTranslate2 CUDA support detected (float16)")
            return "cuda", "float16"
        elif "int8" in supported:
            logger.info("CTranslate2 CUDA support detected (int8)")
            return "cuda", "int8"
        elif supported:
            ct = supported.pop()
            logger.info(f"CTranslate2 CUDA support detected ({ct})")
            return "cuda", ct
    except Exception as e:
        logger.warning(f"CTranslate2 CUDA not available: {e}")

    # Fallback to CPU
    try:
        import ctranslate2
        supported = ctranslate2.get_supported_compute_types("cpu")
        if "int8" in supported:
            return "cpu", "int8"
        elif "float32" in supported:
            return "cpu", "float32"
    except Exception:
        pass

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

        # Auto-detect best device
        device, compute_type = _detect_best_device()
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

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            logger.info("Model unloaded.")

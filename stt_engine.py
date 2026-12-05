"""
Voice Dictation - STT Engine
faster-whisper model cho speech-to-text.
Auto-detects CUDA availability and falls back to CPU.
"""

import logging
import re
import unicodedata
import numpy as np

logger = logging.getLogger(__name__)

# Whisper duoc huan luyen tren rat nhieu phu de YouTube, nen khi audio qua yeu
# hoac qua nhieu nhieu no thuong "doc thuoc long" cac cau ket video thay vi
# thua nhan la khong nghe ra gi. Day la cac cau lap lai nhieu nhat voi
# tieng Viet - so khop sau khi bo dau va chuan hoa khoang trang.
_HALLUCINATION_PHRASES = [
    "ghien mi go",
    "hay subscribe cho kenh",
    "dang ky kenh",
    "subscribe cho kenh",
    "ung ho kenh",
    "de khong bo lo nhung video hap dan",
    "cam on cac ban da theo doi",
    "cam on cac ban da xem video",
    "hen gap lai cac ban trong video tiep theo",
    "hen gap lai o video sau",
    "chuc cac ban xem video vui ve",
    "an nut like va dang ky",
    "like va subscribe",
]


def _normalize(text):
    """Bo dau, ha chu thuong, gop khoang trang - de so khop on dinh."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def is_hallucination(text):
    """True neu text khop mot cau quang cao YouTube quen thuoc."""
    normalized = _normalize(text)
    if not normalized:
        return False
    return any(phrase in normalized for phrase in _HALLUCINATION_PHRASES)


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
                if not text:
                    continue

                # Whisper bao ro no tin bao nhieu. Doan bia thuong co
                # no_speech_prob cao hoac avg_logprob rat thap - bo chung di
                # thay vi go ra man hinh cua nguoi dung.
                no_speech = getattr(segment, "no_speech_prob", 0.0)
                avg_logprob = getattr(segment, "avg_logprob", 0.0)

                if no_speech > self.config.max_no_speech_prob:
                    logger.info(
                        f"Bo qua (no_speech_prob={no_speech:.2f} > "
                        f"{self.config.max_no_speech_prob}): {text}"
                    )
                    continue

                if avg_logprob < self.config.min_avg_logprob:
                    logger.info(
                        f"Bo qua (avg_logprob={avg_logprob:.2f} < "
                        f"{self.config.min_avg_logprob}): {text}"
                    )
                    continue

                if is_hallucination(text):
                    logger.info(
                        f"Bo qua (cau quang cao YouTube quen thuoc, "
                        f"no_speech={no_speech:.2f}, logprob={avg_logprob:.2f}): "
                        f"{text}"
                    )
                    continue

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

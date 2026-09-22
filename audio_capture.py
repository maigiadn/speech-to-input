"""
Voice Dictation - Audio Capture + VAD
Thu âm micro real-time, dùng Silero VAD phát hiện giọng nói.
"""

import logging
import threading
import time
import numpy as np

logger = logging.getLogger(__name__)

# Silero VAD được nạp một lần và dùng chung cho mọi lần bật dictation.
# Nạp sẵn lúc khởi động app để lần bật đầu tiên không phải chờ.
_vad_model = None
_vad_lock = threading.Lock()

# Dưới ngưỡng này coi như micro không có tín hiệu (đã trừ DC offset).
SILENT_LEVEL = 0.02


def load_vad_model():
    """Nạp (và cache) Silero VAD. An toàn khi gọi từ nhiều thread."""
    global _vad_model
    with _vad_lock:
        if _vad_model is None:
            import torch
            logger.info("Loading Silero VAD model...")
            _vad_model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            logger.info("Silero VAD loaded.")
        return _vad_model


def list_input_devices():
    """Trả về [(index, name)] các thiết bị thu, bỏ trùng tên."""
    import sounddevice as sd

    devices = []
    seen = set()
    try:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] < 1:
                continue
            # Một số driver (Bluetooth hands-free) nhét cả xuống dòng vào tên,
            # làm vỡ nhãn menu tray.
            name = " ".join(d["name"].split())
            if not name or name in seen:
                continue
            seen.add(name)
            devices.append((i, name))
    except Exception as e:
        logger.error(f"Could not list input devices: {e}")
    return devices


def resolve_input_device(name):
    """Đổi tên thiết bị đã lưu thành index. None = dùng mặc định hệ thống."""
    if not name:
        return None
    for index, dev_name in list_input_devices():
        if dev_name == name:
            return index
    logger.warning(
        f"Input device '{name}' not found, falling back to system default."
    )
    return None


class AudioCapture:
    """Captures audio from mic, uses Silero VAD to detect speech segments."""

    def __init__(self, config, on_segment_complete, on_warning=None):
        """
        Args:
            config: App configuration
            on_segment_complete: callback(np.ndarray) called with complete speech segment
            on_warning: callback(str) khi micro có vẻ không hoạt động
        """
        self.config = config
        self.on_segment_complete = on_segment_complete
        self.on_warning = on_warning
        self.is_recording = False
        self._thread = None
        self._state_lock = threading.Lock()
        self._stop_requested = threading.Event()

        self._vad_model = None

        # State for speech detection
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0
        self._buffered_sample_count = 0

        # Watchdog: theo dõi xem micro có thực sự nghe thấy gì không
        self._watch_started_at = 0.0
        self._watch_peak = 0.0
        self._watch_vad_peak = 0.0
        self._segments_seen = 0
        self._warned = False

    def _load_vad(self):
        self._vad_model = load_vad_model()

    def start(self):
        """Start audio capture in background thread."""
        with self._state_lock:
            if self.is_recording:
                return True

        self._load_vad()

        # Loading VAD can take a while. The user may turn dictation off while
        # it is loading, so do not open the microphone after a pending stop.
        with self._state_lock:
            if self._stop_requested.is_set():
                logger.info("Audio capture start cancelled.")
                return False
            self.is_recording = True
            self._reset_state()
            self._reset_watchdog()
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
        logger.info("Audio capture started.")
        return True

    def stop(self, flush=False):
        """Stop audio capture."""
        self._stop_requested.set()
        with self._state_lock:
            self.is_recording = False
            thread = self._thread

        if thread and thread is not threading.current_thread():
            thread.join(timeout=3)

        with self._state_lock:
            if self._thread is thread:
                self._thread = None

        if flush:
            self._flush_buffer()
        else:
            # Turning dictation off must discard partial speech, otherwise it
            # can still be transcribed after the microphone appears disabled.
            self._reset_state()
        logger.info(
            f"Audio capture stopped. ({self._segments_seen} segment(s) sent, "
            f"mic peak={self._watch_peak:.4f})"
        )

    def _reset_state(self):
        """Reset speech detection state."""
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0
        self._buffered_sample_count = 0
        if self._vad_model is not None:
            self._vad_model.reset_states()

    def _reset_watchdog(self):
        self._watch_started_at = time.monotonic()
        self._watch_peak = 0.0
        self._watch_vad_peak = 0.0
        self._segments_seen = 0
        self._warned = False

    def _flush_buffer(self):
        """Process remaining audio in buffer."""
        if self._speech_buffer and self._speech_sample_count > 0:
            min_samples = int(self.config.min_speech_duration * self.config.sample_rate)
            if self._speech_sample_count >= min_samples:
                segment = np.concatenate(self._speech_buffer)
                self.on_segment_complete(segment)
        self._speech_buffer = []
        self._speech_sample_count = 0
        self._buffered_sample_count = 0

    def _record_loop(self):
        """Main recording loop."""
        import sounddevice as sd

        chunk_size = self.config.chunk_size
        sr = self.config.sample_rate
        device = resolve_input_device(self.config.input_device)

        try:
            dev_name = sd.query_devices(
                device if device is not None else sd.default.device[0]
            )["name"]
        except Exception:
            dev_name = "unknown"

        try:
            with sd.InputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                blocksize=chunk_size,
                device=device,
            ) as stream:
                logger.info(
                    f"Microphone stream opened: '{dev_name}' "
                    f"(SR={sr}, chunk={chunk_size})"
                )
                while self.is_recording and not self._stop_requested.is_set():
                    audio_chunk, overflowed = stream.read(chunk_size)
                    if overflowed:
                        logger.warning("Audio buffer overflow!")
                    audio_chunk = audio_chunk.flatten()
                    self._process_chunk(audio_chunk)

        except Exception as e:
            logger.error(f"Audio capture error on '{dev_name}': {e}")
            self.is_recording = False
            self._warn(f"Không mở được micro '{dev_name}': {e}")

    def _warn(self, message):
        logger.warning(message)
        if self.on_warning:
            try:
                self.on_warning(message)
            except Exception as e:
                logger.error(f"Warning callback failed: {e}")

    def _check_watchdog(self):
        """Cảnh báo một lần nếu micro không nghe thấy gì sau N giây."""
        if self._warned or self._segments_seen:
            return
        limit = self.config.silence_warning_seconds or 0
        if limit <= 0:
            return
        if time.monotonic() - self._watch_started_at < limit:
            return

        self._warned = True
        if self._watch_peak < SILENT_LEVEL:
            self._warn(
                f"Micro không có tín hiệu sau {limit}s "
                f"(peak={self._watch_peak:.4f}). Kiểm tra thiết bị thu trong "
                f"menu tray hoặc Windows Sound settings."
            )
        else:
            self._warn(
                f"Có tín hiệu nhưng chưa nhận ra giọng nói sau {limit}s "
                f"(peak={self._watch_peak:.4f}, VAD max={self._watch_vad_peak:.2f}, "
                f"ngưỡng={self.config.vad_threshold}). Thử hạ vad_threshold."
            )

    def _process_chunk(self, chunk: np.ndarray):
        """Process a single audio chunk through VAD."""
        import torch

        # Get speech probability from VAD
        tensor = torch.from_numpy(chunk)
        speech_prob = self._vad_model(tensor, self.config.sample_rate).item()

        # Watchdog: đo mức tín hiệu thật (bỏ DC offset của một số card USB)
        ac = chunk - chunk.mean()
        self._watch_peak = max(self._watch_peak, float(np.abs(ac).max()))
        self._watch_vad_peak = max(self._watch_vad_peak, speech_prob)
        self._check_watchdog()

        silence_chunks_threshold = int(
            self.config.silence_duration * self.config.sample_rate / self.config.chunk_size
        )
        max_samples = int(self.config.max_segment_duration * self.config.sample_rate)

        if speech_prob >= self.config.vad_threshold:
            # Speech detected
            if not self._is_speaking:
                logger.info(f"Speech detected (VAD={speech_prob:.2f})")
            self._is_speaking = True
            self._silence_counter = 0
            self._speech_buffer.append(chunk)
            self._speech_sample_count += len(chunk)
            self._buffered_sample_count += len(chunk)

            # Force-process if segment is too long. Đo theo lượng audio thật
            # trong buffer, không theo riêng phần có tiếng, nếu không một câu
            # nhiều khoảng ngắt sẽ vượt xa max_segment_duration.
            if self._buffered_sample_count >= max_samples:
                logger.info("Max segment duration reached, force processing.")
                self._complete_segment()

        else:
            if self._is_speaking:
                # In speech mode but silence detected
                self._silence_counter += 1
                self._speech_buffer.append(chunk)  # Include trailing silence
                self._buffered_sample_count += len(chunk)

                if self._silence_counter >= silence_chunks_threshold:
                    # Utterance complete
                    self._complete_segment()
            # If not speaking and silence -> do nothing (save CPU)

    def _complete_segment(self):
        """Complete current speech segment and send for transcription."""
        if self._speech_buffer:
            min_samples = int(self.config.min_speech_duration * self.config.sample_rate)
            sr = self.config.sample_rate
            speech_s = self._speech_sample_count / sr
            total_s = self._buffered_sample_count / sr

            # Ngưỡng tối thiểu xét trên phần có tiếng, nhưng log phải nói đúng
            # độ dài đoạn audio thực sự gửi cho Whisper.
            if self._speech_sample_count >= min_samples:
                segment = np.concatenate(self._speech_buffer)
                self._segments_seen += 1
                logger.info(
                    f"Segment complete: {total_s:.2f}s "
                    f"({speech_s:.2f}s speech) -> transcribing"
                )
                self.on_segment_complete(segment)
            else:
                logger.info(f"Segment too short ({speech_s:.2f}s speech), discarding.")

        # Reset state
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0
        self._buffered_sample_count = 0
        self._vad_model.reset_states()

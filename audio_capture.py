"""
Voice Dictation - Audio Capture + VAD
Thu âm micro real-time, dùng Silero VAD phát hiện giọng nói.
"""

import logging
import threading
import numpy as np

logger = logging.getLogger(__name__)


class AudioCapture:
    """Captures audio from mic, uses Silero VAD to detect speech segments."""

    def __init__(self, config, on_segment_complete):
        """
        Args:
            config: App configuration
            on_segment_complete: callback(np.ndarray) called with complete speech segment
        """
        self.config = config
        self.on_segment_complete = on_segment_complete
        self.is_recording = False
        self._thread = None
        self._state_lock = threading.Lock()
        self._stop_requested = threading.Event()

        # VAD model (loaded lazily)
        self._vad_model = None
        self._vad_loaded = False

        # State for speech detection
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0

    def _load_vad(self):
        """Load Silero VAD model."""
        if self._vad_loaded:
            return

        import torch
        logger.info("Loading Silero VAD model...")
        self._vad_model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        self._vad_loaded = True
        logger.info("Silero VAD loaded.")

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
        logger.info("Audio capture stopped.")

    def _reset_state(self):
        """Reset speech detection state."""
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0
        if self._vad_model is not None:
            self._vad_model.reset_states()

    def _flush_buffer(self):
        """Process remaining audio in buffer."""
        if self._speech_buffer and self._speech_sample_count > 0:
            min_samples = int(self.config.min_speech_duration * self.config.sample_rate)
            if self._speech_sample_count >= min_samples:
                segment = np.concatenate(self._speech_buffer)
                self.on_segment_complete(segment)
        self._speech_buffer = []
        self._speech_sample_count = 0

    def _record_loop(self):
        """Main recording loop."""
        import sounddevice as sd

        chunk_size = self.config.chunk_size
        sr = self.config.sample_rate

        try:
            with sd.InputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                blocksize=chunk_size,
            ) as stream:
                logger.info(f"Microphone stream opened (SR={sr}, chunk={chunk_size})")
                while self.is_recording and not self._stop_requested.is_set():
                    audio_chunk, overflowed = stream.read(chunk_size)
                    if overflowed:
                        logger.warning("Audio buffer overflow!")
                    audio_chunk = audio_chunk.flatten()
                    self._process_chunk(audio_chunk)

        except Exception as e:
            logger.error(f"Audio capture error: {e}")
            self.is_recording = False

    def _process_chunk(self, chunk: np.ndarray):
        """Process a single audio chunk through VAD."""
        import torch

        # Get speech probability from VAD
        tensor = torch.from_numpy(chunk)
        speech_prob = self._vad_model(tensor, self.config.sample_rate).item()

        silence_chunks_threshold = int(
            self.config.silence_duration * self.config.sample_rate / self.config.chunk_size
        )
        max_samples = int(self.config.max_segment_duration * self.config.sample_rate)

        if speech_prob >= self.config.vad_threshold:
            # Speech detected
            self._is_speaking = True
            self._silence_counter = 0
            self._speech_buffer.append(chunk)
            self._speech_sample_count += len(chunk)

            # Force-process if segment is too long
            if self._speech_sample_count >= max_samples:
                logger.debug("Max segment duration reached, force processing.")
                self._complete_segment()

        else:
            if self._is_speaking:
                # In speech mode but silence detected
                self._silence_counter += 1
                self._speech_buffer.append(chunk)  # Include trailing silence

                if self._silence_counter >= silence_chunks_threshold:
                    # Utterance complete
                    self._complete_segment()
            # If not speaking and silence -> do nothing (save CPU)

    def _complete_segment(self):
        """Complete current speech segment and send for transcription."""
        if self._speech_buffer:
            min_samples = int(self.config.min_speech_duration * self.config.sample_rate)

            if self._speech_sample_count >= min_samples:
                segment = np.concatenate(self._speech_buffer)
                logger.debug(
                    f"Segment complete: {len(segment)/self.config.sample_rate:.2f}s"
                )
                self.on_segment_complete(segment)
            else:
                logger.debug("Segment too short, discarding.")

        # Reset state
        self._speech_buffer = []
        self._silence_counter = 0
        self._is_speaking = False
        self._speech_sample_count = 0
        self._vad_model.reset_states()

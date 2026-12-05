"""
Voice Dictation - Main Entry Point
Ứng dụng chuyển giọng nói thành text tại vị trí con trỏ.

Usage:
    python main.py
    Ctrl+Shift+A: Toggle dictation on/off
"""

import logging
import os
import sys
import tempfile
import threading
import queue
from config import Config, CONFIG_DIR
from stt_engine import STTEngine
from audio_capture import AudioCapture, load_vad_model
from text_injector import TextInjector
from tray_app import TrayApp

# Prefer the config directory, but never prevent the app from starting just
# because its log file is locked or the directory is not writable.
log_file = None
log_fallback_reason = None
handlers = []
for log_dir in (CONFIG_DIR, os.path.join(tempfile.gettempdir(), "voice-dictation")):
    try:
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "app.log")
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        break
    except OSError as e:
        log_fallback_reason = e

if sys.stdout is not None:
    # Console Windows mac dinh la cp1252 va se nem UnicodeEncodeError khi log
    # tieng Viet. File log da la utf-8; chi can console khong vo.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    handlers.append(logging.StreamHandler(sys.stdout))
if not handlers:
    handlers.append(logging.NullHandler())

# Duoi pythonw.exe (autostart) hoac exe windowed, sys.stdout/stderr la None.
# torch.hub (Silero VAD) va tqdm ghi progress ra do -> "'NoneType' object has
# no attribute 'write'". Tro ve devnull de cac thu vien ghi vo hai.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=handlers,
)
logger = logging.getLogger(__name__)
if log_file:
    logger.info(f"Logging to: {log_file}")
if log_fallback_reason and log_file and not log_file.startswith(CONFIG_DIR):
    logger.warning(f"Config log unavailable, using temporary log: {log_fallback_reason}")


class VoiceDictationApp:
    """Main application controller."""

    def __init__(self):
        self.config = Config()
        self.stt_engine = STTEngine(self.config)
        self.text_injector = TextInjector()
        self.audio_capture = None
        self.tray = None
        self._hotkey_handle = None

        # Queue for async transcription
        self._transcription_queue = queue.Queue(maxsize=10)
        self._transcription_thread = None
        self._running = True
        self._state_lock = threading.RLock()
        self._dictation_active = False
        self._activation_generation = 0

    def _notify(self, message):
        """Show a tray balloon so problems are visible without opening the log."""
        if self.tray:
            self.tray.notify(message)

    def _preload(self):
        """
        Nap san Whisper + Silero ngay khi app khoi dong.

        Truoc day model chi duoc nap o lan bat dictation dau tien, nen tray
        bao "ON" nhung micro mo cham toi ~60 giay sau do - moi thu nguoi dung
        noi trong khoang do bi mat trang ma khong co canh bao nao.
        """
        try:
            self.stt_engine.load_model()
            load_vad_model()
            logger.info(f"Preload xong. Whisper dang chay tren {self.stt_engine.describe()}.")
        except Exception as e:
            logger.error(f"Preload failed: {e}")
            self._notify(f"Không nạp được model: {e}")

    def _start_transcription_worker(self):
        """Start background thread for transcription."""
        self._transcription_thread = threading.Thread(
            target=self._transcription_loop, daemon=True
        )
        self._transcription_thread.start()

    def _transcription_loop(self):
        """Process speech segments from queue."""
        while self._running:
            try:
                generation, segment = self._transcription_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if not self._is_current_activation(generation):
                    continue
                text = self.stt_engine.transcribe(segment)
                # Dictation may have been turned off while Whisper was
                # transcribing. Never inject stale text in that case.
                if text and self._is_current_activation(generation):
                    self.text_injector.inject_text(text)
            except Exception as e:
                logger.error(f"Transcription error: {e}")
            finally:
                self._transcription_queue.task_done()

    def _is_current_activation(self, generation):
        with self._state_lock:
            return (
                self._running
                and self._dictation_active
                and generation == self._activation_generation
            )

    def _on_segment_complete(self, generation, audio_segment):
        """Callback from AudioCapture when a speech segment is ready."""
        if not self._is_current_activation(generation):
            logger.debug("Discarding audio from an inactive capture.")
            return
        try:
            self._transcription_queue.put_nowait((generation, audio_segment))
        except queue.Full:
            logger.warning("Transcription queue full, dropping segment.")

    def _discard_pending_transcriptions(self):
        """Remove audio queued by an activation that is no longer active."""
        while True:
            try:
                self._transcription_queue.get_nowait()
                self._transcription_queue.task_done()
            except queue.Empty:
                return

    def _on_toggle(self, is_active):
        """Handle dictation toggle."""
        with self._state_lock:
            self._dictation_active = is_active
            self._activation_generation += 1
            generation = self._activation_generation
            capture = None
            if not is_active:
                capture = self.audio_capture
                self.audio_capture = None

        if is_active:
            logger.info("=== Dictation ON ===")
            # Load model + start capture in background thread
            threading.Thread(
                target=self._activate_dictation,
                args=(generation,),
                daemon=True,
            ).start()
        else:
            logger.info("=== Dictation OFF ===")
            if capture:
                capture.stop(flush=False)
            self._discard_pending_transcriptions()

    def _activate_dictation(self, generation):
        """Load model and start capture (runs in background thread)."""
        try:
            if not self.stt_engine.is_loaded():
                logger.info("First activation - loading model (may take a moment)...")
                self.stt_engine.load_model()

            if not self._is_current_activation(generation):
                logger.info("Dictation activation cancelled before microphone start.")
                return

            capture = AudioCapture(
                self.config,
                lambda segment: self._on_segment_complete(generation, segment),
                on_warning=self._notify,
            )
            with self._state_lock:
                if not self._is_current_activation(generation):
                    return
                self.audio_capture = capture

            started = capture.start()
            if not started or not self._is_current_activation(generation):
                capture.stop(flush=False)
                with self._state_lock:
                    if self.audio_capture is capture:
                        self.audio_capture = None
        except Exception as e:
            logger.error(f"Failed to activate dictation: {e}")
            # Revert tray state
            if self.tray and self._is_current_activation(generation):
                with self._state_lock:
                    self._dictation_active = False
                    self._activation_generation += 1
                self.tray.is_active = False
                self.tray._update_icon()

    def _on_model_change(self, new_size):
        """Handle model size change from UI."""
        logger.info(f"Model change detected: {new_size}. Reloading engine...")

        # If currently recording, stop it
        with self._state_lock:
            was_active = self._dictation_active
            self._activation_generation += 1
            generation = self._activation_generation
            capture = self.audio_capture
            self.audio_capture = None

        if capture:
            capture.stop(flush=False)
        self._discard_pending_transcriptions()

        # Unload old model
        self.stt_engine.unload()
        # The next call to transcribe will trigger lazy load with new config

        if was_active:
            # Restart if it was active
            threading.Thread(
                target=self._activate_dictation,
                args=(generation,),
                daemon=True,
            ).start()

    def _on_device_change(self, device_name):
        """Handle microphone change from tray menu. Restarts capture if active."""
        logger.info(f"Input device changed to: {device_name or 'system default'}")

        with self._state_lock:
            was_active = self._dictation_active
            self._activation_generation += 1
            generation = self._activation_generation
            capture = self.audio_capture
            self.audio_capture = None

        if capture:
            capture.stop(flush=False)
        self._discard_pending_transcriptions()

        if was_active:
            threading.Thread(
                target=self._activate_dictation,
                args=(generation,),
                daemon=True,
            ).start()

    def _on_quit(self):
        """Handle application quit."""
        logger.info("Shutting down...")
        with self._state_lock:
            self._running = False
            self._dictation_active = False
            self._activation_generation += 1
            capture = self.audio_capture
            self.audio_capture = None

        if capture:
            capture.stop(flush=False)
        self._discard_pending_transcriptions()

        try:
            import keyboard
            keyboard.unhook_all()
        except Exception:
            pass

    def _setup_hotkey(self):
        """Register global hotkey."""
        import keyboard

        hotkey = self.config.hotkey
        self._hotkey_handle = keyboard.add_hotkey(hotkey, self._on_hotkey, suppress=False)
        logger.info(f"Global hotkey registered: {hotkey}")

    def _on_hotkey(self):
        """Handle hotkey press."""
        if self.tray:
            self.tray.toggle()

    def _on_hotkey_change(self, new_hotkey):
        """Handle hotkey change requested from tray menu. Returns True on success."""
        import keyboard

        old_handle = self._hotkey_handle
        try:
            new_handle = keyboard.add_hotkey(new_hotkey, self._on_hotkey, suppress=False)
        except Exception as e:
            logger.error(f"Failed to register hotkey '{new_hotkey}': {e}")
            return False

        if old_handle is not None:
            keyboard.remove_hotkey(old_handle)
        self._hotkey_handle = new_handle
        logger.info(f"Global hotkey changed to: {new_hotkey}")
        return True

    def run(self):
        """Start the application."""
        logger.info("=" * 50)
        logger.info("  Voice Dictation App Starting")
        logger.info("=" * 50)
        logger.info(f"  Model    : {self.config.model_size}")
        logger.info(
            f"  Device   : {self.config.device} ({self.config.compute_type}) [yêu cầu]"
        )
        logger.info(f"  Language : {self.config.language}")
        logger.info(f"  Hotkey   : {self.config.hotkey}")
        logger.info(f"  Micro    : {self.config.input_device or 'mặc định hệ thống'}")
        logger.info(f"  VAD      : Silero (threshold={self.config.vad_threshold})")
        logger.info("=" * 50)

        # Start transcription worker
        self._start_transcription_worker()

        # Setup global hotkey
        self._setup_hotkey()

        # Warm up Whisper + Silero now so the first hotkey press records
        # immediately instead of dropping the first minute of speech.
        threading.Thread(target=self._preload, daemon=True).start()

        # Run tray app (blocks main thread)
        self.tray = TrayApp(
            on_toggle=self._on_toggle,
            on_quit=self._on_quit,
            config=self.config,
            on_model_change=self._on_model_change,
            on_hotkey_change=self._on_hotkey_change,
            on_device_change=self._on_device_change,
        )
        self.tray.run()

        logger.info("Application exited.")


if __name__ == "__main__":
    app = VoiceDictationApp()
    app.run()

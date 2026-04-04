"""
Voice Dictation - Main Entry Point
Ứng dụng chuyển giọng nói thành text tại vị trí con trỏ.

Usage:
    python main.py
    Ctrl+Shift+A: Toggle dictation on/off
"""

import logging
import threading
import queue
import sys

from config import Config
from stt_engine import STTEngine
from audio_capture import AudioCapture
from text_injector import TextInjector
from tray_app import TrayApp

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class VoiceDictationApp:
    """Main application controller."""

    def __init__(self):
        self.config = Config()
        self.stt_engine = STTEngine(self.config)
        self.text_injector = TextInjector()
        self.audio_capture = None
        self.tray = None

        # Queue for async transcription
        self._transcription_queue = queue.Queue(maxsize=10)
        self._transcription_thread = None
        self._running = True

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
                segment = self._transcription_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                text = self.stt_engine.transcribe(segment)
                if text:
                    self.text_injector.inject_text(text)
            except Exception as e:
                logger.error(f"Transcription error: {e}")
            finally:
                self._transcription_queue.task_done()

    def _on_segment_complete(self, audio_segment):
        """Callback from AudioCapture when a speech segment is ready."""
        try:
            self._transcription_queue.put_nowait(audio_segment)
        except queue.Full:
            logger.warning("Transcription queue full, dropping segment.")

    def _on_toggle(self, is_active):
        """Handle dictation toggle."""
        if is_active:
            logger.info("=== Dictation ON ===")
            # Load model + start capture in background thread
            threading.Thread(
                target=self._activate_dictation, daemon=True
            ).start()
        else:
            logger.info("=== Dictation OFF ===")
            if self.audio_capture:
                self.audio_capture.stop()
                self.audio_capture = None

    def _activate_dictation(self):
        """Load model and start capture (runs in background thread)."""
        try:
            if not self.stt_engine.is_loaded():
                logger.info("First activation - loading model (may take a moment)...")
                self.stt_engine.load_model()

            self.audio_capture = AudioCapture(
                self.config, self._on_segment_complete
            )
            self.audio_capture.start()
        except Exception as e:
            logger.error(f"Failed to activate dictation: {e}")
            # Revert tray state
            if self.tray:
                self.tray.is_active = False
                self.tray._update_icon()

    def _on_quit(self):
        """Handle application quit."""
        logger.info("Shutting down...")
        self._running = False

        if self.audio_capture:
            self.audio_capture.stop()

        try:
            import keyboard
            keyboard.unhook_all()
        except Exception:
            pass

    def _setup_hotkey(self):
        """Register global hotkey."""
        import keyboard

        hotkey = self.config.hotkey
        keyboard.add_hotkey(hotkey, self._on_hotkey, suppress=False)
        logger.info(f"Global hotkey registered: {hotkey}")

    def _on_hotkey(self):
        """Handle hotkey press."""
        if self.tray:
            self.tray.toggle()

    def run(self):
        """Start the application."""
        logger.info("=" * 50)
        logger.info("  Voice Dictation App Starting")
        logger.info("=" * 50)
        logger.info(f"  Model    : {self.config.model_size}")
        logger.info(f"  Device   : {self.config.device} ({self.config.compute_type})")
        logger.info(f"  Language : {self.config.language}")
        logger.info(f"  Hotkey   : {self.config.hotkey}")
        logger.info(f"  VAD      : Silero (threshold={self.config.vad_threshold})")
        logger.info("=" * 50)

        # Start transcription worker
        self._start_transcription_worker()

        # Setup global hotkey
        self._setup_hotkey()

        # Run tray app (blocks main thread)
        self.tray = TrayApp(self._on_toggle, self._on_quit)
        self.tray.run()

        logger.info("Application exited.")


if __name__ == "__main__":
    app = VoiceDictationApp()
    app.run()

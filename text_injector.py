"""
Voice Dictation - Text Injector
Gõ text tại vị trí con trỏ hiện tại bằng clipboard paste.
"""

import logging
import time
import threading

logger = logging.getLogger(__name__)

# Lock to prevent concurrent paste operations
_paste_lock = threading.Lock()


class TextInjector:
    """Injects transcribed text at cursor position via clipboard paste."""

    def __init__(self):
        pass

    def inject_text(self, text: str):
        """
        Inject text at current cursor position.
        Uses clipboard + Ctrl+V for Unicode/Vietnamese support.
        """
        if not text or not text.strip():
            return

        text = text.strip() + " "

        with _paste_lock:
            self._paste_text(text)

    def _paste_text(self, text: str):
        """Paste text using clipboard and keyboard simulation."""
        import pyperclip
        from pynput.keyboard import Controller, Key

        keyboard = Controller()

        # Save original clipboard
        original = ""
        try:
            original = pyperclip.paste()
        except Exception:
            pass

        try:
            # Copy text to clipboard
            pyperclip.copy(text)
            time.sleep(0.03)

            # Simulate Ctrl+V
            keyboard.press(Key.ctrl)
            keyboard.press("v")
            keyboard.release("v")
            keyboard.release(Key.ctrl)

            time.sleep(0.05)
            logger.debug(f"Injected: {text.strip()}")

        except Exception as e:
            logger.error(f"Paste error: {e}")

        finally:
            # Restore original clipboard after delay
            def _restore():
                time.sleep(0.3)
                try:
                    pyperclip.copy(original)
                except Exception:
                    pass

            threading.Thread(target=_restore, daemon=True).start()

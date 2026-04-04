"""
Voice Dictation - System Tray Application
Icon khay hệ thống với menu bật/tắt.
"""

import logging
import pystray
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _create_icon_image(active: bool) -> Image.Image:
    """Create a microphone icon for the system tray."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if active:
        # Green colors when active
        mic_color = (76, 175, 80, 255)       # Green
        stand_color = (56, 142, 60, 255)     # Darker green
        bg_color = (200, 230, 201, 80)       # Light green bg
    else:
        # Gray colors when inactive
        mic_color = (158, 158, 158, 255)     # Gray
        stand_color = (117, 117, 117, 255)   # Darker gray
        bg_color = (224, 224, 224, 80)       # Light gray bg

    # Background circle
    draw.ellipse([4, 4, 60, 60], fill=bg_color)

    # Microphone body (rounded rectangle via ellipse + rect)
    draw.ellipse([22, 8, 42, 20], fill=mic_color)     # Top cap
    draw.rectangle([22, 14, 42, 36], fill=mic_color)   # Body
    draw.ellipse([22, 30, 42, 42], fill=mic_color)     # Bottom cap

    # Microphone stand arc
    draw.arc([16, 24, 48, 48], start=0, end=180, fill=stand_color, width=3)

    # Stand pole
    draw.rectangle([30, 48, 34, 54], fill=stand_color)

    # Stand base
    draw.rectangle([22, 54, 42, 57], fill=stand_color)

    # Active indicator dot
    if active:
        draw.ellipse([48, 4, 60, 16], fill=(244, 67, 54, 255))  # Red dot = recording

    return img


class TrayApp:
    """System tray application with toggle functionality."""

    def __init__(self, on_toggle, on_quit):
        self.on_toggle = on_toggle
        self.on_quit = on_quit
        self.is_active = False
        self.icon = None

    def _build_menu(self):
        """Build the context menu."""
        return pystray.Menu(
            pystray.MenuItem(
                lambda item: "⏹ Tắt Dictation (Ctrl+Shift+A)"
                if self.is_active
                else "🎤 Bật Dictation (Ctrl+Shift+A)",
                self._on_toggle_click,
                default=True,  # Double-click action
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("❌ Thoát", self._on_quit_click),
        )

    def _on_toggle_click(self, icon, item):
        self.toggle()

    def _on_quit_click(self, icon, item):
        logger.info("Quit requested from tray menu.")
        self.on_quit()
        icon.stop()

    def toggle(self):
        """Toggle dictation on/off."""
        self.is_active = not self.is_active
        self.on_toggle(self.is_active)
        self._update_icon()

    def _update_icon(self):
        """Update tray icon appearance based on state."""
        if self.icon:
            self.icon.icon = _create_icon_image(self.is_active)
            status = "🔴 Đang nghe..." if self.is_active else "⏸ Tạm dừng"
            self.icon.title = f"Voice Dictation - {status}"
            # Rebuild menu to update label
            self.icon.menu = self._build_menu()

    def run(self):
        """Run the tray app (blocks main thread)."""
        self.icon = pystray.Icon(
            "voice_dictation",
            _create_icon_image(False),
            "Voice Dictation - ⏸ Tạm dừng",
            menu=self._build_menu(),
        )
        logger.info("System tray icon started.")
        self.icon.run()

    def stop(self):
        """Stop the tray app."""
        if self.icon:
            self.icon.stop()

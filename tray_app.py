"""
Voice Dictation - System Tray Application
Icon khay hệ thống với menu bật/tắt.
"""

import logging
import os
import subprocess
import pystray
from PIL import Image, ImageDraw
from utils.startup_manager import set_startup, is_startup_enabled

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


HOTKEY_PRESETS = [
    "ctrl+shift+a",
    "ctrl+shift+d",
    "ctrl+shift+v",
    "ctrl+alt+space",
    "ctrl+win+v",
]


class TrayApp:
    """System tray application with configuration menu."""

    def __init__(self, on_toggle, on_quit, config=None, on_model_change=None,
                 on_hotkey_change=None, on_device_change=None):
        self.on_toggle = on_toggle
        self.on_quit = on_quit
        self.on_model_change = on_model_change
        self.on_hotkey_change = on_hotkey_change
        self.on_device_change = on_device_change
        self.config = config
        self.is_active = False
        self.icon = None
        # Enumerating audio devices is slow and the menu is rebuilt on every
        # icon update, so cache the list and refresh it only on demand.
        self._input_devices = []

    def _refresh_input_devices(self):
        from audio_capture import list_input_devices
        self._input_devices = list_input_devices()
        return self._input_devices

    def notify(self, message, title="Voice Dictation"):
        """Show a balloon notification, ignoring platforms that lack support."""
        if not self.icon:
            return
        try:
            self.icon.notify(message, title)
        except Exception as e:
            logger.debug(f"Tray notification failed: {e}")

    def _build_menu(self):
        """Build the context menu with configuration options."""
        # Check current startup status
        startup_enabled = is_startup_enabled()

        current_hotkey = self.config.hotkey if self.config else "ctrl+shift+a"
        hotkey_label = current_hotkey.upper().replace("+", " + ")

        def model_action(size):
            def action(icon, item):
                self._on_model_click(size)
            return action

        def hotkey_action(hotkey):
            def action(icon, item):
                self._on_hotkey_click(hotkey)
            return action

        model_items = []
        for size in ["tiny", "base", "small", "medium"]:
            current_size = self.config.model_size if self.config else ""
            label = f"✓ {size.capitalize()}" if size == current_size else size.capitalize()
            model_items.append(pystray.MenuItem(
                label,
                model_action(size)
            ))

        def device_action(name):
            def action(icon, item):
                self._on_device_click(name)
            return action

        current_device = self.config.input_device if self.config else None
        device_items = [pystray.MenuItem(
            "✓ Mặc định hệ thống" if not current_device else "Mặc định hệ thống",
            device_action(None),
        )]
        for _index, name in self._input_devices:
            label = f"✓ {name}" if name == current_device else name
            device_items.append(pystray.MenuItem(label, device_action(name)))
        device_items.append(pystray.Menu.SEPARATOR)
        device_items.append(pystray.MenuItem("🔄 Quét lại thiết bị", self._on_rescan_devices))

        hotkey_items = []
        for hk in HOTKEY_PRESETS:
            label = f"✓ {hk.upper()}" if hk == current_hotkey else hk.upper()
            hotkey_items.append(pystray.MenuItem(
                label,
                hotkey_action(hk)
            ))

        return pystray.Menu(
            pystray.MenuItem(
                lambda item: f"⏹ Tắt Dictation ({hotkey_label})"
                if self.is_active
                else f"🎤 Bật Dictation ({hotkey_label})",
                self._on_toggle_click,
                default=True,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "⚙️ Cài đặt Model",
                pystray.Menu(*model_items)
            ),
            pystray.MenuItem(
                "🎙️ Micro",
                pystray.Menu(*device_items)
            ),
            pystray.MenuItem(
                "⌨️ Phím tắt",
                pystray.Menu(*hotkey_items)
            ),
            pystray.MenuItem(
                "🚀 Chạy cùng Windows",
                self._on_startup_click,
                checked=lambda item: is_startup_enabled(),
            ),
            pystray.MenuItem(
                "📂 Mở thư mục cấu hình",
                self._on_open_config_folder
            ),
            pystray.MenuItem(
                "📝 Xem Nhật Ký (Logs)",
                self._on_view_logs
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("❌ Thoát", self._on_quit_click),
        )

    def _on_model_click(self, size):
        if self.config and self.config.model_size != size:
            logger.info(f"Changing model size to: {size}")
            self.config.set("model_size", size)
            self.config.save()
            if self.on_model_change:
                self.on_model_change(size)
            self._update_icon()

    def _on_hotkey_click(self, hotkey):
        if self.config and self.config.hotkey != hotkey:
            logger.info(f"Changing hotkey to: {hotkey}")
            if self.on_hotkey_change:
                ok = self.on_hotkey_change(hotkey)
                if not ok:
                    if self.icon:
                        self.icon.notify(f"Không thể đặt phím tắt '{hotkey.upper()}'.", "Voice Dictation")
                    return
            self.config.set("hotkey", hotkey)
            self.config.save()
            if self.icon:
                self.icon.notify(f"Phím tắt mới: {hotkey.upper()}", "Voice Dictation")
            self._update_icon()

    def _on_device_click(self, name):
        if not self.config or self.config.input_device == name:
            return
        logger.info(f"Changing input device to: {name or 'system default'}")
        self.config.set("input_device", name)
        self.config.save()
        if self.on_device_change:
            self.on_device_change(name)
        self.notify(f"Micro: {name or 'Mặc định hệ thống'}")
        self._update_icon()

    def _on_rescan_devices(self, icon, item):
        self._refresh_input_devices()
        logger.info(f"Rescanned input devices: {len(self._input_devices)} found.")
        self._update_icon()

    def _on_startup_click(self, icon, item):
        new_state = not is_startup_enabled()
        if set_startup(new_state):
            if self.config:
                self.config.set("run_at_startup", new_state)
                self.config.save()
            logger.info(f"Startup setting changed to: {new_state}")
            self._update_icon()

    def _on_open_config_folder(self, icon, item):
        from config import CONFIG_DIR
        os.startfile(CONFIG_DIR) if hasattr(os, "startfile") else subprocess.run(["explorer", CONFIG_DIR])

    def _on_view_logs(self, icon, item):
        from config import CONFIG_DIR
        log_file = os.path.join(CONFIG_DIR, "app.log")
        if os.path.exists(log_file):
            os.startfile(log_file) if hasattr(os, "startfile") else subprocess.run(["notepad", log_file])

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
        self._refresh_input_devices()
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

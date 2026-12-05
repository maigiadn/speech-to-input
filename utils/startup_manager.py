"""
Voice Dictation - Startup Manager
Quản lý việc tự động khởi động ứng dụng cùng Windows.
"""

import os
import sys
import winreg
import logging

logger = logging.getLogger(__name__)

APP_NAME = "VoiceDictation"
REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"

def set_startup(active: bool):
    """
    Kích hoạt hoặc hủy kích hoạt việc khởi động cùng Windows.
    :param active: True để bật, False để tắt.
    """
    try:
        # Lấy đường dẫn file thực thi (hỗ trợ cả khi chạy file .py và .exe)
        if getattr(sys, 'frozen', False):
            # Nếu đang chạy từ file EXE đóng gói
            # Dấu nháy để đường dẫn có dấu cách (vd. Program Files) vẫn chạy.
            app_path = f'"{sys.executable}"'
        else:
            # Nếu đang chạy từ script Python
            # pythonw.exe tránh bật cửa sổ console mỗi lần đăng nhập.
            pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
            interpreter = pythonw if os.path.exists(pythonw) else sys.executable
            app_path = f'"{interpreter}" "{os.path.abspath(sys.argv[0])}"'

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            REG_PATH,
            0,
            winreg.KEY_WRITE
        )

        if active:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, app_path)
            logger.info(f"Startup enabled: {app_path}")
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
                logger.info("Startup disabled.")
            except FileNotFoundError:
                pass # Đã bị xóa trước đó hoặc chưa bao giờ được set

        winreg.CloseKey(key)
        return True
    except Exception as e:
        logger.error(f"Failed to set startup: {e}")
        return False

def is_startup_enabled() -> bool:
    """Kiểm tra xem ứng dụng đã được set startup chưa."""
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            REG_PATH,
            0,
            winreg.KEY_READ
        )
        try:
            winreg.QueryValueEx(key, APP_NAME)
            winreg.CloseKey(key)
            return True
        except FileNotFoundError:
            winreg.CloseKey(key)
            return False
    except Exception:
        return False

import os
import sys
import subprocess
from PIL import Image, ImageDraw

def create_ico():
    """Tạo file icon .ico từ logic vẽ trong tray_app.py."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Microphone colors (Active version for better visibility)
    mic_color = (76, 175, 80, 255)
    stand_color = (256, 256, 256, 255)
    bg_color = (33, 33, 33, 255)

    # Background circle
    draw.ellipse([10, 10, 246, 246], fill=bg_color)

    # Mic body
    draw.chord([80, 40, 176, 180], start=0, end=360, fill=mic_color)
    draw.rectangle([80, 80, 176, 160], fill=mic_color)

    # Stand
    draw.arc([60, 100, 196, 200], start=0, end=180, fill=stand_color, width=12)
    draw.rectangle([122, 200, 134, 230], fill=stand_color)
    draw.rectangle([90, 230, 166, 240], fill=stand_color)

    img.save("icon.ico", format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("Created icon.ico")

def build():
    create_ico()

    # Xác định các thư viện cần thu thập toàn bộ (collect-all)
    packages_to_collect = [
        "faster_whisper",
        "ctranslate2",
        "onnxruntime",
        "pystray",
        "PIL",
        "torchaudio",
    ]

    # Các module bị ẩn (hidden imports)
    hidden_imports = [
        "keyboard",
        "pynput.keyboard._win32",
        "pynput.mouse._win32",
        "pystray._win32",
        "torch",
        "torchaudio",
    ]

    # Khởi tạo lệnh PyInstaller
    cmd = [
        "pyinstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--icon=icon.ico",
        "--name=VoiceDictation_V3",
        "--clean",
    ]

    # Tìm thư mục bin của các thư viện nvidia (CUDA/cuDNN)
    # Chúng ta quét qua các đường dẫn trong sys.path để tìm site-packages
    for path in sys.path:
        if 'site-packages' in path:
            nvidia_dir = os.path.join(path, "nvidia")
            if os.path.exists(nvidia_dir):
                print(f"Found nvidia directory at {nvidia_dir}")
                for root, dirs, files in os.walk(nvidia_dir):
                    if "bin" in dirs:
                        bin_path = os.path.join(root, "bin")
                        for f in os.listdir(bin_path):
                            if f.endswith(".dll"):
                                dll_full_path = os.path.join(bin_path, f)
                                # Thêm vào binaries: path_to_dll;dest_dir (trong app là gốc .)
                                cmd.append(f"--add-binary={dll_full_path};.")

    # Thêm các tham số collect-all
    for pkg in packages_to_collect:
        cmd.append(f"--collect-all={pkg}")

    # Thêm các tham số hidden-import
    for mod in hidden_imports:
        cmd.append(f"--hidden-import={mod}")

    # File thực thi chính
    cmd.append("main.py")

    print(f"Running command: pyinstaller {' '.join(cmd[:15])}... (with many binaries)")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    build()

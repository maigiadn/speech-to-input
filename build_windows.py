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

def check_interpreter():
    """
    PyInstaller phai chay bang CHINH interpreter dang chay file nay.

    Neu goi 'pyinstaller' tu PATH, no co the la cua mot Python khac: luc do
    danh sach DLL CUDA duoc quet tu sys.path cua interpreter nay, con phan
    phan tich thu vien lai lay tu interpreter kia. Build van chay, van tao ra
    .exe, nhung thieu DLL - va chi phat hien khi chay that thi CUDA im lang
    tut xuong CPU.
    """
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        sys.exit(
            f"PyInstaller khong co trong {sys.executable}.\n"
            f"Cai bang: \"{sys.executable}\" -m pip install pyinstaller\n"
            f"Dung interpreter co day du thu vien cua app (torch, "
            f"faster-whisper, nvidia-*) de build."
        )


def find_cuda_dlls():
    """Tim DLL CUDA/cuDNN trong site-packages cua interpreter hien tai."""
    dlls = []
    for path in sys.path:
        if "site-packages" not in path:
            continue
        nvidia_dir = os.path.join(path, "nvidia")
        if not os.path.exists(nvidia_dir):
            continue
        print(f"Found nvidia directory at {nvidia_dir}")
        for root, dirs, _files in os.walk(nvidia_dir):
            if "bin" not in dirs:
                continue
            bin_path = os.path.join(root, "bin")
            for f in os.listdir(bin_path):
                if f.endswith(".dll"):
                    dlls.append(os.path.join(bin_path, f))
    return dlls


def build(cpu_only=False):
    check_interpreter()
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
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--icon=icon.ico",
        "--name=VoiceDictation_V3",
        "--clean",
    ]

    # DLL CUDA/cuDNN cho CTranslate2. Thiếu chúng thì app vẫn chạy nhưng tụt
    # xuống CPU, nên không build im lặng một bản thiếu.
    cuda_dlls = find_cuda_dlls()
    if cuda_dlls:
        print(f"Bundling {len(cuda_dlls)} CUDA/cuDNN DLL(s).")
        for dll in cuda_dlls:
            # binaries: path_to_dll;dest_dir (trong app là gốc .)
            cmd.append(f"--add-binary={dll};.")
    elif cpu_only:
        print("Khong tim thay DLL CUDA - build ban CPU-only theo yeu cau.")
    else:
        sys.exit(
            f"Khong tim thay package 'nvidia' nao trong site-packages cua\n"
            f"  {sys.executable}\n\n"
            f"Build tu interpreter nay se ra ban CPU-only, va CTranslate2 se\n"
            f"im lang chay bang CPU thay vi bao loi.\n\n"
            f"Dung interpreter co cai nvidia-cublas-cu12 / nvidia-cudnn-cu12,\n"
            f"hoac chay lai voi --cpu-only neu that su muon ban CPU."
        )

    # Thêm các tham số collect-all
    for pkg in packages_to_collect:
        cmd.append(f"--collect-all={pkg}")

    # Thêm các tham số hidden-import
    for mod in hidden_imports:
        cmd.append(f"--hidden-import={mod}")

    # File thực thi chính
    cmd.append("main.py")

    print(f"Building with {sys.executable}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    build(cpu_only="--cpu-only" in sys.argv)

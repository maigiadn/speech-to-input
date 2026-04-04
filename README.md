# 🎤 Speech to Input

> Real-time speech-to-text dictation for Windows — type with your voice at the cursor position.

Ứng dụng chạy nền trên Windows, chuyển giọng nói thành văn bản và tự động gõ tại vị trí con trỏ hiện tại trên màn hình. Hỗ trợ tiếng Việt, tối ưu GPU NVIDIA.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🗣️ **Vietnamese STT** | Nhận diện tiếng Việt real-time với faster-whisper (OpenAI Whisper) |
| ⌨️ **Type at Cursor** | Tự động gõ text tại vị trí con trỏ hiện tại (bất kỳ ứng dụng nào) |
| 🔄 **Toggle Hotkey** | Bật/tắt nhanh bằng `Ctrl+Shift+A` |
| 📌 **System Tray** | Icon system tray, chạy nền không chiếm taskbar |
| ⚡ **GPU Accelerated** | Tối ưu NVIDIA CUDA, auto-fallback CPU nếu không có GPU |
| 🧠 **Smart VAD** | Silero VAD phát hiện giọng nói chính xác, tiết kiệm tài nguyên |
| 💾 **Lazy Loading** | Model chỉ load khi lần đầu bật dictation |
| 🔧 **Configurable** | Tuỳ chỉnh model, ngôn ngữ, hotkey, VAD sensitivity |

## 🏗️ Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│  Microphone  │───▶│ Audio Capture │───▶│   Silero VAD    │
└─────────────┘    │   (Thread 1)  │    │ (Speech Detect) │
                   └──────────────┘    └────────┬────────┘
                                                │ Speech Segment
                                                ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│ Active Window│◀───│Text Injector │◀───│ faster-whisper   │
│ (Cursor Pos) │    │(Clipboard+V) │    │   (Thread 2)    │
└─────────────┘    └──────────────┘    └─────────────────┘
                                                
┌─────────────────────────────────────────────────────────┐
│              System Tray + Hotkey (Main Thread)          │
└─────────────────────────────────────────────────────────┘
```

**3 threads** hoạt động song song:
1. **Main thread**: System tray icon (pystray)
2. **Audio thread**: Capture microphone + VAD detection
3. **Transcription thread**: Queue → faster-whisper → paste text

## 📋 Requirements

### System
- **OS**: Windows 10/11
- **Python**: 3.10 – 3.13
- **Microphone**: Bất kỳ mic nào Windows nhận diện được

### GPU (Recommended)
- **NVIDIA GPU**: GTX 1060+ / RTX series (CUDA support)
- **CUDA Toolkit**: 12.x (tự động cài qua PyTorch)
- Nếu không có GPU, app sẽ tự động dùng CPU (chậm hơn nhưng vẫn hoạt động)

### Disk Space
- **PyTorch (CUDA)**: ~2.5 GB
- **Whisper model `small`**: ~500 MB (tải lần đầu)
- **Silero VAD**: ~10 MB (tải lần đầu)

## 🚀 Installation

### 1. Clone repository

```bash
git clone https://github.com/maigiadn/speech-to-input.git
cd speech-to-input
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install PyTorch with CUDA

> ⚠️ **Quan trọng**: Cài PyTorch CUDA trước để tận dụng GPU.

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Nếu **không có GPU NVIDIA**, cài version CPU:

```bash
pip install torch torchaudio
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Verify installation

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python -c "from faster_whisper import WhisperModel; print('faster-whisper OK')"
```

## 🎯 Usage

### Start the app

```bash
python main.py
```

Or double-click `start.bat`.

### Controls

| Action | How |
|--------|-----|
| **Bật dictation** | Nhấn `Ctrl+Shift+A` |
| **Tắt dictation** | Nhấn `Ctrl+Shift+A` lần nữa |
| **Thoát app** | Right-click tray icon → "Thoát" |

### Workflow

1. Chạy `python main.py` → icon xám xuất hiện trong system tray
2. Đặt con trỏ vào ô text bất kỳ (Notepad, Chrome, VS Code, Word...)
3. Nhấn `Ctrl+Shift+A` → icon chuyển **xanh** 🟢 (đang nghe)
4. **Nói vào microphone** → text tự động xuất hiện tại con trỏ
5. Nhấn `Ctrl+Shift+A` → icon chuyển **xám** ⚫ (tạm dừng)

> 💡 **Lần đầu** bật dictation, model Whisper (~500MB) sẽ được tải về. Các lần sau sẽ dùng cache, khởi động nhanh.

## ⚙️ Configuration

File cấu hình tự động lưu tại `~/.voice-dictation/config.json`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_size` | `small` | Model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `language` | `vi` | Ngôn ngữ: `vi` (Việt), `en` (Anh), `ja` (Nhật)... |
| `device` | `cuda` | Device: `cuda` (GPU) hoặc `cpu` |
| `compute_type` | `float16` | Precision: `float16` (GPU), `int8` (CPU) |
| `hotkey` | `ctrl+shift+a` | Phím tắt toggle |
| `vad_threshold` | `0.45` | Ngưỡng phát hiện giọng nói (0.0 – 1.0) |
| `silence_duration` | `0.7` | Giây im lặng để kết thúc câu |
| `beam_size` | `3` | Beam size (nhỏ = nhanh, lớn = chính xác) |

### Model Size Guide

| Model | Size | Speed | Accuracy | VRAM |
|-------|------|-------|----------|------|
| `tiny` | ~75 MB | ⚡⚡⚡ | ⭐⭐ | ~1 GB |
| `base` | ~150 MB | ⚡⚡⚡ | ⭐⭐⭐ | ~1 GB |
| `small` | ~500 MB | ⚡⚡ | ⭐⭐⭐⭐ | ~2 GB |
| `medium` | ~1.5 GB | ⚡ | ⭐⭐⭐⭐⭐ | ~5 GB |
| `large-v3` | ~3 GB | 🐌 | ⭐⭐⭐⭐⭐ | ~10 GB |

> 💡 Với GTX 1080 8GB, model `small` là lựa chọn tối ưu nhất (cân bằng tốc độ/chính xác).

## 🖥️ Auto-start with Windows

1. Nhấn `Win+R` → nhập `shell:startup` → Enter
2. Tạo shortcut đến `start.bat` trong thư mục Startup

## 🧩 Tech Stack

| Component | Library | Role |
|-----------|---------|------|
| STT Engine | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Speech → Text (CTranslate2) |
| VAD | [Silero VAD](https://github.com/snakers4/silero-vad) | Voice Activity Detection |
| Audio | [sounddevice](https://python-sounddevice.readthedocs.io/) | Microphone capture |
| System Tray | [pystray](https://github.com/moses-palmer/pystray) | Tray icon & menu |
| Text Input | [pynput](https://github.com/moses-palmer/pynput) | Keyboard simulation |
| Hotkey | [keyboard](https://github.com/boppreh/keyboard) | Global hotkey |

## 📁 Project Structure

```
speech-to-input/
├── main.py              # Entry point, app orchestration
├── config.py            # Configuration management
├── stt_engine.py        # faster-whisper wrapper + auto device detection
├── audio_capture.py     # Mic capture + Silero VAD
├── text_injector.py     # Clipboard paste at cursor position
├── tray_app.py          # System tray icon & menu
├── requirements.txt     # Python dependencies
├── start.bat            # Quick start script
└── README.md            # This file
```

## 🐛 Troubleshooting

### "CUDA not available"
- Kiểm tra driver NVIDIA: `nvidia-smi`
- Đảm bảo cài PyTorch CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu126`
- App sẽ tự fallback sang CPU nếu CUDA không khả dụng

### "No microphone found"
- Kiểm tra micro trong Windows Settings → Sound → Input
- Đảm bảo app có quyền truy cập microphone

### Text không gõ được
- Một số ứng dụng chặn clipboard paste → thử Notepad trước
- Chạy app với quyền Administrator nếu cần

### Model tải chậm lần đầu
- Model Whisper `small` ~500MB, cần internet lần đầu
- Sau đó được cache tại `~/.cache/huggingface/`

## 📄 License

MIT License

## 🙏 Credits

- [OpenAI Whisper](https://github.com/openai/whisper) - Mô hình STT
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) - CTranslate2 optimization
- [Silero VAD](https://github.com/snakers4/silero-vad) - Voice Activity Detection

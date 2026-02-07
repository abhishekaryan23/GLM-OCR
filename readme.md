# 🍎 GLM-OCR (MAC Optimized)

<p align="center">
  <img src="assets/logo.png" alt="GLM-OCR Logo" width="400"/>
</p>

A premium, locally-running OCR application powered by [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) — the state-of-the-art multimodal document understanding model. Optimized for Apple Silicon using Metal Performance Shaders (MPS).

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![macOS](https://img.shields.io/badge/macOS-12.3+-black?logo=apple)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

### 🔍 Extraction Modes
| Mode | Description |
|------|-------------|
| **Text** | Standard OCR for printed text |
| **Handwriting** | Recognize handwritten notes |
| **Formula** | Extract mathematical formulas (LaTeX) |
| **Table** | Detect and structure tables |
| **Markdown** | Convert documents to Markdown |
| **Full Document** | Complete document analysis with structure |

### 📄 PDF Support (Smart Detection)
- Automatic detection of **image-based** vs **text-based** pages
- Skip text-based pages option (OCR is redundant on text PDFs)
- Per-page analysis report showing page type

### 🛡️ Memory Safety
- Automatic image resizing (max 1120px)
- MPS cache clearing before processing
- Adjustable `Max New Tokens` slider
- Graceful error handling for OOM situations

### 🎨 Premium UI
- **Midnight Theme** with amber accents (#FFB300)
- Glassmorphism panels with backdrop blur
- Pulsing Apple logo with glow animation
- Copy to clipboard & download as `.txt`
- Live character count
- Tab-based Raw/Preview output

---

## 📋 Requirements

- **macOS** 12.3 or later
- **Python** 3.10+ (3.11 recommended)
- **Apple Silicon** (M1/M2/M3/M4)
- ~4-8GB disk space (for model download)

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <repo-url>
cd GLM-oCR

# Create virtual environment
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
# Install PyTorch with MPS support
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

### 3. Run the App
```bash
python app.py
```

The terminal will show:
```
⏳ Loading GLM-OCR model to mps...
✅ Model loaded successfully.
* Running on local URL:  http://127.0.0.1:7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

---

## 📖 Usage

### Image OCR
1. Click **🖼️ Image** tab
2. Upload an image or paste from clipboard
3. Select extraction mode (Text, Formula, Table, etc.)
4. Click **🚀 Extract from Image**

### PDF OCR
1. Click **📄 PDF** tab
2. Upload a PDF file
3. Enable **Skip text-based pages** (recommended)
4. Click **📄 Extract from PDF**
5. Review the page analysis report

### Output Actions
- **📋 Copy** — Copy extracted text to clipboard
- **⬇️ Download .txt** — Save as text file
- **👁️ Preview** — View rendered Markdown/LaTeX

---

## ⚙️ Configuration

### Max New Tokens
Adjust the slider to control output length. Lower values = less memory usage.

| Setting | Use Case |
|---------|----------|
| 256-512 | Short text snippets |
| 1024 | Default, most documents |
| 2048+ | Long documents, large tables |

### Image Resizing
Images are automatically resized to max 1120px on the longest edge to prevent memory issues.

---

## 🗂️ Project Structure

```
GLM-oCR/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
├── readme.md           # This file
├── design/             # Design reference files
└── Issues/             # Issue tracking
```

---

## 🔧 Troubleshooting

### Memory Error
```
⚠️ Memory Error: Invalid buffer size
```
**Solution:** Reduce `Max New Tokens` slider or use smaller images.

### Model Download Slow
First run downloads ~4-8GB model from Hugging Face. Use a stable connection.

### MPS Not Detected
```
⚠️ MPS not found. Falling back to CPU (Slow).
```
**Solution:** Ensure you're on macOS 12.3+ with Apple Silicon.

---

## 📚 Technical Details

### Model
- **Name:** [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)
- **Architecture:** GLM-V encoder-decoder (CogViT + GLM-0.5B)
- **Parameters:** ~0.9B
- **Precision:** float16

### Apple Silicon Optimizations
1. **Unified Memory:** Model loaded directly to MPS device
2. **Precision:** Using `float16` for optimal MPS compatibility
3. **Cache Management:** Explicit MPS cache clearing

---

## 📝 License

MIT License — See LICENSE file for details.

---

## 🙏 Credits

- [GLM-OCR by zai-org](https://huggingface.co/zai-org/GLM-OCR)
- [Gradio](https://gradio.app) for the UI framework
- [PyMuPDF](https://pymupdf.readthedocs.io) for PDF processing
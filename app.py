import gradio as gr
import torch
import os
import tempfile
import traceback
import logging
import fitz
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForImageTextToText
from gradio.themes import Base
from gradio.themes.utils import colors, fonts, sizes
from typing import Tuple, Optional

# ------------------------------------------------------------------------------
# 📊 CONSTANTS
# ------------------------------------------------------------------------------
MAX_IMAGE_SIZE: int = 1120
DEFAULT_PDF_DPI: int = 150
IMAGE_RATIO_THRESHOLD: float = 0.5
MIN_TEXT_LENGTH: int = 50
MIN_TOKENS: int = 256
MAX_TOKENS: int = 8192

# ------------------------------------------------------------------------------
# 📝 LOGGING
# ------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# ⚙️ HARDWARE CONFIGURATION
# ------------------------------------------------------------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
    logger.info("✅ Apple M-Series Chip Detected: Using MPS acceleration.")
else:
    DEVICE = "cpu"
    logger.warning("⚠️ MPS not found. Falling back to CPU (Slow).")

# ------------------------------------------------------------------------------
# 🎨 THEME
# ------------------------------------------------------------------------------
colors.amber = colors.Color(
    name="amber",
    c50="#FFF8E1", c100="#FFECB3", c200="#FFE082", c300="#FFD54F",
    c400="#FFCA28", c500="#FFB300", c600="#FFA000", c700="#FF8F00",
    c800="#FF6F00", c900="#E65100", c950="#121212",
)

class MidnightTheme(Base):
    def __init__(self, *, primary_hue=colors.amber, secondary_hue=colors.slate,
                 neutral_hue=colors.neutral, text_size=sizes.text_lg,
                 font=(fonts.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"),
                 font_mono=(fonts.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace")):
        super().__init__(primary_hue=primary_hue, secondary_hue=secondary_hue,
                         neutral_hue=neutral_hue, text_size=text_size, font=font, font_mono=font_mono)
        super().set(
            body_background_fill="#121212", body_background_fill_dark="#121212",
            block_background_fill="#1E1E1E", block_background_fill_dark="#1E1E1E",
            body_text_color="#FFFFFF", body_text_color_dark="#FFFFFF",
            block_label_text_color="#90A4AE", block_border_color="#333333", block_border_width="1px",
            button_primary_background_fill="#FFB300", button_primary_background_fill_hover="#FFCA28",
            button_primary_text_color="#000000", slider_color="#FFB300", loader_color="#FFB300",
            input_background_fill="#000000", input_border_color="#333333", input_border_color_focus="#FFB300",
        )

midnight_theme = MidnightTheme()

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

body, .gradio-container {
    background-color: #121212 !important;
    background-image: linear-gradient(to right, rgba(255,255,255,0.03) 1px, transparent 1px),
                      linear-gradient(to bottom, rgba(255,255,255,0.03) 1px, transparent 1px) !important;
    background-size: 40px 40px !important;
    font-family: 'Inter', sans-serif !important;
}

#main-title { text-align: center; margin-bottom: 0.5rem; padding: 1.5rem 0; }
#main-title .brand-container { display: inline-flex; align-items: center; justify-content: center; gap: 20px; }
#main-title .apple-logo { width: 80px; height: 80px; filter: drop-shadow(0 0 12px rgba(255,179,0,0.6)); animation: pulse-glow 2s ease-in-out infinite; flex-shrink: 0; }
@keyframes pulse-glow { 0%, 100% { filter: drop-shadow(0 0 8px rgba(255,179,0,0.4)); } 50% { filter: drop-shadow(0 0 16px rgba(255,179,0,0.8)); } }
#main-title .title-group { display: flex; flex-direction: column; align-items: flex-start; gap: 8px; }
#main-title h1 { font-size: 3rem !important; font-weight: 700 !important; letter-spacing: -0.03em; color: white !important; margin: 0; text-shadow: 0 2px 20px rgba(0,0,0,0.5); }
#main-title .mac-badge { display: inline-flex; align-items: center; gap: 8px; font-size: 0.85rem; font-weight: 500; color: #FFB300; background: linear-gradient(135deg, rgba(255,179,0,0.15), rgba(255,179,0,0.05)); border: 1px solid rgba(255,179,0,0.3); padding: 6px 14px; border-radius: 20px; text-transform: uppercase; letter-spacing: 0.08em; box-shadow: 0 0 20px rgba(255,179,0,0.15); }
#subtitle { text-align: center; color: #90A4AE !important; font-size: 1rem; font-weight: 400; letter-spacing: 0.02em; margin-bottom: 2rem; opacity: 0.9; }
.gradio-container .block { border: 1px solid rgba(255,179,0,0.1) !important; background: rgba(30,30,30,0.7) !important; backdrop-filter: blur(10px); transition: all 0.3s ease; }
.gradio-container .block:hover { border-color: rgba(255,179,0,0.25) !important; box-shadow: 0 0 30px rgba(255,179,0,0.08); }
.output-box textarea { font-family: 'JetBrains Mono', monospace !important; background-color: #0d0d0d !important; color: #e0e0e0 !important; font-size: 0.875rem !important; line-height: 1.6 !important; border: 1px solid #333 !important; border-radius: 8px; }
.gradio-container button.primary { background: linear-gradient(135deg, #FFB300, #FF8F00) !important; border: none !important; box-shadow: 0 4px 20px rgba(255,179,0,0.3) !important; transition: all 0.3s ease !important; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600 !important; }
.gradio-container button.primary:hover { transform: translateY(-2px); box-shadow: 0 6px 30px rgba(255,179,0,0.5) !important; }
.gradio-container .tabs .tab-nav button.selected { border-bottom: 2px solid #FFB300 !important; color: #FFB300 !important; }
#char-count { text-align: right; color: #90A4AE; font-size: 0.8rem; padding: 4px 8px; }
.action-buttons { display: flex; gap: 8px; }
"""

# ------------------------------------------------------------------------------
# 🧠 MODEL
# ------------------------------------------------------------------------------
MODEL_PATH = "zai-org/GLM-OCR"
logger.info(f"⏳ Loading GLM-OCR model to {DEVICE}...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    pretrained_model_name_or_path=MODEL_PATH,
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to(DEVICE)
logger.info("✅ Model loaded successfully.")

TASK_PROMPTS = {
    "Text": "Text Recognition:",
    "Handwriting": "Handwriting Recognition:",
    "Formula": "Formula Recognition:",
    "Table": "Table Recognition:",
    "Markdown": "Convert this document to Markdown format:",
    "Full Document": "Perform full document analysis with structure:",
}

# ------------------------------------------------------------------------------
# 📄 PDF PROCESSING
# ------------------------------------------------------------------------------
def analyze_pdf_page(page) -> Tuple[str, str]:
    """Analyze if a PDF page is image-based or text-based."""
    text = page.get_text().strip()
    images = page.get_images()
    
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    
    image_area = 0
    for img in page.get_image_info():
        bbox = img.get('bbox', (0, 0, 0, 0))
        if len(bbox) == 4:
            w = abs(bbox[2] - bbox[0])
            h = abs(bbox[3] - bbox[1])
            image_area += w * h
    
    image_ratio = (image_area / page_area) if page_area > 0 else 0
    has_significant_text = len(text) > MIN_TEXT_LENGTH
    has_images = len(images) > 0
    
    if has_images and image_ratio > IMAGE_RATIO_THRESHOLD and not has_significant_text:
        return "image-based", "✅ Scanned/Image page - OCR recommended"
    elif has_significant_text and not has_images:
        return "text-based", "⚠️ Text-based page - OCR may be redundant"
    elif has_significant_text and has_images:
        return "mixed", "📝 Mixed content - contains both text and images"
    else:
        return "unknown", "❓ Unable to determine page type"

def pdf_to_images_with_analysis(pdf_path: str, dpi: int = DEFAULT_PDF_DPI) -> list:
    """Convert PDF to images with page analysis."""
    results = []
    with fitz.open(pdf_path) as doc:
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_type, analysis = analyze_pdf_page(page)
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            results.append({
                "page_num": page_num + 1,
                "image": img,
                "type": page_type,
                "analysis": analysis
            })
    return results

# ------------------------------------------------------------------------------
# 🖼️ IMAGE PROCESSING
# ------------------------------------------------------------------------------
def resize_image(image: Image.Image, max_size: int = MAX_IMAGE_SIZE) -> Image.Image:
    """Resize image to max dimension for memory safety."""
    width, height = image.size
    if max(width, height) > max_size:
        scale = max_size / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        logger.warning(f"⚠️ Image resized from {width}x{height} to {new_width}x{new_height}")
    return image

def process_single_image(image: Image.Image, task: str, max_new_tokens: int) -> str:
    """Process a single image through OCR."""
    max_new_tokens = max(MIN_TOKENS, min(MAX_TOKENS, max_new_tokens))
    
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    if image.mode in ('RGBA', 'LA', 'P'):
        image = image.convert('RGB')
    image = ImageOps.exif_transpose(image)
    image = resize_image(image, max_size=MAX_IMAGE_SIZE)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    image.save(tmp.name, 'PNG')
    tmp.close()

    try:
        prompt = TASK_PROMPTS.get(task, "Text Recognition:")
        messages = [{"role": "user", "content": [
            {"type": "image", "url": tmp.name},
            {"type": "text", "text": prompt}
        ]}]

        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        ).to(DEVICE)
        inputs.pop("token_type_ids", None)
        
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        output_text = processor.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )
        return output_text.strip()

    except RuntimeError as e:
        if "buffer" in str(e).lower() or "memory" in str(e).lower():
            return f"⚠️ Memory Error: {str(e)}\n\n👉 Try reducing 'Max New Tokens' or resizing your image."
        logger.error(f"Runtime Error: {e}")
        return f"Runtime Error: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        traceback.print_exc()
        return f"Error: {str(e)}"
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)

def process_image(image: Optional[Image.Image], task: str, max_new_tokens: int) -> Tuple[str, str]:
    """Main processing function for images."""
    if image is None:
        return "⚠️ Please upload an image first.", ""
    result = process_single_image(image, task, max_new_tokens)
    return result, ""

def process_pdf(pdf_file, task: str, max_new_tokens: int, skip_text_pages: bool) -> Tuple[str, str]:
    """Process PDF file with page type detection."""
    if pdf_file is None:
        return "⚠️ Please upload a PDF file first.", ""
    
    try:
        pages = pdf_to_images_with_analysis(pdf_file.name)
        results = []
        analysis_report = []
        
        for page_data in pages:
            page_num = page_data["page_num"]
            img = page_data["image"]
            page_type = page_data["type"]
            analysis = page_data["analysis"]
            
            analysis_report.append(f"**Page {page_num}**: {analysis}")
            
            if skip_text_pages and page_type == "text-based":
                results.append(f"--- Page {page_num} (Skipped: Text-based) ---\n[This page contains extractable text and was skipped]")
                continue
            
            result = process_single_image(img, task, max_new_tokens)
            results.append(f"--- Page {page_num} ---\n{result}")
        
        full_result = "\n\n".join(results)
        analysis_html = "\n".join(analysis_report)
        
        return full_result, analysis_html
    except Exception as e:
        logger.error(f"PDF processing error: {e}")
        traceback.print_exc()
        return f"Error processing PDF: {str(e)}", ""

# ------------------------------------------------------------------------------
# 🔧 UTILITIES
# ------------------------------------------------------------------------------
def update_char_count(text: str) -> str:
    if text:
        return f"Characters: {len(text)}"
    return "Characters: 0"

def clear_all() -> Tuple:
    return None, None, "", "", "Characters: 0", ""

def save_text(text: str) -> Optional[str]:
    """Save text to temp file for download."""
    if not text:
        return None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w')
    tmp.write(text)
    tmp.close()
    return tmp.name

# ------------------------------------------------------------------------------
# 🖥️ UI
# ------------------------------------------------------------------------------
with gr.Blocks() as demo:
    
    with gr.Column(elem_id="col-container"):
        gr.Markdown("""
            <div id="main-title">
                <div class="brand-container">
                    <svg class="apple-logo" width="80" height="80" viewBox="0 0 24 24" fill="#FFB300" xmlns="http://www.w3.org/2000/svg">
                        <path d="M18.71 19.5c-.83 1.24-1.71 2.45-3.05 2.47-1.34.03-1.77-.79-3.29-.79-1.53 0-2 .77-3.27.82-1.31.05-2.3-1.32-3.14-2.53C4.25 17 2.94 12.45 4.7 9.39c.87-1.52 2.43-2.48 4.12-2.51 1.28-.02 2.5.87 3.29.87.78 0 2.26-1.07 3.81-.91.65.03 2.47.26 3.64 1.98-.09.06-2.17 1.28-2.15 3.81.03 3.02 2.65 4.03 2.68 4.04-.03.07-.42 1.44-1.38 2.83M13 3.5c.73-.83 1.94-1.46 2.94-1.5.13 1.17-.34 2.35-1.04 3.19-.69.85-1.83 1.51-2.95 1.42-.15-1.15.41-2.35 1.05-3.11z"/>
                    </svg>
                    <div class="title-group">
                        <h1>GLM-OCR</h1>
                        <div class="mac-badge">
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M18.71 19.5c-.83 1.24-1.71 2.45-3.05 2.47-1.34.03-1.77-.79-3.29-.79-1.53 0-2 .77-3.27.82-1.31.05-2.3-1.32-3.14-2.53C4.25 17 2.94 12.45 4.7 9.39c.87-1.52 2.43-2.48 4.12-2.51 1.28-.02 2.5.87 3.29.87.78 0 2.26-1.07 3.81-.91.65.03 2.47.26 3.64 1.98-.09.06-2.17 1.28-2.15 3.81.03 3.02 2.65 4.03 2.68 4.04-.03.07-.42 1.44-1.38 2.83M13 3.5c.73-.83 1.94-1.46 2.94-1.5.13 1.17-.34 2.35-1.04 3.19-.69.85-1.83 1.51-2.95 1.42-.15-1.15.41-2.35 1.05-3.11z"/></svg>
                            MAC Optimized
                        </div>
                    </div>
                </div>
            </div>
            """, elem_id="header-box", sanitize_html=False)
        gr.Markdown("Premium extraction for Text, Handwriting, Formulas, Tables & Documents", elem_id="subtitle")
    
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tabs():
                    with gr.Tab("🖼️ Image"):
                        image_input = gr.Image(type="pil", label="Upload Image", height=350, sources=["upload", "clipboard"])
                    with gr.Tab("📄 PDF"):
                        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
                        skip_text_pages = gr.Checkbox(label="Skip text-based pages (recommended)", value=True)
                        pdf_analysis = gr.Markdown("", elem_id="pdf-analysis")
                
                with gr.Group():
                    task_radio = gr.Radio(
                        choices=list(TASK_PROMPTS.keys()),
                        value="Text",
                        label="Extraction Mode",
                        interactive=True
                    )
                    max_tokens_slider = gr.Slider(
                        minimum=MIN_TOKENS, maximum=MAX_TOKENS, value=1024, step=256,
                        label="Max New Tokens (Reduce if OOM)", interactive=True
                    )
                
                with gr.Row():
                    run_img_btn = gr.Button("🚀 Extract from Image", variant="primary", size="lg")
                    run_pdf_btn = gr.Button("📄 Extract from PDF", variant="primary", size="lg")
                
                clear_btn = gr.Button("🗑️ Clear All", variant="secondary")

            with gr.Column(scale=1):
                with gr.Tabs():
                    with gr.Tab("📝 Raw Text"):
                        output_text = gr.Textbox(label="Extracted Content", lines=18, show_label=False, elem_classes=["output-box"])
                    with gr.Tab("👁️ Preview"):
                        output_md = gr.Markdown(label="Formatted Render")
                
                char_count = gr.Markdown("Characters: 0", elem_id="char-count")
                
                with gr.Row(elem_classes=["action-buttons"]):
                    copy_btn = gr.Button("📋 Copy", size="sm")
                    download_btn = gr.DownloadButton("⬇️ Download .txt", size="sm")

    run_img_btn.click(
        fn=process_image,
        inputs=[image_input, task_radio, max_tokens_slider],
        outputs=[output_text, pdf_analysis]
    ).success(fn=lambda x: x, inputs=[output_text], outputs=[output_md]
    ).success(fn=update_char_count, inputs=[output_text], outputs=[char_count])
    
    run_pdf_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, task_radio, max_tokens_slider, skip_text_pages],
        outputs=[output_text, pdf_analysis]
    ).success(fn=lambda x: x, inputs=[output_text], outputs=[output_md]
    ).success(fn=update_char_count, inputs=[output_text], outputs=[char_count])
    
    clear_btn.click(fn=clear_all, outputs=[image_input, pdf_input, output_text, output_md, char_count, pdf_analysis])
    copy_btn.click(fn=None, inputs=[output_text], js="(text) => { navigator.clipboard.writeText(text); }")
    output_text.change(fn=save_text, inputs=[output_text], outputs=[download_btn])

if __name__ == "__main__":
    demo.launch(theme=midnight_theme, css=CUSTOM_CSS)
"""
FreshScan GPT — Hugging Face Spaces Deployment
================================================
CV  : ResNet50 Transfer Learning (44 classes — fruit/vegetable Fresh vs Rotten)
NLP : microsoft/phi-2 + LoRA fine-tuning (keyword fallback when unavailable)
UI  : Gradio

Folder structure:
  app.py
  requirements.txt
  README.md
  models/
    model_freshness_resnet50.pth    ← copy from original project
    phi2-lora/                      ← copy from original project
      adapter_config.json
      adapter_model.safetensors
      tokenizer files ...
"""

import os
import re
import logging
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import gradio as gr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = os.path.join(BASE_DIR, "models")
CV_MODEL_PATH  = os.path.join(MODELS_DIR, "model_freshness_resnet50.pth")
NLP_LORA_PATH  = os.path.join(MODELS_DIR, "phi2-lora")
NLP_BASE_MODEL = "microsoft/phi-2"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# 44 Class Names — same order as training (ImageFolder alphabetical)
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Apple_Fresh",        "Apple_Rotten",
    "Banana_Fresh",       "Banana_Rotten",
    "Bellpepper_Fresh",   "Bellpepper_Rotten",
    "Bitter_Gourd_Fresh", "Bitter_Gourd_Rotten",
    "Carrot_Fresh",       "Carrot_Rotten",
    "Cucumber_Fresh",     "Cucumber_Rotten",
    "Grape_Fresh",        "Grape_Rotten",
    "Grapes_Fresh",       "Grapes_Rotten",
    "Guava_Fresh",        "Guava_Rotten",
    "Jujube_Fresh",       "Jujube_Rotten",
    "Kaki_Fresh",         "Kaki_Rotten",
    "Lime_Fresh",         "Lime_Rotten",
    "Mango_Fresh",        "Mango_Rotten",
    "Orange_Fresh",       "Orange_Rotten",
    "Papaya_Fresh",       "Papaya_Rotten",
    "Peach_Fresh",        "Peach_Rotten",
    "Pear_Fresh",         "Pear_Rotten",
    "Pomegranate_Fresh",  "Pomegranate_Rotten",
    "Potato_Fresh",       "Potato_Rotten",
    "Strawberry_Fresh",   "Strawberry_Rotten",
    "Tomato_Fresh",       "Tomato_Rotten",
    "Watermelon_Fresh",   "Watermelon_Rotten",
]

STORAGE_TIPS = {
    "Apple":        ("Store in crisper drawer of fridge. Keeps 4–6 weeks.",
                     "Discard or compost. Check neighbouring apples for spread."),
    "Banana":       ("Keep at room temperature away from direct sunlight.",
                     "Use overripe bananas for smoothies or banana bread."),
    "Bellpepper":   ("Refrigerate in produce drawer. Best within 1–2 weeks.",
                     "Discard. Soft or mouldy peppers are unsafe to eat."),
    "Bitter_Gourd": ("Wrap in paper towel, refrigerate, use within 3–4 days.",
                     "Discard. Bitter gourd spoils quickly once soft."),
    "Carrot":       ("Store in sealed bag in fridge. Keeps 3–4 weeks.",
                     "Trim minor soft spots; discard if slimy."),
    "Cucumber":     ("Refrigerate unwashed. Best within 1 week.",
                     "Discard. Slimy cucumbers harbour bacteria."),
    "Grape":        ("Refrigerate unwashed in original bag. Use within 1–2 weeks.",
                     "Remove rotted grapes; use the rest quickly."),
    "Grapes":       ("Refrigerate unwashed in original bag. Use within 1–2 weeks.",
                     "Remove rotted grapes; use the rest quickly."),
    "Guava":        ("Ripen at room temperature, then refrigerate.",
                     "Discard or compost."),
    "Jujube":       ("Room temperature a few days or refrigerate for longer.",
                     "Discard."),
    "Kaki":         ("Ripen at room temperature, then refrigerate.",
                     "Discard. Overripe persimmon becomes very astringent."),
    "Lime":         ("Room temperature 1 week, or refrigerate up to 1 month.",
                     "Discard. Mouldy citrus spreads quickly."),
    "Mango":        ("Ripen at room temperature, then refrigerate once ripe.",
                     "Discard."),
    "Orange":       ("Room temperature 1 week or refrigerate 3–4 weeks.",
                     "Discard. Mouldy citrus."),
    "Papaya":       ("Ripen at room temperature. Refrigerate once ripe for 1 week.",
                     "Discard."),
    "Peach":        ("Ripen at room temperature, then refrigerate. Use in 3–5 days.",
                     "Discard."),
    "Pear":         ("Ripen at room temperature, then refrigerate.",
                     "Discard or use in cooked dishes if only slightly overripe."),
    "Pomegranate":  ("Room temperature 1 week or refrigerate up to 2 months.",
                     "Discard."),
    "Potato":       ("Store in cool, dark, dry place. Do not refrigerate.",
                     "Discard if soft, green-tinged, or heavily sprouted."),
    "Strawberry":   ("Refrigerate unwashed. Consume within 2–3 days.",
                     "Discard. Mould spreads to other berries quickly."),
    "Tomato":       ("Room temperature for best flavour. Up to 1 week.",
                     "Discard."),
    "Watermelon":   ("Store whole at room temperature. Refrigerate once cut.",
                     "Discard."),
}

# ─────────────────────────────────────────────────────────────────────────────
# CV Model — ResNet50
# ─────────────────────────────────────────────────────────────────────────────
_cv_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_cv_model = None


def _build_resnet50(num_classes: int = 44) -> nn.Module:
    m = models.resnet50(weights=None)
    in_feats = m.fc.in_features  # 2048
    m.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_feats, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )
    return m


def load_cv_model():
    global _cv_model
    if _cv_model is not None:
        return _cv_model
    if not os.path.exists(CV_MODEL_PATH):
        raise FileNotFoundError(
            f"CV model not found: {CV_MODEL_PATH}\n"
            "Please upload models/model_freshness_resnet50.pth to this Space."
        )
    log.info("Loading CV model (ResNet50)...")
    m = _build_resnet50(num_classes=len(CLASS_NAMES))
    state = torch.load(CV_MODEL_PATH, map_location=DEVICE, weights_only=True)
    m.load_state_dict(state)
    m.to(DEVICE)
    m.eval()
    _cv_model = m
    log.info(f"CV model ready on {DEVICE}.")
    return _cv_model


def predict_freshness(pil_img: Image.Image) -> dict:
    m = load_cv_model()
    tensor = _cv_transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits    = m(tensor)
        probs     = torch.softmax(logits, dim=1)
        top3_prob, top3_idx = torch.topk(probs[0], 3)
        conf, pred_idx      = probs[0].max(0)

    class_name = CLASS_NAMES[pred_idx.item()]
    conf_val   = conf.item()

    # Parse class name e.g. "Bitter_Gourd_Fresh" → item="Bitter_Gourd", cond="Fresh"
    if class_name.endswith("_Fresh"):
        condition = "Fresh"
        item_raw  = class_name[:-6]
    else:
        condition = "Rotten"
        item_raw  = class_name[:-7]

    item_display = item_raw.replace("_", " ")

    # Freshness score: higher = fresher
    score = int(round(conf_val * 100)) if condition == "Fresh" else int(round((1.0 - conf_val) * 100))

    status = "fresh" if score >= 70 else ("moderate" if score >= 40 else "spoiled")

    tip_fresh, tip_rotten = STORAGE_TIPS.get(
        item_raw,
        ("Store in a cool, dry place and consume soon.",
         "Discard and check surrounding produce.")
    )
    recommendation = tip_fresh if status in ("fresh", "moderate") else tip_rotten

    emoji = {"fresh": "✅", "moderate": "⚠️", "spoiled": "❌"}[status]
    if status == "fresh":
        summary = f"Great news! This **{item_display}** looks very fresh! {emoji}"
    elif status == "moderate":
        summary = f"This **{item_display}** is at moderate freshness. {emoji} Consume soon."
    else:
        summary = f"{emoji} This **{item_display}** shows signs of spoilage."

    alternatives = ", ".join(
        f"{CLASS_NAMES[i.item()].replace('_', ' ')} ({p.item()*100:.0f}%)"
        for p, i in zip(top3_prob[1:], top3_idx[1:])
    )

    return {
        "itemName":       item_display,
        "status":         status,
        "score":          score,
        "summary":        summary,
        "recommendation": recommendation,
        "class":          class_name,
        "condition":      condition,
        "confidence":     round(conf_val, 4),
        "alternatives":   alternatives or "—",
    }


# ─────────────────────────────────────────────────────────────────────────────
# NLP Model — Phi-2 + LoRA (lazy loaded)
# ─────────────────────────────────────────────────────────────────────────────
_nlp_model     = None
_nlp_tokenizer = None
_nlp_ready     = False
_nlp_attempted = False


def load_nlp_model() -> bool:
    global _nlp_model, _nlp_tokenizer, _nlp_ready, _nlp_attempted
    if _nlp_ready:
        return True
    if _nlp_attempted:
        return False
    _nlp_attempted = True

    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel

        log.info(f"Loading NLP tokenizer from {NLP_LORA_PATH}...")
        _nlp_tokenizer = AutoTokenizer.from_pretrained(NLP_LORA_PATH)
        _nlp_tokenizer.pad_token = _nlp_tokenizer.eos_token

        log.info(f"Loading base model {NLP_BASE_MODEL} (may take a few minutes on first run)...")
        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    NLP_BASE_MODEL,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    trust_remote_code=True,
                )
                log.info("Base model loaded with 4-bit quantization on GPU.")
            except Exception as e:
                log.warning(f"4-bit quantization failed ({e}), falling back to float16...")
                base = AutoModelForCausalLM.from_pretrained(
                    NLP_BASE_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                )
        else:
            log.info("No CUDA available, loading model on CPU (inference will be slow)...")
            base = AutoModelForCausalLM.from_pretrained(
                NLP_BASE_MODEL,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

        log.info(f"Applying LoRA adapter from {NLP_LORA_PATH}...")
        _nlp_model = PeftModel.from_pretrained(base, NLP_LORA_PATH)
        _nlp_model.eval()
        _nlp_ready = True
        log.info("NLP model (Phi-2 + LoRA) ready.")
        return True

    except Exception as exc:
        log.warning(f"NLP model failed to load: {exc}")
        log.warning("Chat will use keyword-based fallback responses.")
        return False


def generate_nlp_response(text: str, max_new_tokens: int = 200) -> str | None:
    if not load_nlp_model():
        return None

    prompt = (
        "You are a helpful assistant specializing in fruit and vegetable freshness.\n\n"
        f"Question: {text}\n\n"
        "Answer:"
    )

    enc = _nlp_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc["input_ids"]

    if hasattr(_nlp_model, "device"):
        input_ids = input_ids.to(_nlp_model.device)

    with torch.no_grad():
        out = _nlp_model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=_nlp_tokenizer.eos_token_id,
        )

    new_tokens = out[0][input_ids.shape[1]:]
    response   = _nlp_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return response if response else None


# ─────────────────────────────────────────────────────────────────────────────
# Fallback keyword-based responses
# ─────────────────────────────────────────────────────────────────────────────
def _fallback_response(text: str) -> str:
    l = text.lower()
    kata = set(re.findall(r"[a-z]+", l))   # cocokkan kata utuh, supaya "this" tidak terbaca "hi"
    if kata & {"hi", "hello", "hey", "halo"}:
        return (
            "Hello! I'm FreshScan GPT 👋\n\n"
            "I can help you with:\n"
            "• **Photo analysis** — upload a photo for a freshness score\n"
            "• **Storage tips** — ask how to store specific produce\n"
            "• **Shelf life** — find out how long produce lasts\n\n"
            "How can I help you today?"
        )
    if any(w in l for w in ["store", "storage", "keep", "simpan"]):
        return (
            "**Produce Storage Tips** 🧊\n\n"
            "• **Fridge (0–4°C):** berries, leafy greens, carrots, bell peppers\n"
            "• **Room temp:** bananas, tomatoes, avocados (until ripe), onions\n"
            "• **Separate ethylene producers:** keep apples away from lettuce\n"
            "• **Moisture control:** store greens with a paper towel\n\n"
            "Upload a photo to check your specific produce!"
        )
    if any(w in l for w in ["shelf", "how long", "last", "expire", "berapa lama"]):
        return (
            "**Shelf Life Guide** 📋\n\n"
            "• 🍎 Apples — 4–6 weeks (fridge)\n"
            "• 🍌 Bananas — 2–5 days (room temp)\n"
            "• 🥕 Carrots — 3–4 weeks (fridge)\n"
            "• 🍅 Tomatoes — 5–7 days (room temp)\n"
            "• 🍓 Strawberries — 2–3 days (fridge)\n\n"
            "Want me to check your produce? Upload a photo!"
        )
    if any(w in l for w in ["fresh", "check", "analyze", "scan", "detect", "cek"]):
        return (
            "I'd love to analyze your produce! 🔍\n\n"
            "Please **upload a photo** using the Fresh Scan tab. I'll check:\n"
            "• Visual appearance & colour\n"
            "• Freshness score (0–100)\n"
            "• Status (Fresh / Moderate / Spoiled)\n"
            "• Personalised storage recommendation"
        )
    if any(w in l for w in ["ripe", "ripen", "matang"]):
        return (
            "**Ripeness Signs** 🍑\n\n"
            "• **Banana:** yellow with slight brown spots = peak ripeness\n"
            "• **Avocado:** yields gently to pressure = ready\n"
            "• **Mango:** fragrant near stem, slight give = ripe\n"
            "• **Tomato:** deep even colour, slight give = perfect\n\n"
            "Upload a photo for an AI freshness score!"
        )
    return (
        "I specialize in **fruit & vegetable freshness analysis** 🌿\n\n"
        "• 📸 Upload a photo for a freshness score\n"
        "• 📚 Ask about storage tips\n"
        "• ⏰ Ask about shelf life\n"
        "• 🍎 Ask about ripeness signs\n\n"
        "Try uploading a photo or ask me anything about produce freshness!"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI callback functions
# ─────────────────────────────────────────────────────────────────────────────
def analyze_image_ui(image):
    if image is None:
        return "⚠️ Please upload an image first.", "", "", "", ""

    try:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        result = predict_freshness(image)

        status_labels = {"fresh": "✅ Fresh", "moderate": "⚠️ Moderate", "spoiled": "❌ Spoiled"}
        status_display = status_labels[result["status"]]

        filled = result["score"] // 10
        score_bar = "█" * filled + "░" * (10 - filled) + f"  {result['score']}/100"

        details_md = (
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| Detected Item | **{result['itemName']}** |\n"
            f"| Condition | **{result['condition']}** |\n"
            f"| Confidence | **{result['confidence']*100:.1f}%** |\n"
            f"| Freshness Score | **{result['score']}/100** |\n"
            f"| Top Alternatives | {result['alternatives']} |"
        )

        return (
            result["summary"],
            status_display,
            score_bar,
            details_md,
            result["recommendation"],
        )

    except FileNotFoundError as e:
        return str(e), "", "", "", ""
    except Exception as e:
        log.exception("Error in analyze_image_ui")
        return f"❌ Error: {str(e)}", "", "", "", ""


def chat_fn(message, history):
    if not message or not message.strip():
        return history, ""

    response = generate_nlp_response(message.strip())
    if not response:
        response = _fallback_response(message.strip()) + "\n\n_(Template answer: the Phi-2 model is not loaded.)_"

    history = list(history or [])
    # Gradio 6.x: format messages baru pakai dict {role, content}
    history.append({"role": "user",      "content": message.strip()})
    history.append({"role": "assistant", "content": response})
    return history, ""


# ─────────────────────────────────────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
/* ── Global ── */
body, .gradio-container {
    background: #0f172a !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: #f1f5f9 !important;
}

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #052e16 0%, #14532d 50%, #052e16 100%);
    border: 1px solid #166534;
    border-radius: 18px;
    padding: 30px 40px;
    margin-bottom: 24px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(34, 197, 94, 0.15);
}

.main-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4ade80 0%, #86efac 50%, #22d3ee 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px;
    letter-spacing: -1px;
}

.main-header .subtitle {
    color: #94a3b8;
    font-size: 1rem;
    margin: 0;
}

.main-header .status-bar {
    margin-top: 12px;
    font-size: 0.82rem;
    color: #64748b;
    display: flex;
    justify-content: center;
    gap: 20px;
    flex-wrap: wrap;
}

/* ── Tabs ── */
.tabs > .tab-nav > button {
    background: #1e293b !important;
    color: #94a3b8 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 8px 18px !important;
    transition: all 0.2s ease !important;
}

.tabs > .tab-nav > button.selected {
    background: linear-gradient(135deg, #166534, #15803d) !important;
    color: #4ade80 !important;
    border-color: #22c55e !important;
    box-shadow: 0 2px 8px rgba(34, 197, 94, 0.25) !important;
}

/* ── Cards / Panels ── */
.panel, .gr-box, .gr-panel {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 14px !important;
}

/* ── Inputs ── */
input[type="text"], textarea, .gr-text-input, .gr-textbox {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    color: #f1f5f9 !important;
    border-radius: 10px !important;
    font-size: 0.92rem !important;
}

input[type="text"]:focus, textarea:focus {
    border-color: #22c55e !important;
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.15) !important;
    outline: none !important;
}

/* ── Buttons ── */
.gr-button-primary, button[variant="primary"] {
    background: linear-gradient(135deg, #16a34a, #15803d) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(22, 163, 74, 0.3) !important;
}

.gr-button-primary:hover, button[variant="primary"]:hover {
    background: linear-gradient(135deg, #15803d, #14532d) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(22, 163, 74, 0.4) !important;
}

/* ── Labels ── */
label, .gr-label {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

/* ── Image upload ── */
.gr-image {
    border: 2px dashed #334155 !important;
    border-radius: 14px !important;
    background: #0f172a !important;
    transition: border-color 0.2s !important;
}

.gr-image:hover {
    border-color: #22c55e !important;
}

/* ── Chatbot ── */
.chatbot {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 14px !important;
}

/* ── Markdown / Text outputs ── */
.gr-markdown, .gr-textbox-output, .gr-text-output {
    background: #0f172a !important;
    color: #f1f5f9 !important;
    border-radius: 10px !important;
    border: 1px solid #334155 !important;
    padding: 12px !important;
}

/* ── Footer ── */
.footer-note {
    text-align: center;
    color: #475569;
    font-size: 0.78rem;
    margin-top: 20px;
    padding: 14px;
    border-top: 1px solid #1e293b;
}
"""

# ─────────────────────────────────────────────────────────────────────────────
# Load CV model at startup
# ─────────────────────────────────────────────────────────────────────────────
try:
    load_cv_model()
    CV_STATUS = "✅ CV Model (ResNet50) — Ready"
except Exception as e:
    CV_STATUS = f"❌ CV Model — {e}"
    log.error(f"Failed to load CV model at startup: {e}")

NLP_STATUS = "⏳ NLP Model (Phi-2 + LoRA) — loads on first chat"


# ─────────────────────────────────────────────────────────────────────────────
# Build Gradio UI
# ─────────────────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="FreshScan GPT") as demo:

        # ── Header ──────────────────────────────────────────────────────────
        gr.HTML(f"""
        <div class="main-header">
            <h1>🍎 FreshScan GPT</h1>
            <p class="subtitle">AI-powered Fruit &amp; Vegetable Freshness Analysis</p>
            <div class="status-bar">
                <span>{CV_STATUS}</span>
                <span>|</span>
                <span>{NLP_STATUS}</span>
            </div>
        </div>
        """)

        with gr.Tabs():

            # ── Tab 1: Fresh Scan ────────────────────────────────────────────
            with gr.Tab("📸 Fresh Scan"):
                with gr.Row(equal_height=False):

                    # Left column — input
                    with gr.Column(scale=1, min_width=300):
                        image_input = gr.Image(
                            type="pil",
                            label="Upload Produce Photo",
                            height=300,
                            sources=["upload", "clipboard"],
                        )
                        analyze_btn = gr.Button(
                            "🔍 Analyze Freshness",
                            variant="primary",
                            size="lg",
                        )
                        gr.Markdown(
                            "**Supported produce (22 labels):**  \n"
                            "Apple · Banana · Bell Pepper · Bitter Gourd · Carrot · "
                            "Cucumber · Grape · Grapes · Guava · Jujube · Kaki · Lime · Mango · "
                            "Orange · Papaya · Peach · Pear · Pomegranate · Potato · "
                            "Strawberry · Tomato · Watermelon"
                        )

                    # Right column — results
                    with gr.Column(scale=1, min_width=300):
                        summary_out        = gr.Markdown(label="Summary", value="")
                        with gr.Row():
                            status_out     = gr.Textbox(label="Status", interactive=False, scale=1)
                            score_out      = gr.Textbox(label="Freshness Score", interactive=False, scale=2)
                        details_out        = gr.Markdown(label="Details", value="")
                        recommendation_out = gr.Textbox(
                            label="Storage Recommendation",
                            interactive=False,
                            lines=2,
                        )

                analyze_btn.click(
                    fn=analyze_image_ui,
                    inputs=[image_input],
                    outputs=[summary_out, status_out, score_out, details_out, recommendation_out],
                )

            # ── Tab 2: Chat ──────────────────────────────────────────────────
            with gr.Tab("💬 Chat"):
                gr.Markdown(
                    "Chat with FreshScan GPT about storage tips, shelf life, and ripeness. "
                    "Uses Phi-2 + LoRA (loads on first message) or keyword fallback."
                )
                chatbot = gr.Chatbot(
                    label="FreshScan GPT",
                    height=400,
                    show_label=False,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask about storage tips, shelf life, ripeness signs...",
                        show_label=False,
                        scale=5,
                        lines=1,
                    )
                    send_btn  = gr.Button("Send ➤", variant="primary", scale=1, min_width=90)

                clear_btn = gr.Button("🗑️ Clear chat", size="sm")

                gr.Examples(
                    examples=[
                        ["Hello! What can you help me with?"],
                        ["How should I store apples?"],
                        ["How long do strawberries last in the fridge?"],
                        ["What are the signs of a ripe mango?"],
                        ["Give me general produce storage tips"],
                    ],
                    inputs=msg_input,
                    label="Quick questions",
                )

                send_btn.click(chat_fn, [msg_input, chatbot], [chatbot, msg_input])
                msg_input.submit(chat_fn, [msg_input, chatbot], [chatbot, msg_input])
                clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_input])

            # ── Tab 3: About ─────────────────────────────────────────────────
            with gr.Tab("ℹ️ About"):
                gr.Markdown("""
## FreshScan GPT

An AI-powered web application that combines **Computer Vision** and **Natural Language Processing**
to analyze the freshness of fruits and vegetables.

---

### Models

| Component | Architecture | Details |
|-----------|-------------|---------|
| **CV Model** | ResNet50 Transfer Learning | 44 classes (22 produce types × Fresh/Rotten) |
| **NLP Model** | Microsoft Phi-2 (2.7B) + LoRA | Fine-tuned on fruit/vegetable freshness knowledge |

### Freshness Score

| Score | Status | Recommendation |
|-------|--------|---------------|
| **70 – 100** | ✅ Fresh | Store normally, good condition |
| **40 – 69** | ⚠️ Moderate | Consume within a few days |
| **0 – 39** | ❌ Spoiled | Discard or compost |

### Supported Produce (22 labels)

Apple, Banana, Bell Pepper, Bitter Gourd, Carrot, Cucumber, Grape, Grapes,
Guava, Jujube, Kaki (Persimmon), Lime, Mango, Orange, Papaya, Peach,
Pear, Pomegranate, Potato, Strawberry, Tomato, Watermelon

### Tech Stack

- **CV:** PyTorch + TorchVision (ResNet50)
- **NLP:** HuggingFace Transformers + PEFT (LoRA)
- **UI:** Gradio
- **Deployment:** Hugging Face Spaces

---

*AOL NLP & CV Project — Semester 4*
                """)

        gr.HTML(
            '<div class="footer-note">'
            'FreshScan GPT &nbsp;·&nbsp; AOL NLP &amp; CV Project &nbsp;·&nbsp; '
            'Built with PyTorch &amp; Gradio'
            '</div>'
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Base(),
        css=CSS,
        js="() => document.body.classList.add('dark')",  # CSS di atas dibuat untuk mode gelap
    )

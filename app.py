from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import T5ForConditionalGeneration, T5Tokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_summary_model"
INDEX_FILE = BASE_DIR / "index.html"

app = FastAPI(title="Text Summarizer", version="1.0.0")
app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets") if (BASE_DIR / "assets").exists() else None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = None
model = None
model_lock = Lock()


class SummaryRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=12000)


def load_model():
    """Load the locally fine-tuned T5 model once, when the first request arrives."""
    global tokenizer, model

    if tokenizer is not None and model is not None:
        return

    if not MODEL_DIR.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Fine-tuned model not found. Run the training notebook first and "
                "save the model/tokenizer to ./saved_summary_model."
            ),
        )

    with model_lock:
        if tokenizer is None or model is None:
            try:
                loaded_tokenizer = T5Tokenizer.from_pretrained(str(MODEL_DIR))
                loaded_model = T5ForConditionalGeneration.from_pretrained(str(MODEL_DIR))
                loaded_model.to(device)
                loaded_model.eval()
                tokenizer, model = loaded_tokenizer, loaded_model
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not load the fine-tuned model: {exc}",
                ) from exc


@app.get("/")
def home():
    return FileResponse(INDEX_FILE)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_directory_exists": MODEL_DIR.exists(),
        "device": str(device),
    }


@app.post("/api/summarize")
def summarize(request: SummaryRequest):
    load_model()

    try:
        inputs = tokenizer(
            request.text.strip(),
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding="max_length",
        ).to(device)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=150,
                num_beams=4,
                early_stopping=True,
            )

        summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        if not summary:
            raise HTTPException(status_code=500, detail="The model returned an empty summary.")

        return {"summary": summary}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc

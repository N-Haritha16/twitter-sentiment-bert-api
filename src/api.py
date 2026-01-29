import os

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoConfig,
)

MODEL_PATH = os.getenv("MODEL_PATH", "model_output")

app = FastAPI()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

config = AutoConfig.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    config=config,
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    text = payload.text
    if not text.strip():
        return {"sentiment": "neutral", "confidence": 0.0}

    encodings = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings)
        probs = torch.softmax(outputs.logits, dim=-1)
        conf, pred = torch.max(probs, dim=-1)

    label_idx = int(pred.item())
    sentiment = model.config.id2label.get(label_idx, "neutral")
    confidence = float(conf.item())

    return {"sentiment": sentiment, "confidence": confidence}

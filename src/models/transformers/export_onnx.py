import os
from pathlib import Path
import time
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models" / "transformers" / "pubmedbert"
ONNX_DIR = PROJECT_ROOT / "models" / "transformers" / "pubmedbert_onnx"

def export_and_quantize():
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    raw_onnx_path = ONNX_DIR / "model.onnx"
    quant_onnx_path = ONNX_DIR / "model_quantized.onnx"

    print(f"[ONNX Export] Loading fine-tuned PubMedBERT from {MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        attn_implementation="eager"
    )
    model.eval()

    # Create dummy inputs
    sample_text = "Severe fever, cough, joint stiffness and shortness of breath"
    inputs = tokenizer(
        sample_text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    print(f"[ONNX Export] Exporting to ONNX at {raw_onnx_path}...")
    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"]),
        str(raw_onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"}
        },
        opset_version=14,
        do_constant_folding=True
    )
    print(f"[ONNX Export] Raw ONNX export successful! File size: {raw_onnx_path.stat().st_size / (1024*1024):.2f} MB")

    print(f"[ONNX Export] Performing dynamic INT8 quantization...")
    quantize_dynamic(
        model_input=str(raw_onnx_path),
        model_output=str(quant_onnx_path),
        weight_type=QuantType.QInt8
    )
    print(f"[ONNX Export] Quantized ONNX successful! File size: {quant_onnx_path.stat().st_size / (1024*1024):.2f} MB")

    # Verify Inference
    print("[ONNX Export] Verifying ONNX Runtime inference...")
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(quant_onnx_path), session_options, providers=["CPUExecutionProvider"])

    test_input = tokenizer(
        ["severe chest pain radiating to left arm", "severe itching between fingers at night"],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="np"
    )

    t0 = time.perf_counter()
    ort_outputs = session.run(
        None,
        {
            "input_ids": test_input["input_ids"],
            "attention_mask": test_input["attention_mask"]
        }
    )
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000

    logits = ort_outputs[0]
    probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
    print(f"[ONNX Export] Benchmark latency: {latency_ms:.2f} ms for batch of 2")
    print(f"[ONNX Export] Top predicted class for sample 1: {np.argmax(probs[0])} ({probs[0].max():.4f})")
    print(f"[ONNX Export] Top predicted class for sample 2: {np.argmax(probs[1])} ({probs[1].max():.4f})")
    print("[ONNX Export] All ONNX export and quantization verification completed successfully!")

if __name__ == "__main__":
    export_and_quantize()

"""Export MiniLM-L3-v2 to ONNX for runtime use (build-time only)."""
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
import torch

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "onnx_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Loading {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)
model.eval()

# Get the underlying transformer (MiniLM model)
transformer = model[0].auto_model

# Export to ONNX with dynamic axes for variable-length input
dummy_input_ids = torch.randint(0, 100, (1, 128))
dummy_attention_mask = torch.ones(1, 128, dtype=torch.long)

print("Exporting to ONNX...")
torch.onnx.export(
    transformer,
    (dummy_input_ids, dummy_attention_mask),
    OUTPUT_DIR / "model.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    },
    opset_version=14,
)

# Save tokenizer so runtime can load it without downloading
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"ONNX model + tokenizer saved to {OUTPUT_DIR}")
print(f"  - model.onnx ({sum(f.stat().st_size for f in OUTPUT_DIR.rglob('*') if f.is_file()) / 1024 / 1024:.0f} MB)")

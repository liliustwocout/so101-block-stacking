"""Tải các phần đã học sẵn từ Hugging Face về hoc_san/, cần trước khi luyện LiteVA hay SmolVLA.

    python hoc_san.py                       (tải cả ba)
    python hoc_san.py convnext-v2-atto      (chỉ phần nhìn của LiteVA)
"""
import sys
from pathlib import Path

LEARNED = {  # bản cố định, để lần nào tải cũng đúng một thứ
    "convnext-v2-atto": ("facebook/convnextv2-atto-1k-224", "c7eab08296c3bca2631738322afc3d05373acc8f", ["config.json", "model.safetensors", "preprocessor_config.json"], []),
    "smolvla_base": ("lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6", ["*.json", "*.safetensors"], []),
    "smolvlm2_500m": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad", ["*.json", "*.txt", "*.jinja"], ["onnx/*"]),
}

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    for name in sys.argv[1:] or LEARNED:
        repo, version, wanted, skipped = LEARNED[name]
        snapshot_download(repo, revision=version, local_dir=Path(__file__).parent / "hoc_san" / name, allow_patterns=wanted, ignore_patterns=skipped)
        print("Đã có", name, flush=True)

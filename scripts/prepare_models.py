#!/usr/bin/env python3
"""
Download HyperCLOVAX-SEED-Omni-8B model files and build local PT caches.

Usage:
    python scripts/prepare_models.py
    python scripts/prepare_models.py --repo-id naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from safetensors import safe_open
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B"
IGNORE_PATTERNS = [
    "decoder/vision/*",  # Vision decoder (~5GB)
    "HyperCLOVA_X_8B_Omni.pdf",  # Documentation PDF (~30MB)
]


def configure_hf_cache(hf_home: Path) -> None:
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_home)
    os.environ["HF_DATASETS_CACHE"] = str(hf_home)


def download_snapshot(repo_id: str, hf_home: Path) -> None:
    from huggingface_hub import snapshot_download
    repo_cache_dir = hf_home / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_cache_dir / "snapshots"
    if snapshots_dir.exists() and any(snapshots_dir.iterdir()):
        logger.info("Found existing snapshots in %s", snapshots_dir)
        return

    logger.info("Downloading %s into %s", repo_id, hf_home)
    snapshot_download(
        repo_id=repo_id,
        cache_dir=str(hf_home),
        resume_download=True,
        ignore_patterns=IGNORE_PATTERNS,
    )


def resolve_snapshot_dir(model_root: Path, hf_home: Path, repo_id: str) -> Path:
    repo_dir = f"models--{repo_id.replace('/', '--')}"
    search_roots = [hf_home, model_root]
    for root in search_roots:
        repo_cache = root / repo_dir
        snapshots_dir = repo_cache / "snapshots"
        if snapshots_dir.exists():
            snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
            if snapshots:
                return snapshots[-1]
    return model_root


def ensure_model_dir(model_dir: Path, target_dir: Path) -> None:
    model_dir.parent.mkdir(parents=True, exist_ok=True)

    if model_dir.is_symlink():
        try:
            if model_dir.resolve() == target_dir.resolve():
                return
        except FileNotFoundError:
            model_dir.unlink()
        else:
            raise FileExistsError(
                f"{model_dir} already points to a different target. Remove it or choose another --model-dir."
            )

    if model_dir.exists():
        try:
            if model_dir.samefile(target_dir):
                return
        except FileNotFoundError:
            pass
        raise FileExistsError(
            f"{model_dir} already exists. Remove it or choose another --model-dir."
        )

    model_dir.symlink_to(target_dir, target_is_directory=True)
    logger.info("Linked %s -> %s", model_dir, target_dir)


def _extract_and_save(prefix: str, save_path: Path, model_dir: Path) -> Path:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Index not found: {index_path}")

    with open(index_path) as f:
        index = json.load(f)

    weights = {}
    files_to_load = set()
    for key, filename in index["weight_map"].items():
        if key.startswith(prefix):
            files_to_load.add(filename)

    for filename in files_to_load:
        filepath = model_dir / filename
        with safe_open(filepath, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if key.startswith(prefix):
                    new_key = key[len(prefix):]
                    weights[new_key] = sf.get_tensor(key)

    if not weights:
        raise RuntimeError(f"No weights extracted for prefix: {prefix}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, save_path)
    logger.info("[Extracted] %s -> %s", prefix, save_path)
    return save_path


def prepare_audio_weights(model_dir: Path, cache_root: Path) -> Path:
    audio_path = cache_root / "audio_weights.pt"
    if not audio_path.exists():
        _extract_and_save("model.audio_model.", audio_path, model_dir)
    return audio_path


def prepare_audio_projector_weights(model_dir: Path, cache_root: Path) -> Path:
    projector_path = cache_root / "audio_projector_weights.pt"
    if not projector_path.exists():
        _extract_and_save("model.audio_projector.", projector_path, model_dir)
    return projector_path


def prepare_discrete_weights(model_dir: Path, cache_root: Path) -> Path:
    discrete_path = cache_root / "discrete_audio_weights.pt"
    if not discrete_path.exists():
        _extract_and_save("model.discrete_audio_model.", discrete_path, model_dir)
    return discrete_path


def build_pt_cache(model_dir: Path, cache_root: Path) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    logger.info("Preparing PT caches in %s", cache_root)
    prepare_audio_weights(model_dir, cache_root)
    prepare_audio_projector_weights(model_dir, cache_root)
    prepare_discrete_weights(model_dir, cache_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare S2S model assets")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID")
    parser.add_argument("--model-root", type=Path, default=settings.model_root, help="Model root directory")
    parser.add_argument("--model-dir", type=Path, default=settings.model_dir, help="Resolved model directory")
    parser.add_argument("--hf-home", type=Path, default=settings.hf_home, help="HF cache directory")
    parser.add_argument("--cache-dir", type=Path, default=settings.model_cache, help="PT cache directory")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()

    model_root = resolve_path(args.model_root)
    model_dir = resolve_path(args.model_dir)
    hf_home = resolve_path(args.hf_home)
    cache_dir = resolve_path(args.cache_dir)

    configure_hf_cache(hf_home)
    download_snapshot(args.repo_id, hf_home)

    snapshot_dir = resolve_snapshot_dir(model_root, hf_home, repo_id=args.repo_id)
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {snapshot_dir}")

    ensure_model_dir(model_dir, snapshot_dir)
    build_pt_cache(snapshot_dir, cache_dir)
    logger.info("Model preparation complete.")


if __name__ == "__main__":
    main()

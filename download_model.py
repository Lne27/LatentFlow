#!/usr/bin/env python3

import os
import sys
import time

import main as backend


def _dir_size_bytes(path: str) -> int:
    try:
        total = 0
        for root, _, files in os.walk(path):
            for name in files:
                fp = os.path.join(root, name)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total
    except Exception:
        return 0


def _format_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(max(0, n))
    for u in units:
        if x < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(x)}{u}"
            return f"{x:.2f}{u}"
        x /= 1024.0
    return f"{n}B"


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")

    print(f"Model dir: {backend.Config.MODEL_DIR.resolve()}")
    print(f"  TORCH_HOME: {backend.Config.TORCH_HOME_DIR.resolve()}")
    print(f"  HF_HOME: {backend.Config.HF_HOME_DIR.resolve()}")
    print(f"  MODELSCOPE: {backend.Config.MODELSCOPE_DIR.resolve()}")

    model_ids = ["resnet50", "vit", "clip", "dinov2"]
    print(f"Models: {model_ids}")

    failures = []
    overall_start = time.time()
    base_size = _dir_size_bytes(str(backend.Config.MODEL_DIR.resolve()))

    for i, model_id in enumerate(model_ids, start=1):
        try:
            start = time.time()
            before = _dir_size_bytes(str(backend.Config.MODEL_DIR.resolve()))
            print(f"[{i}/{len(model_ids)}] Downloading: {model_id} ...")
            if model_id == "resnet50":
                import torchvision

                weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
                _ = torchvision.models.resnet50(weights=weights)
            elif model_id == "vit":
                import torchvision

                weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
                _ = torchvision.models.vit_b_16(weights=weights)
            elif model_id == "clip":
                from huggingface_hub import snapshot_download

                repo_id = os.getenv("LATENTFLOW_HF_CLIP_ID", "openai/clip-vit-base-patch32")
                _ = snapshot_download(repo_id, cache_dir=str((backend.Config.HF_HOME_DIR / "hub").resolve()))
            elif model_id == "dinov2":
                from huggingface_hub import snapshot_download

                repo_id = os.getenv("LATENTFLOW_HF_DINOV2_ID", "facebook/dinov2-base")
                _ = snapshot_download(repo_id, cache_dir=str((backend.Config.HF_HOME_DIR / "hub").resolve()))
            else:
                raise ValueError(f"Unknown model: {model_id}")
            after = _dir_size_bytes(str(backend.Config.MODEL_DIR.resolve()))
            delta = after - before
            cost = time.time() - start
            print(f"[{i}/{len(model_ids)}] OK: {model_id} (+{_format_bytes(delta)} in {cost:.1f}s)")
        except Exception as e:
            failures.append((model_id, str(e)))
            print(f"FAIL: {model_id}: {e}", file=sys.stderr)

    if failures:
        print("\nFailures:", file=sys.stderr)
        for model_id, err in failures:
            print(f"  - {model_id}: {err}", file=sys.stderr)
        return 1

    total_cost = time.time() - overall_start
    total_size = _dir_size_bytes(str(backend.Config.MODEL_DIR.resolve()))
    print(f"Done in {total_cost:.1f}s, models dir size: {_format_bytes(total_size)} (+{_format_bytes(total_size - base_size)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

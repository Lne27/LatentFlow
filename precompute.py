#!/usr/bin/env python3

import argparse
from tqdm import tqdm
import numpy as np
import torch

import main as backend

def main():
    parser = argparse.ArgumentParser(description="Precompute features and reductions")
    parser.add_argument("--datasets", nargs="+", default=["cifar10"], help="Datasets to process")
    parser.add_argument("--models", nargs="+", default=["resnet50"], help="Models to use")
    parser.add_argument("--sample_sizes", nargs="+", type=int, default=[500],
                       help="Sample sizes")
    parser.add_argument("--algorithms", nargs="+", default=["pca", "tsne"], help="Reduction algorithms")
    parser.add_argument("--only_features", action="store_true", help="Only precompute and store features")
    parser.add_argument("--all", action="store_true", help="Precompute all supported datasets/models")
    parser.add_argument("--dry_run", action="store_true", help="Print plan only, do not compute")
    parser.add_argument("--quick", action="store_true",
                       help="Quick mode: only essential configs")
    parser.add_argument("--device", default="auto", help="Device to use (auto/cpu/cuda:0/...)")
    parser.add_argument("--sampling_strategy", default="random", help="random|balanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--min_dist", type=float, default=0.1)
    parser.add_argument("--rotate_deg", type=float, default=0.0)
    parser.add_argument("--scale_x", type=float, default=1.0)
    parser.add_argument("--scale_y", type=float, default=1.0)
    
    args = parser.parse_args()
    
    if args.quick:
        args.datasets = ["cifar10"]
        args.models = ["resnet50", "vit"]
        args.sample_sizes = [500]
        args.algorithms = ["pca", "tsne", "umap"]
        args.only_features = False

    if args.all:
        args.datasets = ["cifar10", "fashion_mnist"]
        args.models = list(backend.Config.MODELS.keys())
        args.sample_sizes = list(backend.Config.SAMPLE_SIZES)
        args.algorithms = list(backend.Config.ALGORITHMS.keys())
        args.only_features = False
    
    print("Precomputation started")
    print(f"  Data dir: {backend.Config.DATA_DIR.resolve()}")
    print(f"  Model dir: {backend.Config.MODEL_DIR.resolve()}")
    print(f"  Disk cache dir: {backend.Config.DISK_CACHE_DIR.resolve()}")
    print(f"  Device: {args.device}")
    print(f"  Datasets: {args.datasets}")
    print(f"  Models: {args.models}")
    print(f"  Sample sizes: {args.sample_sizes}")
    print(f"  Algorithms: {args.algorithms}")
    print(f"  Only features: {args.only_features}")
    print(f"  Dry run: {args.dry_run}")

    plan_items = []
    for dataset_name in args.datasets:
        dataset_id = (dataset_name or "").strip().lower()
        for sample_size in args.sample_sizes:
            for model_name in args.models:
                model_id = backend.normalize_model(model_name)
                plan_items.append((dataset_id, int(sample_size), model_id))
    print(f"  Feature jobs: {len(plan_items)}")
    if not args.only_features:
        print(f"  Reduction jobs per feature: {len(args.algorithms)}")
        print(f"  Total reduction jobs: {len(plan_items) * len(args.algorithms)}")

    if args.dry_run:
        print("Dry run finished")
        return
    
    for dataset_name in args.datasets:
        dataset_id = (dataset_name or "").strip().lower()
        print(f"\nDataset: {dataset_id}")

        if dataset_id == "cifar10":
            dataset = backend.DatasetLoader.load_cifar10()
        elif dataset_id == "fashion_mnist":
            dataset = backend.DatasetLoader.load_fashion_mnist()
        else:
            raise ValueError(f"Unknown dataset: {dataset_id}")
        
        for sample_size in args.sample_sizes:
            print(f"\n  Sample size: {sample_size}")
            images, labels, indices = backend.DatasetLoader.sample_dataset(
                dataset,
                sample_size,
                seed=args.seed,
                sampling_strategy=args.sampling_strategy,
            )
            
            for model_name in args.models:
                model_id = backend.normalize_model(model_name)
                if args.device == "auto":
                    device = backend.pick_device(model_id)
                else:
                    device = args.device

                print(f"\n  Model: {model_id} ({device})")
                try:
                    extractor = backend.FeatureExtractor(model_id, device=device)
                except Exception as e:
                    print(f"  Skip model load failed: {model_id}: {e}")
                    continue
                
                batch_size = 64
                features_list = []
                for i in tqdm(range(0, len(images), batch_size), desc="  Extracting"):
                    batch = images[i:i + batch_size]
                    features_list.append(extractor.extract(batch))
                features = np.vstack(features_list)
                
                backend.cache.set(
                    {"features": features, "labels": labels, "indices": np.array(indices)},
                    type="features",
                    dataset=dataset_id,
                    model=model_id,
                    sample_size=sample_size,
                    sampling_strategy=args.sampling_strategy,
                    seed=args.seed,
                )
                
                if args.only_features:
                    torch.cuda.empty_cache()
                    continue

                # 计算并保存降维结果（写入与后端一致的 cache key）
                for algorithm in args.algorithms:
                    algo_id = backend.normalize_algorithm(algorithm)
                    if algo_id == "umap" and not backend.UMAP_AVAILABLE:
                        continue

                    print(f"  Reducing: {algo_id}")
                    reduced = backend.DimensionReducer.reduce(
                        features,
                        algo_id,
                        perplexity=args.perplexity,
                        learning_rate=args.learning_rate,
                        n_neighbors=args.n_neighbors,
                        min_dist=args.min_dist,
                        n_components=2,
                        seed=args.seed,
                        rotate_deg=args.rotate_deg,
                        scale_x=args.scale_x,
                        scale_y=args.scale_y,
                    )

                    points = [
                        {"id": int(i), "x": float(reduced[i, 0]), "y": float(reduced[i, 1]), "label": int(labels[i])}
                        for i in range(len(reduced))
                    ]

                    backend.cache.set(
                        {"points": points, "labels": labels.tolist()},
                        type="reduction",
                        dataset=dataset_id,
                        model=model_id,
                        algorithm=algo_id,
                        sample_size=sample_size,
                        sampling_strategy=args.sampling_strategy,
                        seed=args.seed,
                        perplexity=args.perplexity,
                        learning_rate=args.learning_rate,
                        n_neighbors=args.n_neighbors,
                        min_dist=args.min_dist,
                        rotate_deg=args.rotate_deg,
                        scale_x=args.scale_x,
                        scale_y=args.scale_y,
                        n_components=2,
                        )
                
                torch.cuda.empty_cache()
    
    print("\nPrecomputation completed")
    print(f"  Disk cache dir: {backend.Config.DISK_CACHE_DIR.resolve()}")

if __name__ == "__main__":
    main()

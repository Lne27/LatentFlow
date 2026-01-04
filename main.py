"""
FeatureScope - 深度学习特征空间可视化系统
后端API实现

技术栈: FastAPI + PyTorch + scikit-learn
"""

import os
import io
import json
import hashlib
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime
import threading

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors

# 尝试导入umap，如果没有则跳过
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available, will use alternative")

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import redis
from functools import lru_cache
import asyncio

# ==================== 配置 ====================

class Config:
    # 数据目录
    DATA_DIR = Path("./data")
    CACHE_DIR = Path("./cache")
    UPLOAD_DIR = Path("./uploads")
    MODEL_DIR = Path("./models")

    TORCH_HOME_DIR = MODEL_DIR / "torch"
    HF_HOME_DIR = MODEL_DIR / "huggingface"
    MODELSCOPE_DIR = MODEL_DIR / "modelscope"

    DISK_CACHE_DIR = CACHE_DIR / "disk"
    DISK_CACHE_ENABLED = os.getenv("LATENTFLOW_DISK_CACHE", "1").strip() not in ["0", "false", "False"]
    DISK_CACHE_MAX_ITEMS = 100
    
    # 模型配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
    DEVICES = [f"cuda:{i}" for i in range(NUM_GPUS)] if NUM_GPUS > 0 else ["cpu"]
    MODEL_DEVICE_MAP = {
        "resnet50": 0,
        "vit": 1,
        "clip": 2,
        "dinov2": 3,
    }
    
    # 缓存配置
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
    CACHE_TTL = 3600 * 24  # 24小时
    
    # 采样配置
    SAMPLE_SIZES = [100, 500, 1000, 2000, 5000, 10000]
    DEFAULT_SAMPLE_SIZE = 500
    
    # 支持的数据集
    DATASETS = ["cifar10", "fashion_mnist", "imagenet_subset"]
    
    # 支持的模型
    MODELS = {
        "resnet50": {"dim": 2048, "type": "CNN"},
        "vit": {"dim": 768, "type": "Transformer"},
        "clip": {"dim": 512, "type": "Multimodal"},
        "dinov2": {"dim": 768, "type": "Self-supervised"},
    }
    
    # 降维算法
    ALGORITHMS = {
        "pca": {"fast": True},
        "tsne": {"fast": False},
        "umap": {"fast": True},
        "isomap": {"fast": False},
    }

# 创建目录
for d in [Config.DATA_DIR, Config.CACHE_DIR, Config.UPLOAD_DIR, Config.MODEL_DIR, Config.TORCH_HOME_DIR, Config.HF_HOME_DIR, Config.MODELSCOPE_DIR, Config.DISK_CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TORCH_HOME", str(Config.TORCH_HOME_DIR.resolve()))
os.environ.setdefault("HF_HOME", str(Config.HF_HOME_DIR.resolve()))
os.environ.setdefault("TRANSFORMERS_CACHE", str((Config.HF_HOME_DIR / "transformers").resolve()))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str((Config.HF_HOME_DIR / "hub").resolve()))

# ==================== 数据模型 ====================

class DatasetRequest(BaseModel):
    dataset: str = "cifar10"
    sample_size: int = 500

class FeatureRequest(BaseModel):
    dataset: str = "cifar10"
    model: str = "resnet50"
    sample_size: int = 500
    sampling_strategy: str = "random"  # random | balanced
    seed: int = 123

class DimensionReductionRequest(BaseModel):
    dataset: str = "cifar10"
    model: str = "resnet50"
    algorithm: str = "tsne"
    sample_size: int = 500
    sampling_strategy: str = "random"  # random | balanced
    seed: int = 123
    # 算法参数
    perplexity: int = 30  # t-SNE
    learning_rate: Optional[float] = None  # t-SNE
    n_neighbors: int = 15  # UMAP
    min_dist: float = 0.1  # UMAP
    rotate_deg: float = 0.0  # PCA
    scale_x: float = 1.0  # PCA
    scale_y: float = 1.0  # PCA
    n_components: int = 2

class ClusterRequest(BaseModel):
    dataset: str = "cifar10"
    model: str = "resnet50"
    reduction_algorithm: str = "tsne"
    sample_size: int = 500
    sampling_strategy: str = "random"
    seed: int = 123
    perplexity: int = 30
    learning_rate: Optional[float] = None
    n_neighbors: int = 15
    min_dist: float = 0.1
    rotate_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    algorithm: str = "kmeans"
    n_clusters: int = 10
    max_iter: int = 300
    # DBSCAN参数
    eps: float = 0.5
    min_samples: int = 5

class CompareRequest(BaseModel):
    dataset: str = "cifar10"
    sample_size: int = 500
    sampling_strategy: str = "random"
    seed: int = 123
    # 模型对比模式
    models: List[str] = ["resnet50", "vit"]
    algorithm: str = "tsne"
    # 或算法对比模式
    model: str = "resnet50"
    algorithms: List[str] = ["tsne", "umap"]
    # 模式选择
    mode: str = "model"  # model | algo | algorithm
    # 算法参数
    perplexity: int = 30
    learning_rate: Optional[float] = None
    n_neighbors: int = 15
    min_dist: float = 0.1
    rotate_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0

class UploadImageRequest(BaseModel):
    dataset: str = "cifar10"
    model: str = "resnet50"

class VisualizationResponse(BaseModel):
    points: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    computation_time: float

# ==================== 特征提取器 ====================

class FeatureExtractor:
    """特征提取器，支持多种预训练模型"""
    
    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.transform = None
        self.input_size = 224
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self._load_model()
    
    def _download_from_modelscope(self, model_id: str) -> Optional[str]:
        try:
            from modelscope import snapshot_download
        except Exception:
            return None
        try:
            cache_dir = str((Config.MODELSCOPE_DIR).resolve())
            return snapshot_download(model_id, cache_dir=cache_dir)
        except Exception:
            return None

    def _try_load_torchvision_weights(self, model: nn.Module, folder: str) -> bool:
        try:
            p = Path(folder)
            if not p.exists():
                return False
            candidates = []
            for pat in ["*.pth", "*.pt", "*.bin", "*.ckpt"]:
                candidates.extend(sorted(p.rglob(pat)))
            if not candidates:
                return False
            weight_path = str(candidates[0])
            state = torch.load(weight_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
                state = state["state_dict"]
            if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            if not isinstance(state, dict):
                return False
            cleaned = {}
            for k, v in state.items():
                nk = k
                if nk.startswith("module."):
                    nk = nk[len("module.") :]
                cleaned[nk] = v
            model.load_state_dict(cleaned, strict=False)
            return True
        except Exception:
            return False

    def _load_model(self):
        """加载预训练模型"""
        if self.model_name == "resnet50":
            self.model = torchvision.models.resnet50(pretrained=False)
            # 移除最后的分类层，保留特征
            self.model = nn.Sequential(*list(self.model.children())[:-1])
            modelscope_id = os.getenv("LATENTFLOW_MODELSCOPE_RESNET50_ID", "")
            loaded = False
            if modelscope_id:
                path = self._download_from_modelscope(modelscope_id)
                if path:
                    loaded = self._try_load_torchvision_weights(self.model, path)
            if not loaded:
                weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
                base = torchvision.models.resnet50(weights=weights)
                base = nn.Sequential(*list(base.children())[:-1])
                self.model.load_state_dict(base.state_dict(), strict=True)
            self.transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
            ])
            
        elif self.model_name == "vit":
            # 使用torchvision的ViT
            self.model = torchvision.models.vit_b_16(weights=None)
            # 修改为只输出特征
            self.model.heads = nn.Identity()
            modelscope_id = os.getenv("LATENTFLOW_MODELSCOPE_VIT_ID", "")
            loaded = False
            if modelscope_id:
                path = self._download_from_modelscope(modelscope_id)
                if path:
                    loaded = self._try_load_torchvision_weights(self.model, path)
            if not loaded:
                weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
                base = torchvision.models.vit_b_16(weights=weights)
                base.heads = nn.Identity()
                self.model.load_state_dict(base.state_dict(), strict=True)
            self.transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
            ])
            
        elif self.model_name == "clip":
            self.mean = [0.48145466, 0.4578275, 0.40821073]
            self.std = [0.26862954, 0.26130258, 0.27577711]
            modelscope_id = os.getenv("LATENTFLOW_MODELSCOPE_CLIP_ID", "")
            hf_id = os.getenv("LATENTFLOW_HF_CLIP_ID", "openai/clip-vit-base-patch32")
            path = self._download_from_modelscope(modelscope_id) if modelscope_id else None
            pretrained = path or hf_id
            from transformers import CLIPModel
            torch_dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
            self.model = CLIPModel.from_pretrained(
                pretrained,
                torch_dtype=torch_dtype,
                cache_dir=str((Config.HF_HOME_DIR / "transformers").resolve()),
                use_safetensors=True,
            )
            self.transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
            ])
            
        elif self.model_name == "dinov2":
            modelscope_id = os.getenv("LATENTFLOW_MODELSCOPE_DINOV2_ID", "")
            hf_id = os.getenv("LATENTFLOW_HF_DINOV2_ID", "facebook/dinov2-base")
            path = self._download_from_modelscope(modelscope_id) if modelscope_id else None
            pretrained = path or hf_id
            from transformers import AutoModel
            torch_dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
            self.model = AutoModel.from_pretrained(
                pretrained,
                torch_dtype=torch_dtype,
                cache_dir=str((Config.HF_HOME_DIR / "transformers").resolve()),
                use_safetensors=True,
            )
            self.transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
            ])
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> np.ndarray:
        """提取特征（自动预处理：resize + normalize）"""
        images = images.to(self.device, non_blocking=True)
        if images.dtype != torch.float32:
            images = images.float()
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)
        if images.size(-1) != self.input_size or images.size(-2) != self.input_size:
            images = F.interpolate(images, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        mean = torch.tensor(self.mean, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        images = (images - mean) / std

        try:
            target_dtype = next(self.model.parameters()).dtype
            if images.dtype != target_dtype:
                images = images.to(dtype=target_dtype)
        except Exception:
            pass

        if self.model_name == "clip":
            features = self.model.get_image_features(pixel_values=images)
        elif self.model_name == "dinov2":
            outputs = self.model(pixel_values=images)
            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                last = getattr(outputs, "last_hidden_state", None)
                if last is None:
                    raise RuntimeError("DINOv2 output missing last_hidden_state")
                features = last[:, 0, :]
            else:
                features = pooled
        else:
            features = self.model(images)
        
        # 展平特征
        features = features.view(features.size(0), -1)
        
        return features.cpu().numpy()
    
    def extract_from_pil(self, images: List[Image.Image]) -> np.ndarray:
        """从PIL图像提取特征"""
        tensors = torch.stack([self.transform(img.convert('RGB')) for img in images])
        return self.extract(tensors)

# ==================== 数据加载器 ====================

class DatasetLoader:
    """数据集加载器"""
    
    @staticmethod
    def load_cifar10(train: bool = False) -> tuple:
        """加载CIFAR-10数据集"""
        transform = transforms.ToTensor()
        dataset = torchvision.datasets.CIFAR10(
            root=Config.DATA_DIR,
            train=train,
            download=True,
            transform=transform
        )
        return dataset
    
    @staticmethod
    def load_fashion_mnist(train: bool = False) -> tuple:
        """加载Fashion-MNIST数据集"""
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),  # 转为3通道
            transforms.ToTensor()
        ])
        dataset = torchvision.datasets.FashionMNIST(
            root=Config.DATA_DIR,
            train=train,
            download=True,
            transform=transform
        )
        return dataset
    
    @staticmethod
    def sample_dataset(dataset, sample_size: int, seed: int = 42, sampling_strategy: str = "random") -> tuple:
        """从数据集中采样"""
        rng = np.random.RandomState(seed)
        total = len(dataset)
        size = min(sample_size, total)

        strategy = (sampling_strategy or "random").lower()
        targets = getattr(dataset, "targets", None)

        if strategy == "balanced" and targets is not None:
            y = np.array(list(targets))
            classes = np.unique(y)
            per_cls = max(1, size // max(1, len(classes)))
            picked = []
            for c in classes:
                idxs = np.flatnonzero(y == c)
                if idxs.size == 0:
                    continue
                take = min(per_cls, idxs.size)
                picked.append(rng.choice(idxs, take, replace=False))
            if picked:
                indices = np.concatenate(picked)
                if indices.size < size:
                    rest = np.setdiff1d(np.arange(total), indices, assume_unique=False)
                    fill = rng.choice(rest, min(size - indices.size, rest.size), replace=False) if rest.size else np.array([], dtype=int)
                    indices = np.concatenate([indices, fill])
                if indices.size > size:
                    indices = rng.choice(indices, size, replace=False)
                rng.shuffle(indices)
            else:
                indices = rng.choice(total, size, replace=False)
        else:
            indices = rng.choice(total, size, replace=False)
        
        images = []
        labels = []
        for idx in indices:
            img, label = dataset[idx]
            images.append(img)
            labels.append(label)
        
        return torch.stack(images), np.array(labels), indices

# ==================== 降维算法 ====================

class DimensionReducer:
    """降维算法封装"""
    
    @staticmethod
    def reduce(features: np.ndarray, algorithm: str, **params) -> np.ndarray:
        """执行降维"""
        n_components = params.get('n_components', 2)
        seed = int(params.get('seed', 42))
        
        if algorithm == "pca":
            reducer = PCA(n_components=n_components)
            reduced = reducer.fit_transform(features)
            rotate_deg = float(params.get("rotate_deg", 0.0))
            scale_x = float(params.get("scale_x", 1.0))
            scale_y = float(params.get("scale_y", 1.0))
            if n_components >= 2 and (rotate_deg != 0.0 or scale_x != 1.0 or scale_y != 1.0):
                a = rotate_deg * (np.pi / 180.0)
                ca, sa = np.cos(a), np.sin(a)
                x = reduced[:, 0]
                y = reduced[:, 1]
                nx = x * ca - y * sa
                ny = x * sa + y * ca
                reduced[:, 0] = nx * scale_x
                reduced[:, 1] = ny * scale_y
            return reduced
        
        elif algorithm == "tsne":
            perplexity = min(params.get('perplexity', 30), len(features) - 1)
            lr = params.get("learning_rate", None)
            learning_rate = 'auto' if lr is None else float(lr)
            reducer = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                random_state=seed,
                n_iter=1000,
                learning_rate=learning_rate,
                init='pca'
            )
            return reducer.fit_transform(features)
        
        elif algorithm == "umap":
            if UMAP_AVAILABLE:
                n_neighbors = min(params.get('n_neighbors', 15), len(features) - 1)
                min_dist = float(params.get("min_dist", 0.1))
                reducer = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    random_state=seed
                )
                return reducer.fit_transform(features)
            else:
                # 降级为PCA
                reducer = PCA(n_components=n_components)
                return reducer.fit_transform(features)
        
        elif algorithm == "isomap":
            n_neighbors = min(params.get('n_neighbors', 15), len(features) - 1)
            reducer = Isomap(
                n_components=n_components,
                n_neighbors=n_neighbors
            )
            return reducer.fit_transform(features)
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

# ==================== 聚类算法 ====================

class Clusterer:
    """聚类算法封装"""
    
    @staticmethod
    def cluster(features: np.ndarray, algorithm: str, **params) -> np.ndarray:
        """执行聚类"""
        if algorithm == "kmeans":
            n_clusters = params.get('n_clusters', 10)
            max_iter = int(params.get("max_iter", 300))
            seed = int(params.get("seed", 42))
            clusterer = KMeans(n_clusters=n_clusters, random_state=seed, max_iter=max_iter, n_init="auto")
            return clusterer.fit_predict(features)
        
        elif algorithm == "dbscan":
            eps = params.get('eps', 0.5)
            min_samples = params.get('min_samples', 5)
            clusterer = DBSCAN(eps=eps, min_samples=min_samples)
            return clusterer.fit_predict(features)
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

# ==================== 缓存管理 ====================

class CacheManager:
    """缓存管理器"""
    
    def __init__(self):
        self.memory_cache = {}
        self.redis_client = None
        self._disk_lock = threading.Lock()
        self._disk_index: Dict[str, int] = {}
        self._disk_seq = 0
        try:
            self.redis_client = redis.Redis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                decode_responses=False
            )
            self.redis_client.ping()
        except:
            print("Redis not available, using memory cache only")
            self.redis_client = None

        if Config.DISK_CACHE_ENABLED:
            try:
                with self._disk_lock:
                    self._load_disk_index()
                    self._bootstrap_disk_index_if_needed()
                    self._enforce_disk_cache_limit()
            except Exception:
                pass
    
    def _make_key(self, **kwargs) -> str:
        """生成缓存键"""
        key_str = json.dumps(kwargs, sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, **kwargs) -> Optional[Any]:
        """获取缓存"""
        key = self._make_key(**kwargs)
        
        # 先检查内存缓存
        if key in self.memory_cache:
            return self.memory_cache[key]
        
        # 再检查Redis
        if self.redis_client:
            try:
                data = self.redis_client.get(key)
                if data:
                    result = pickle.loads(data)
                    self.memory_cache[key] = result
                    return result
            except:
                pass

        if Config.DISK_CACHE_ENABLED:
            try:
                fp = Config.DISK_CACHE_DIR / f"{key}.pkl"
                if fp.exists():
                    with open(fp, "rb") as f:
                        result = pickle.load(f)
                    self.memory_cache[key] = result
                    return result
            except:
                pass
        
        return None

    def _disk_index_path(self) -> Path:
        return Config.DISK_CACHE_DIR / "index.json"

    def _load_disk_index(self) -> None:
        fp = self._disk_index_path()
        idx: Dict[str, int] = {}
        if fp.exists():
            try:
                idx = json.loads(fp.read_text(encoding="utf-8")) or {}
            except Exception:
                idx = {}

        cleaned: Dict[str, int] = {}
        for k, v in (idx or {}).items():
            try:
                vv = int(v)
            except Exception:
                continue
            if (Config.DISK_CACHE_DIR / f"{k}.pkl").exists():
                cleaned[str(k)] = vv

        self._disk_index = cleaned
        self._disk_seq = (max(cleaned.values()) + 1) if cleaned else 0

    def _save_disk_index(self) -> None:
        fp = self._disk_index_path()
        tmp = fp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._disk_index, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, fp)

    def _bootstrap_disk_index_if_needed(self) -> None:
        fp = self._disk_index_path()
        if fp.exists() or self._disk_index:
            return
        entries = []
        for p in Config.DISK_CACHE_DIR.glob("*.pkl"):
            if not p.is_file():
                continue
            key = p.stem
            try:
                st = p.stat()
                entries.append((int(getattr(st, "st_mtime_ns", st.st_mtime * 1e9)), str(key)))
            except Exception:
                entries.append((0, str(key)))
        entries.sort(key=lambda x: (x[0], x[1]))
        self._disk_index = {k: i for i, (_, k) in enumerate(entries)}
        self._disk_seq = len(self._disk_index)
        try:
            self._save_disk_index()
        except Exception:
            pass

    def _enforce_disk_cache_limit(self) -> None:
        max_items = int(getattr(Config, "DISK_CACHE_MAX_ITEMS", 100) or 100)
        if max_items <= 0:
            return
        if len(self._disk_index) <= max_items:
            return

        keep = dict(sorted(self._disk_index.items(), key=lambda kv: kv[1])[-max_items:])
        drop_keys = [k for k in self._disk_index.keys() if k not in keep]

        for k in drop_keys:
            try:
                (Config.DISK_CACHE_DIR / f"{k}.pkl").unlink()
            except Exception:
                pass

        self._disk_index = keep
        try:
            self._save_disk_index()
        except Exception:
            pass

    def set(self, data: Any, **kwargs):
        """设置缓存"""
        key = self._make_key(**kwargs)
        
        # 内存缓存
        self.memory_cache[key] = data
        
        # Redis缓存
        if self.redis_client:
            try:
                self.redis_client.setex(
                    key,
                    Config.CACHE_TTL,
                    pickle.dumps(data)
                )
            except:
                pass

        if Config.DISK_CACHE_ENABLED:
            try:
                with self._disk_lock:
                    fp = Config.DISK_CACHE_DIR / f"{key}.pkl"
                    tmp = fp.with_suffix(".pkl.tmp")
                    with open(tmp, "wb") as f:
                        pickle.dump(data, f)
                    os.replace(tmp, fp)
                    self._disk_index[str(key)] = int(self._disk_seq)
                    self._disk_seq += 1
                    try:
                        self._save_disk_index()
                    except Exception:
                        pass
                    self._enforce_disk_cache_limit()
            except:
                pass

# ==================== FastAPI应用 ====================

app = FastAPI(
    title="FeatureScope API",
    description="深度学习特征空间可视化系统后端API",
    version="1.0.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局对象
cache = CacheManager()
extractors: Dict[str, FeatureExtractor] = {}
_active_compute_lock = threading.Lock()
_active_compute = 0


def _compute_enter() -> None:
    global _active_compute
    with _active_compute_lock:
        _active_compute += 1


def _compute_exit() -> None:
    global _active_compute
    with _active_compute_lock:
        _active_compute = max(0, _active_compute - 1)


def _compute_active() -> int:
    with _active_compute_lock:
        return int(_active_compute)


async def _run_compute(fn, *args, **kwargs):
    _compute_enter()
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    finally:
        _compute_exit()

def pick_device(model_name: str) -> str:
    if Config.NUM_GPUS <= 0:
        return "cpu"
    idx = Config.MODEL_DEVICE_MAP.get(model_name, None)
    if idx is None:
        idx = (abs(hash(model_name)) % Config.NUM_GPUS)
    idx = int(idx) % Config.NUM_GPUS
    return f"cuda:{idx}"

def get_extractor(model_name: str) -> FeatureExtractor:
    device = pick_device(model_name)
    key = f"{model_name}@{device}"
    if key not in extractors:
        extractors[key] = FeatureExtractor(model_name, device)
    return extractors[key]

def normalize_model(model: str) -> str:
    m = (model or "").strip().lower()
    if m in ["resnet-50", "resnet_50", "resnet50", "resnet"]:
        return "resnet50"
    if m in ["vit-b/16", "vit_b_16", "vit", "vitb16"]:
        return "vit"
    if m in ["clip-vit", "clip_vit", "clip"]:
        return "clip"
    if m in ["dinov2", "dino", "dino_v2", "dino-v2"]:
        return "dinov2"
    return m

def normalize_algorithm(algorithm: str) -> str:
    a = (algorithm or "").strip().lower().replace("-", "").replace("_", "")
    if a in ["tsne", "tsne"]:
        return "tsne"
    if a in ["umap"]:
        return "umap"
    if a in ["pca"]:
        return "pca"
    if a in ["isomap"]:
        return "isomap"
    return (algorithm or "").strip().lower()

def normalize_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m in ["algo", "algorithm", "algorithms"]:
        return "algo"
    return "model"


def _get_features_np(
    dataset_id: str,
    model_id: str,
    sample_size: int,
    sampling_strategy: str,
    seed: int,
):
    cached = cache.get(
        type="features",
        dataset=dataset_id,
        model=model_id,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        seed=seed,
    )
    if cached is not None:
        features = cached["features"]
        labels = cached["labels"]
        indices = cached.get("indices", [])
        return features, labels, indices, True

    if dataset_id == "cifar10":
        dataset = DatasetLoader.load_cifar10()
    elif dataset_id == "fashion_mnist":
        dataset = DatasetLoader.load_fashion_mnist()
    else:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset_id}")

    images, labels, indices = DatasetLoader.sample_dataset(
        dataset,
        sample_size,
        seed=seed,
        sampling_strategy=sampling_strategy,
    )

    extractor = get_extractor(model_id)
    batch_size = 64
    features_list = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        features_list.append(extractor.extract(batch))
    features = np.vstack(features_list)

    cache.set(
        {"features": features, "labels": labels, "indices": np.array(indices)},
        type="features",
        dataset=dataset_id,
        model=model_id,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        seed=seed,
    )
    return features, labels, indices, False


def extract_features_sync(req: FeatureRequest):
    import time

    start_time = time.time()
    dataset_id = (req.dataset or "").strip().lower()
    model_id = normalize_model(req.model)

    features, labels, indices, from_cache = _get_features_np(
        dataset_id=dataset_id,
        model_id=model_id,
        sample_size=req.sample_size,
        sampling_strategy=req.sampling_strategy,
        seed=req.seed,
    )

    if from_cache:
        return {
            "features": features.tolist(),
            "labels": labels.tolist(),
            "indices": indices.tolist() if isinstance(indices, np.ndarray) else [int(x) for x in (indices or [])],
            "computation_time": 0,
            "from_cache": True,
        }

    computation_time = time.time() - start_time
    return {
        "features": features.tolist(),
        "labels": labels.tolist(),
        "indices": [int(x) for x in indices],
        "feature_dim": int(features.shape[1]),
        "computation_time": computation_time,
        "from_cache": False,
    }


def reduce_dimensions_sync(req: DimensionReductionRequest):
    import time

    start_time = time.time()
    dataset_id = (req.dataset or "").strip().lower()
    model_id = normalize_model(req.model)
    algo_id = normalize_algorithm(req.algorithm)

    cache_key = {
        "type": "reduction",
        "dataset": dataset_id,
        "model": model_id,
        "algorithm": algo_id,
        "sample_size": req.sample_size,
        "sampling_strategy": req.sampling_strategy,
        "seed": req.seed,
        "perplexity": req.perplexity,
        "learning_rate": req.learning_rate,
        "n_neighbors": req.n_neighbors,
        "min_dist": req.min_dist,
        "rotate_deg": req.rotate_deg,
        "scale_x": req.scale_x,
        "scale_y": req.scale_y,
        "n_components": req.n_components,
    }

    cached = cache.get(**cache_key)
    if cached is not None:
        points = cached.get("points", [])
        if points and isinstance(points, list) and isinstance(points[0], dict) and "dataset_index" not in points[0]:
            feature_cached = cache.get(
                type="features",
                dataset=dataset_id,
                model=model_id,
                sample_size=req.sample_size,
                sampling_strategy=req.sampling_strategy,
                seed=req.seed,
            )
            indices = feature_cached.get("indices", None) if isinstance(feature_cached, dict) else None
            if indices is not None:
                try:
                    idx_list = indices.tolist() if isinstance(indices, np.ndarray) else list(indices)
                    enriched = []
                    for i, p in enumerate(points):
                        np0 = dict(p)
                        if i < len(idx_list):
                            np0["dataset_index"] = int(idx_list[i])
                        enriched.append(np0)
                    points = enriched
                    cache.set({"points": points, "labels": cached.get("labels", [])}, **cache_key)
                except Exception:
                    pass
        return {"points": points, "labels": cached.get("labels", []), "computation_time": 0, "from_cache": True}

    features, labels, indices, _ = _get_features_np(
        dataset_id=dataset_id,
        model_id=model_id,
        sample_size=req.sample_size,
        sampling_strategy=req.sampling_strategy,
        seed=req.seed,
    )

    reduced = DimensionReducer.reduce(
        features,
        algo_id,
        perplexity=req.perplexity,
        learning_rate=req.learning_rate,
        n_neighbors=req.n_neighbors,
        min_dist=req.min_dist,
        n_components=req.n_components,
        seed=req.seed,
        rotate_deg=req.rotate_deg,
        scale_x=req.scale_x,
        scale_y=req.scale_y,
    )

    idx_list = indices.tolist() if isinstance(indices, np.ndarray) else list(indices)
    points = []
    for i in range(len(reduced)):
        p = {"id": int(i), "x": float(reduced[i, 0]), "y": float(reduced[i, 1]), "label": int(labels[i])}
        if i < len(idx_list):
            p["dataset_index"] = int(idx_list[i])
        points.append(p)

    cache.set({"points": points, "labels": labels.tolist()}, **cache_key)
    computation_time = time.time() - start_time
    return {
        "points": points,
        "labels": labels.tolist(),
        "algorithm": algo_id,
        "computation_time": computation_time,
        "from_cache": False,
    }

# ==================== API端点 ====================

FRONTEND_INDEX = Path(__file__).resolve().parent / "index.html"

@app.get("/", include_in_schema=False)
async def frontend_index():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {
        "name": "FeatureScope API",
        "version": "1.0.0",
        "device": Config.DEVICE,
        "gpus": Config.NUM_GPUS,
        "hint": "Place index.html next to main.py to serve the UI at /",
    }

@app.get("/api")
async def api_root():
    return {
        "name": "FeatureScope API",
        "version": "1.0.0",
        "device": Config.DEVICE,
        "gpus": Config.NUM_GPUS
    }

@app.get("/api/config")
async def get_config():
    """获取系统配置"""
    return {
        "datasets": Config.DATASETS,
        "models": Config.MODELS,
        "algorithms": Config.ALGORITHMS,
        "sample_sizes": Config.SAMPLE_SIZES,
        "device": Config.DEVICE,
        "gpus": Config.NUM_GPUS
    }

@app.get("/api/busy")
async def busy_status():
    return {"active": _compute_active()}

@app.get("/api/datasets")
async def list_datasets():
    """列出可用数据集"""
    return {
        "datasets": [
            {
                "id": "cifar10",
                "name": "CIFAR-10",
                "description": "10类自然图像，32x32像素",
                "classes": 10,
                "samples": 10000,
                "labels": ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
            },
            {
                "id": "fashion_mnist",
                "name": "Fashion-MNIST",
                "description": "10类服装图像，28x28像素",
                "classes": 10,
                "samples": 10000,
                "labels": ["T恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
            }
        ]
    }

@app.get("/api/models")
async def list_models():
    """列出可用模型"""
    return {
        "models": [
            {
                "id": "resnet50",
                "name": "ResNet-50",
                "type": "CNN",
                "params": "25.6M",
                "feature_dim": 2048,
                "description": "经典残差网络，ImageNet预训练"
            },
            {
                "id": "vit",
                "name": "ViT-B/16",
                "type": "Transformer",
                "params": "86M",
                "feature_dim": 768,
                "description": "Vision Transformer，注意力机制"
            },
            {
                "id": "clip",
                "name": "CLIP-ViT",
                "type": "Multimodal",
                "params": "151M",
                "feature_dim": 512,
                "description": "多模态模型，图文对齐"
            },
            {
                "id": "dinov2",
                "name": "DINOv2",
                "type": "Self-supervised",
                "params": "86M",
                "feature_dim": 768,
                "description": "自监督学习，无需标签"
            }
        ]
    }


@app.get("/api/sample/image", include_in_schema=False)
async def get_sample_image(
    dataset: str = Query("cifar10"),
    index: int = Query(..., ge=0),
    train: bool = Query(False),
):
    dataset_id = (dataset or "").strip().lower()
    if dataset_id == "cifar10":
        ds = torchvision.datasets.CIFAR10(root=Config.DATA_DIR, train=train, download=True, transform=None)
    elif dataset_id == "fashion_mnist":
        ds = torchvision.datasets.FashionMNIST(root=Config.DATA_DIR, train=train, download=True, transform=None)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset_id}")

    if index < 0 or index >= len(ds):
        raise HTTPException(status_code=400, detail="index out of range")

    img, _ = ds[index]
    if isinstance(img, torch.Tensor):
        img = transforms.ToPILImage()(img)
    img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")

@app.post("/api/features/extract")
async def extract_features(request: FeatureRequest):
    def _get_features_np(
        dataset_id: str,
        model_id: str,
        sample_size: int,
        sampling_strategy: str,
        seed: int,
    ):
        cached = cache.get(
            type="features",
            dataset=dataset_id,
            model=model_id,
            sample_size=sample_size,
            sampling_strategy=sampling_strategy,
            seed=seed,
        )
        if cached is not None:
            features = cached["features"]
            labels = cached["labels"]
            indices = cached.get("indices", [])
            return features, labels, indices, True

        if dataset_id == "cifar10":
            dataset = DatasetLoader.load_cifar10()
        elif dataset_id == "fashion_mnist":
            dataset = DatasetLoader.load_fashion_mnist()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset_id}")

        images, labels, indices = DatasetLoader.sample_dataset(
            dataset,
            sample_size,
            seed=seed,
            sampling_strategy=sampling_strategy,
        )

        extractor = get_extractor(model_id)
        batch_size = 64
        features_list = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            features_list.append(extractor.extract(batch))
        features = np.vstack(features_list)

        cache.set(
            {"features": features, "labels": labels, "indices": np.array(indices)},
            type="features",
            dataset=dataset_id,
            model=model_id,
            sample_size=sample_size,
            sampling_strategy=sampling_strategy,
            seed=seed,
        )
        return features, labels, indices, False

    def extract_features_sync(req: FeatureRequest):
        import time

        start_time = time.time()
        dataset_id = (req.dataset or "").strip().lower()
        model_id = normalize_model(req.model)

        features, labels, indices, from_cache = _get_features_np(
            dataset_id=dataset_id,
            model_id=model_id,
            sample_size=req.sample_size,
            sampling_strategy=req.sampling_strategy,
            seed=req.seed,
        )

        if from_cache:
            return {
                "features": features.tolist(),
                "labels": labels.tolist(),
                "indices": indices.tolist() if isinstance(indices, np.ndarray) else [int(x) for x in (indices or [])],
                "computation_time": 0,
                "from_cache": True,
            }

        computation_time = time.time() - start_time
        return {
            "features": features.tolist(),
            "labels": labels.tolist(),
            "indices": [int(x) for x in indices],
            "feature_dim": int(features.shape[1]),
            "computation_time": computation_time,
            "from_cache": False,
        }

    return await _run_compute(extract_features_sync, request)

@app.post("/api/reduce")
async def reduce_dimensions(request: DimensionReductionRequest):
    def _get_features_np(
        dataset_id: str,
        model_id: str,
        sample_size: int,
        sampling_strategy: str,
        seed: int,
    ):
        cached = cache.get(
            type="features",
            dataset=dataset_id,
            model=model_id,
            sample_size=sample_size,
            sampling_strategy=sampling_strategy,
            seed=seed,
        )
        if cached is not None:
            return cached["features"], cached["labels"]

        feature_req = FeatureRequest(
            dataset=dataset_id,
            model=model_id,
            sample_size=sample_size,
            sampling_strategy=sampling_strategy,
            seed=seed,
        )
        res = extract_features_sync(feature_req)
        return np.array(res["features"]), np.array(res["labels"])

    def extract_features_sync(req: FeatureRequest):
        dataset_id = (req.dataset or "").strip().lower()
        model_id = normalize_model(req.model)

        cached = cache.get(
            type="features",
            dataset=dataset_id,
            model=model_id,
            sample_size=req.sample_size,
            sampling_strategy=req.sampling_strategy,
            seed=req.seed,
        )
        if cached is not None:
            return {
                "features": cached["features"].tolist(),
                "labels": cached["labels"].tolist(),
                "from_cache": True,
            }

        if dataset_id == "cifar10":
            dataset = DatasetLoader.load_cifar10()
        elif dataset_id == "fashion_mnist":
            dataset = DatasetLoader.load_fashion_mnist()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset_id}")

        images, labels, indices = DatasetLoader.sample_dataset(
            dataset,
            req.sample_size,
            seed=req.seed,
            sampling_strategy=req.sampling_strategy,
        )

        extractor = get_extractor(model_id)
        batch_size = 64
        features_list = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            features_list.append(extractor.extract(batch))
        features = np.vstack(features_list)
        cache.set(
            {"features": features, "labels": labels, "indices": np.array(indices)},
            type="features",
            dataset=dataset_id,
            model=model_id,
            sample_size=req.sample_size,
            sampling_strategy=req.sampling_strategy,
            seed=req.seed,
        )
        return {"features": features.tolist(), "labels": labels.tolist(), "from_cache": False}

    def reduce_dimensions_sync(req: DimensionReductionRequest):
        import time

        start_time = time.time()
        dataset_id = (req.dataset or "").strip().lower()
        model_id = normalize_model(req.model)
        algo_id = normalize_algorithm(req.algorithm)

        cache_key = {
            "type": "reduction",
            "dataset": dataset_id,
            "model": model_id,
            "algorithm": algo_id,
            "sample_size": req.sample_size,
            "sampling_strategy": req.sampling_strategy,
            "seed": req.seed,
            "perplexity": req.perplexity,
            "learning_rate": req.learning_rate,
            "n_neighbors": req.n_neighbors,
            "min_dist": req.min_dist,
            "rotate_deg": req.rotate_deg,
            "scale_x": req.scale_x,
            "scale_y": req.scale_y,
            "n_components": req.n_components,
        }

        cached = cache.get(**cache_key)
        if cached is not None:
            return {"points": cached["points"], "labels": cached["labels"], "computation_time": 0, "from_cache": True}

        features, labels = _get_features_np(
            dataset_id=dataset_id,
            model_id=model_id,
            sample_size=req.sample_size,
            sampling_strategy=req.sampling_strategy,
            seed=req.seed,
        )

        reduced = DimensionReducer.reduce(
            features,
            algo_id,
            perplexity=req.perplexity,
            learning_rate=req.learning_rate,
            n_neighbors=req.n_neighbors,
            min_dist=req.min_dist,
            n_components=req.n_components,
            seed=req.seed,
            rotate_deg=req.rotate_deg,
            scale_x=req.scale_x,
            scale_y=req.scale_y,
        )

        points = [
            {"id": int(i), "x": float(reduced[i, 0]), "y": float(reduced[i, 1]), "label": int(labels[i])}
            for i in range(len(reduced))
        ]

        cache.set({"points": points, "labels": labels.tolist()}, **cache_key)
        computation_time = time.time() - start_time
        return {
            "points": points,
            "labels": labels.tolist(),
            "algorithm": algo_id,
            "computation_time": computation_time,
            "from_cache": False,
        }

    return await _run_compute(reduce_dimensions_sync, request)

@app.post("/api/compare")
async def compare_visualizations(request: CompareRequest):
    def compare_sync(req: CompareRequest):
        import time

        start_time = time.time()
        results = []
        dataset_id = (req.dataset or "").strip().lower()
        mode = normalize_mode(req.mode)
        algo_id = normalize_algorithm(req.algorithm)
        model_id = normalize_model(req.model)
        models = [normalize_model(m) for m in (req.models or [])]
        algos = [normalize_algorithm(a) for a in (req.algorithms or [])]

        if mode == "model":
            for model in models:
                reduction_request = DimensionReductionRequest(
                    dataset=dataset_id,
                    model=model,
                    algorithm=algo_id,
                    sample_size=req.sample_size,
                    sampling_strategy=req.sampling_strategy,
                    seed=req.seed,
                    perplexity=req.perplexity,
                    learning_rate=req.learning_rate,
                    n_neighbors=req.n_neighbors,
                    min_dist=req.min_dist,
                    rotate_deg=req.rotate_deg,
                    scale_x=req.scale_x,
                    scale_y=req.scale_y,
                )
                result = reduce_dimensions_sync(reduction_request)
                results.append(
                    {
                        "model": model,
                        "algorithm": algo_id,
                        "points": result["points"],
                        "labels": result["labels"],
                        "computation_time": result["computation_time"],
                    }
                )
        else:
            for algorithm in algos:
                reduction_request = DimensionReductionRequest(
                    dataset=dataset_id,
                    model=model_id,
                    algorithm=algorithm,
                    sample_size=req.sample_size,
                    sampling_strategy=req.sampling_strategy,
                    seed=req.seed,
                    perplexity=req.perplexity,
                    learning_rate=req.learning_rate,
                    n_neighbors=req.n_neighbors,
                    min_dist=req.min_dist,
                    rotate_deg=req.rotate_deg,
                    scale_x=req.scale_x,
                    scale_y=req.scale_y,
                )
                result = reduce_dimensions_sync(reduction_request)
                results.append(
                    {
                        "model": model_id,
                        "algorithm": algorithm,
                        "points": result["points"],
                        "labels": result["labels"],
                        "computation_time": result["computation_time"],
                    }
                )

        total_time = time.time() - start_time
        return {"mode": mode, "results": results, "total_computation_time": total_time}

    return await _run_compute(compare_sync, request)

@app.post("/api/upload/image")
async def upload_image(
    file: UploadFile = File(...),
    dataset: str = Query("cifar10"),
    model: str = Query("resnet50"),
    reduction_algorithm: str = Query("tsne"),
    sample_size: int = Query(500),
    sampling_strategy: str = Query("random"),
    seed: int = Query(123),
    perplexity: int = Query(30),
    learning_rate: Optional[float] = Query(None),
    n_neighbors: int = Query(15),
    min_dist: float = Query(0.1),
    rotate_deg: float = Query(0.0),
    scale_x: float = Query(1.0),
    scale_y: float = Query(1.0),
):
    """上传图片并定位"""
    import time
    start_time = time.time()
    
    # 验证文件
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # 读取图片
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    dataset_id = (dataset or "").strip().lower()
    model_id = normalize_model(model)
    algo_id = normalize_algorithm(reduction_algorithm)

    extractor = get_extractor(model_id)
    uploaded_features = extractor.extract_from_pil([image])
    
    # 获取数据集特征
    feature_cached = cache.get(
        type="features",
        dataset=dataset_id,
        model=model_id,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        seed=seed,
    )
    
    if feature_cached is None:
        raise HTTPException(
            status_code=400, 
            detail="Please load the dataset first"
        )
    
    dataset_features = feature_cached["features"]
    dataset_labels = feature_cached["labels"]
    
    # 找最近邻
    nn = NearestNeighbors(n_neighbors=5)
    nn.fit(dataset_features)
    distances, indices = nn.kneighbors(uploaded_features)
    
    # 获取降维结果
    reduction_cached = cache.get(
        type="reduction",
        dataset=dataset_id,
        model=model_id,
        algorithm=algo_id,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        seed=seed,
        perplexity=perplexity,
        learning_rate=learning_rate,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        rotate_deg=rotate_deg,
        scale_x=scale_x,
        scale_y=scale_y,
        n_components=2,
    )
    
    if reduction_cached is not None:
        points = reduction_cached["points"]
        # 使用最近邻的平均位置
        neighbor_points = [points[idx] for idx in indices[0]]
        projected_x = np.mean([p["x"] for p in neighbor_points])
        projected_y = np.mean([p["y"] for p in neighbor_points])
    else:
        projected_x = 0
        projected_y = 0
    
    # 预测类别
    neighbor_labels = [dataset_labels[idx] for idx in indices[0]]
    predicted_label = max(set(neighbor_labels), key=neighbor_labels.count)
    
    computation_time = time.time() - start_time
    
    return {
        "success": True,
        "projected_position": {
            "x": float(projected_x),
            "y": float(projected_y)
        },
        "predicted_label": int(predicted_label),
        "nearest_neighbors": [
            {
                "id": int(idx),
                "distance": float(dist),
                "label": int(dataset_labels[idx])
            }
            for idx, dist in zip(indices[0], distances[0])
        ],
        "computation_time": computation_time
    }

@app.post("/api/cluster")
async def cluster_features(request: ClusterRequest):
    """聚类分析"""
    dataset_id = (request.dataset or "").strip().lower()
    model_id = normalize_model(request.model)
    red_algo = normalize_algorithm(request.reduction_algorithm)
    cluster_algo = (request.algorithm or "kmeans").strip().lower()

    red_req = DimensionReductionRequest(
        dataset=dataset_id,
        model=model_id,
        algorithm=red_algo,
        sample_size=request.sample_size,
        sampling_strategy=request.sampling_strategy,
        seed=request.seed,
        perplexity=request.perplexity,
        learning_rate=request.learning_rate,
        n_neighbors=request.n_neighbors,
        min_dist=request.min_dist,
        rotate_deg=request.rotate_deg,
        scale_x=request.scale_x,
        scale_y=request.scale_y,
        n_components=2,
    )
    red_res = await reduce_dimensions(red_req)
    points = red_res["points"]
    coords = np.array([[p["x"], p["y"]] for p in points], dtype=np.float32)
    
    # 执行聚类
    cluster_labels = Clusterer.cluster(
        coords,
        cluster_algo,
        n_clusters=request.n_clusters,
        max_iter=request.max_iter,
        seed=request.seed,
        eps=request.eps,
        min_samples=request.min_samples
    )
    
    # 更新点的聚类标签
    for i, p in enumerate(points):
        p["cluster"] = int(cluster_labels[i])
    
    return {
        "points": points,
        "n_clusters": len(set(cluster_labels)),
        "algorithm": cluster_algo,
        "reduction_algorithm": red_algo,
    }

@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "device": Config.DEVICE,
        "gpus": Config.NUM_GPUS,
        "timestamp": datetime.now().isoformat()
    }

# ==================== 预热 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时预热"""
    print(f"Starting FeatureScope API...")
    print(f"Device: {Config.DEVICE}")
    print(f"GPUs: {Config.NUM_GPUS}")
    
    if Config.DEVICE == "cpu":
        return

    warmup_enabled = os.getenv("LATENTFLOW_WARMUP", "1").strip() not in ["0", "false", "False"]
    if not warmup_enabled:
        return

    def _warmup_sync() -> None:
        model_names = list(Config.MODELS.keys())
        dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        for model_name in model_names:
            try:
                extractor = get_extractor(model_name)
                _ = extractor.extract(dummy)
                print(f"{model_name} loaded & warmed on {extractor.device}")
            except Exception as e:
                print(f"Failed to warm {model_name}: {e}")

    asyncio.create_task(_run_compute(_warmup_sync))

# ==================== 运行 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# LatentFlow - 深度学习特征空间可视化系统

## 📋 设计文档

---

## 一、项目概述

### 1.1 项目目标
构建一个交互式可视化系统，用于对比分析不同深度学习模型和降维算法在图像特征空间中的表现。

### 1.2 核心功能精简版
功能优先级如下：

| 优先级 | 功能 | 状态 |
|--------|------|------|
| P0 | 基础降维可视化 | ✅ 必做 |
| P0 | 双维度对比视图 | ✅ 必做 |
| P1 | 参数实时调节 | ✅ 必做 |
| P1 | 图片上传定位 | ✅ 必做 |
| P2 | 聚类分析 | ⚡ 简化 |
| P3 | 模型上传 | ❌ 砍掉 |
| P3 | 注意力图可视化 | ❌ 砍掉 |

---

## 二、系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              用户浏览器                                   │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │            单页前端 index.html（CDN React + Plotly）              │    │
│  │  ┌──────────┐  ┌──────────────────┐  ┌──────────────────────┐   │    │
│  │  │ 控制面板  │  │    可视化区域     │  │      详情面板        │   │    │
│  │  └──────────┘  └──────────────────┘  └──────────────────────┘   │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │ HTTP
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          FastAPI 后端服务                                │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          API 路由层                                │  │
│  │   /api/features    /api/reduce    /api/compare    /api/upload     │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          业务逻辑层                                │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────┐  │  │
│  │  │ 特征提取器  │  │  降维算法   │  │  聚类算法   │  │ 缓存管理 │  │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └──────────┘  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          数据层                                    │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐    │  │
│  │  │  CIFAR-10   │  │Fashion-MNIST│  │    Redis/内存缓存       │    │  │
│  │  └─────────────┘  └─────────────┘  └─────────────────────────┘    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         GPU 计算资源 (4×3090)                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │  GPU 0       │  │  GPU 1       │  │  GPU 2       │  │  GPU 3       │ │
│  │  ResNet-50   │  │  ViT-B/16    │  │  CLIP        │  │  DINOv2      │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 三、前端设计

### 3.1 界面布局

```
┌──────────────────────────────────────────────────────────────────────────┐
│  🔬 FeatureScope          [模型对比] [算法对比]              GPU: 4×3090  │
├────────────────┬────────────────────────────────────┬────────────────────┤
│                │                                    │                    │
│   📦 数据集    │    ┌────────────┐ ┌────────────┐   │   📤 上传图片      │
│   CIFAR-10  ▼  │    │            │ │            │   │   ┌──────────┐    │
│                │    │  ResNet-50 │ │  ViT-B/16  │   │   │ 拖拽上传  │    │
│   采样: [500]  │    │  + t-SNE   │ │  + t-SNE   │   │   └──────────┘    │
│                │    │            │ │            │   │                    │
├────────────────┤    │    ⚫⚫⚫    │ │    ⚫⚫⚫    │   ├────────────────────┤
│                │    │   ⚫⚫⚫⚫   │ │   ⚫⚫⚫⚫   │   │   🔍 选中样本      │
│   🧠 特征模型  │    │    ⚫⚫⚫    │ │    ⚫⚫⚫    │   │   ┌──────────┐    │
│   [ResNet-50]  │    │            │ │            │   │   │   🐱     │    │
│   [ViT-B/16]   │    └────────────┘ └────────────┘   │   └──────────┘    │
│   [ CLIP ]     │                                    │   类别: 猫        │
│   [ DINOv2 ]   │    ┌────────────┐ ┌────────────┐   │   ID: #1234       │
│                │    │            │ │            │   │                    │
├────────────────┤    │   CLIP     │ │  DINOv2    │   ├────────────────────┤
│                │    │  + t-SNE   │ │  + t-SNE   │   │   📊 模型信息      │
│   📐 降维算法  │    │            │ │            │   │   ResNet-50       │
│   固定: t-SNE  │    │    ⚫⚫⚫    │ │    ⚫⚫⚫    │   │   参数: 25.6M     │
│                │    │   ⚫⚫⚫⚫   │ │   ⚫⚫⚫⚫   │   │   维度: 2048      │
├────────────────┤    │    ⚫⚫⚫    │ │    ⚫⚫⚫    │   │                    │
│                │    │            │ │            │   ├────────────────────┤
│   ⚙️ 参数调节  │    └────────────┘ └────────────┘   │   类别图例         │
│   Perplexity   │                                    │   ⚫飞机 ⚫汽车     │
│   ═══════●═══  │                                    │   ⚫鸟   ⚫猫      │
│          30    │                                    │   ⚫鹿   ⚫狗      │
│                │                                    │   ...              │
│   [🔄 重新计算] │                                    │                    │
└────────────────┴────────────────────────────────────┴────────────────────┘
```

### 3.2 配色方案

```css
/* 深色科技风格 */
:root {
    --bg-primary: #0a0a0f;      /* 主背景 - 深空黑 */
    --bg-secondary: #12121a;    /* 次背景 */
    --bg-tertiary: #1a1a25;     /* 卡片背景 */
    
    --accent-cyan: #00f0ff;     /* 主强调色 - 青色 */
    --accent-purple: #a855f7;   /* 次强调色 - 紫色 */
    --accent-pink: #ec4899;     /* 点缀色 - 粉色 */
    --accent-green: #22c55e;    /* 成功色 - 绿色 */
    
    --text-primary: #ffffff;    /* 主文字 */
    --text-secondary: #94a3b8;  /* 次文字 */
    --text-muted: #64748b;      /* 弱化文字 */
}

/* 类别颜色（10类） */
const COLORS = {
    0: '#00f0ff',  // 青色
    1: '#a855f7',  // 紫色
    2: '#ec4899',  // 粉色
    3: '#22c55e',  // 绿色
    4: '#f97316',  // 橙色
    5: '#eab308',  // 黄色
    6: '#06b6d4',  // 蓝绿
    7: '#8b5cf6',  // 紫罗兰
    8: '#f43f5e',  // 红色
    9: '#84cc16',  // 青绿
};
```

### 3.3 交互设计

| 交互 | 触发方式 | 效果 |
|------|----------|------|
| 缩放 | 滚轮/双指 | 放大/缩小视图 |
| 平移 | 拖拽 | 移动视图 |
| 选中 | 单击点 | 高亮显示，右侧显示详情 |
| 悬停 | 鼠标移入 | 显示Tooltip |
| 框选 | Shift+拖拽 | 多选点 |
| 重置 | 双击空白 | 恢复默认视图 |

---

## 四、后端API设计

### 4.1 API端点列表

| 方法 | 端点 | 描述 | 参数 |
|------|------|------|------|
| GET | `/api/config` | 获取系统配置 | - |
| GET | `/api/datasets` | 列出数据集 | - |
| GET | `/api/models` | 列出模型 | - |
| POST | `/api/features/extract` | 提取特征 | dataset, model, sample_size |
| POST | `/api/reduce` | 降维计算 | dataset, model, algorithm, params |
| POST | `/api/compare` | 对比可视化 | mode, models/algorithms, params |
| POST | `/api/upload/image` | 上传图片 | file, dataset, model |
| POST | `/api/cluster` | 聚类分析 | algorithm, params |

### 4.2 核心API详细设计

#### 4.2.1 降维计算 `/api/reduce`

**请求：**
```json
{
    "dataset": "cifar10",
    "model": "resnet50",
    "algorithm": "tsne",
    "sample_size": 500,
    "perplexity": 30,
    "n_neighbors": 15,
    "n_components": 2
}
```

**响应：**
```json
{
    "points": [
        {"id": 0, "x": 12.34, "y": -5.67, "label": 3},
        {"id": 1, "x": 8.91, "y": 2.34, "label": 7},
        ...
    ],
    "labels": [3, 7, 2, ...],
    "algorithm": "tsne",
    "computation_time": 2.34,
    "from_cache": false
}
```

#### 4.2.2 对比可视化 `/api/compare`

**请求（模型对比模式）：**
```json
{
    "mode": "model",
    "dataset": "cifar10",
    "sample_size": 500,
    "models": ["resnet50", "vit", "clip"],
    "algorithm": "tsne",
    "perplexity": 30
}
```

**请求（算法对比模式）：**
```json
{
    "mode": "algorithm",
    "dataset": "cifar10",
    "sample_size": 500,
    "model": "resnet50",
    "algorithms": ["pca", "tsne", "umap"],
    "perplexity": 30,
    "n_neighbors": 15
}
```

**响应：**
```json
{
    "mode": "model",
    "results": [
        {
            "model": "resnet50",
            "algorithm": "tsne",
            "points": [...],
            "computation_time": 1.23
        },
        {
            "model": "vit",
            "algorithm": "tsne",
            "points": [...],
            "computation_time": 1.45
        }
    ],
    "total_computation_time": 3.12
}
```

#### 4.2.3 图片上传 `/api/upload/image`

**请求：**
- Content-Type: multipart/form-data
- file: 图片文件
- dataset: cifar10
- model: resnet50

**响应：**
```json
{
    "success": true,
    "projected_position": {"x": 5.67, "y": -3.21},
    "predicted_label": 3,
    "nearest_neighbors": [
        {"id": 123, "distance": 0.45, "label": 3},
        {"id": 456, "distance": 0.52, "label": 3},
        {"id": 789, "distance": 0.61, "label": 5}
    ],
    "computation_time": 0.15
}
```

---

## 五、数据策略

### 5.1 数据集选择

| 数据集 | 样本数 | 类别 | 图像尺寸 | 选择理由 |
|--------|--------|------|----------|----------|
| CIFAR-10 | 10,000 | 10 | 32×32 | 经典基准，多样性高 |
| Fashion-MNIST | 10,000 | 10 | 28×28 | 加载快，类别清晰 |

### 5.2 采样策略

```python
SAMPLE_CONFIGS = {
    "demo": {
        "size": 100,
        "description": "快速预览，秒级响应",
        "use_case": "参数调试"
    },
    "standard": {
        "size": 500,
        "description": "平衡效果，几秒响应",
        "use_case": "日常使用"
    },
    "detailed": {
        "size": 2000,
        "description": "详细分析，可能需等待",
        "use_case": "细节分析"
    },
    "full": {
        "size": 10000,
        "description": "完整数据，需要等待",
        "use_case": "最终展示"
    }
}
```

### 5.3 缓存策略

```
缓存层级：
┌─────────────────────────────────────────────────────┐
│  L1: 内存缓存 (Python dict)                          │
│  - 当前会话的计算结果                                 │
│  - 最快访问速度                                       │
├─────────────────────────────────────────────────────┤
│  L2: Redis缓存                                       │
│  - 跨会话共享                                         │
│  - TTL: 24小时                                       │
├─────────────────────────────────────────────────────┤
│  L3: 磁盘缓存 (pickle文件)                           │
│  - 预计算的特征                                       │
│  - 持久化存储                                         │
└─────────────────────────────────────────────────────┘

缓存键设计：
{type}:{dataset}:{model}:{sample_size}:{algorithm}:{params_hash}

示例：
features:cifar10:resnet50:500
reduction:cifar10:resnet50:500:tsne:perp30
```

---

## 六、模型与算法详解

### 6.1 特征提取模型

| 模型 | 架构 | 参数量 | 特征维度 | 速度 | 特点 |
|------|------|--------|----------|------|------|
| ResNet-50 | CNN | 25.6M | 2048 | ⚡快 | 经典baseline，层次特征 |
| ViT-B/16 | Transformer | 86M | 768 | 🔄中等 | 全局注意力，patch表示 |
| CLIP-ViT | 多模态 | 151M | 512 | 🔄中等 | 语义对齐，跨模态 |
| DINOv2 | 自监督 | 86M | 768 | 🔄中等 | 无监督，强泛化 |

### 6.2 降维算法

| 算法 | 时间复杂度 | 参数 | 优势 | 适用场景 |
|------|------------|------|------|----------|
| PCA | O(n²d) | n_components | 极快，保持方差 | 快速预览，线性关系 |
| t-SNE | O(n²) | perplexity(5-50) | 保持局部结构 | 聚类可视化 |
| UMAP | O(n^1.14) | n_neighbors(5-50) | 快速，保持拓扑 | 大规模数据 |
| ISOMAP | O(n³) | n_neighbors | 保持流形结构 | 流形数据 |

### 6.3 参数建议

```python
PARAMETER_GUIDELINES = {
    "tsne": {
        "perplexity": {
            "min": 5,
            "max": 50,
            "default": 30,
            "description": "平衡局部和全局结构，较小值强调局部聚类"
        },
        "learning_rate": {
            "default": "auto",
            "description": "自动选择最佳学习率"
        }
    },
    "umap": {
        "n_neighbors": {
            "min": 5,
            "max": 50,
            "default": 15,
            "description": "影响局部vs全局结构平衡"
        },
        "min_dist": {
            "min": 0.0,
            "max": 1.0,
            "default": 0.1,
            "description": "点之间的最小距离"
        }
    },
    "pca": {
        "n_components": {
            "default": 2,
            "description": "降维目标维度"
        }
    }
}
```

---

## 七、性能优化

### 7.1 GPU并行策略

```python
# 多GPU模型分配
GPU_ALLOCATION = {
    0: "resnet50",   # GPU 0 专用于 ResNet-50
    1: "vit",        # GPU 1 专用于 ViT
    2: "clip",       # GPU 2 专用于 CLIP
    3: "dinov2",     # GPU 3 专用于 DINOv2
}

# 并行特征提取
async def parallel_extract(models, images):
    tasks = []
    for gpu_id, model_name in GPU_ALLOCATION.items():
        if model_name in models:
            task = extract_on_gpu(gpu_id, model_name, images)
            tasks.append(task)
    return await asyncio.gather(*tasks)
```

### 7.2 增量计算

```python
# 用户上传图片时的增量计算
def incremental_projection(new_image, existing_features, existing_embedding):
    """
    使用现有降维结果，快速定位新图片
    而不是重新计算整个数据集
    """
    # 1. 提取新图片特征
    new_features = extractor.extract(new_image)
    
    # 2. 找到最近邻
    nn = NearestNeighbors(n_neighbors=5)
    nn.fit(existing_features)
    distances, indices = nn.kneighbors(new_features)
    
    # 3. 使用最近邻的加权平均作为投影位置
    neighbor_embeddings = existing_embedding[indices[0]]
    weights = 1 / (distances[0] + 1e-8)
    weights /= weights.sum()
    
    projected = np.average(neighbor_embeddings, axis=0, weights=weights)
    return projected
```

### 7.3 预计算策略

```bash
# 启动时预计算常用配置
python precompute.py \
    --datasets cifar10 fashion_mnist \
    --models resnet50 vit clip dinov2 \
    --sample_sizes 100 500 1000 \
    --algorithms pca tsne umap
```

---

## 八、上传验证

### 8.1 图片验证

```python
UPLOAD_VALIDATION = {
    "allowed_types": ["image/jpeg", "image/png", "image/webp"],
    "max_size_mb": 10,
    "min_dimensions": (16, 16),
    "max_dimensions": (4096, 4096),
}

async def validate_image(file: UploadFile) -> Image.Image:
    # 1. 检查文件类型
    if file.content_type not in UPLOAD_VALIDATION["allowed_types"]:
        raise HTTPException(400, "Unsupported image format")
    
    # 2. 检查文件大小
    contents = await file.read()
    if len(contents) > UPLOAD_VALIDATION["max_size_mb"] * 1024 * 1024:
        raise HTTPException(400, "File too large")
    
    # 3. 解析图片
    try:
        image = Image.open(io.BytesIO(contents))
    except:
        raise HTTPException(400, "Invalid image file")
    
    # 4. 检查尺寸
    if image.size[0] < 16 or image.size[1] < 16:
        raise HTTPException(400, "Image too small")
    
    return image
```

---

## 九、运行与部署

### 9.1 目录结构

```
latentflow/
├── main.py                # FastAPI 后端（同时在 / 提供 index.html）
├── index.html             # 前端页面（CDN React + Plotly）
├── precompute.py          # 预计算特征/降维（写入 cache）
├── download_dataset.py    # 下载 CIFAR-10 / Fashion-MNIST
├── download_model.py      # 下载模型权重（torchvision / huggingface）
├── requirements.txt       # Python 依赖
├── README.md              # 使用说明
├── DESIGN.md              # 设计文档
├── docs/                  # 扩展文档/课设材料
├── data/                  # 数据目录（运行时自动生成）
├── models/                # 模型缓存（运行时自动生成）
├── cache/                 # 缓存目录（运行时自动生成）
└── uploads/               # 上传目录（运行时自动生成）
```

### 9.2 本地运行

说明：

- 前端与后端同源部署：后端启动后，`GET /` 直接返回 [index.html](file:///data2/luxi/latentflow/index.html)
- 前端通过相对路径请求后端 API（例如 `/api/compare`），因此默认不需要额外启动静态服务器
- Redis 为可选依赖：不可用会自动降级到内存/磁盘缓存

### 9.3 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. （可选）提前下载数据集
python download_dataset.py

# 3. （可选）提前下载模型权重
python download_model.py

# 4. （可选）预计算特征/降维（加速首次交互）
python precompute.py --quick

# 5. 启动服务（后端 + 前端同源）
export LATENTFLOW_WARMUP=0
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 6. 打开：
# - http://localhost:8000/      (UI)
# - http://localhost:8000/docs  (Swagger)
```

---

## 附录：依赖列表

```txt
# requirements.txt
# 后端
fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
pydantic==2.5.2

# 深度学习
transformers>=4.40.0
safetensors>=0.4.0
modelscope>=1.0.0
huggingface-hub>=0.20.0

# 降维与聚类
scikit-learn>=1.3.0
umap-learn>=0.5.4

# 图像处理
pillow>=10.0.0
numpy>=1.24.0

# 缓存
redis>=5.0.0

# 工具
tqdm>=4.66.0
```

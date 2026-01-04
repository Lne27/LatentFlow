# 后端 API 与前端全流程说明（FastAPI）

本文档以 `main.py` 为准，覆盖：

- 程序启动时后端做了哪些准备
- 所有前端功能由哪个交互触发、最终调用哪个 API

## 1. 启动准备流程（后端做什么）

后端入口为 [main.py](file:///data2/luxi/latentflow/main.py)，整体启动链路可以按“配置与目录 → 缓存 → 全局对象 → 预热”理解。

### 1.1 读取配置与准备目录

后端在模块导入阶段就会初始化 `Config`，读取一批环境变量并准备本地目录：

- 磁盘缓存开关：`LATENTFLOW_DISK_CACHE`（默认开启）
- Redis：`REDIS_HOST` / `REDIS_PORT`
- 模型下载/缓存目录：`TORCH_HOME`、`HF_HOME`、`TRANSFORMERS_CACHE`、`HUGGINGFACE_HUB_CACHE` 等会被设置到 `Config` 指向的路径
- 若目录不存在会创建（数据、缓存、上传、模型等目录）

### 1.2 初始化缓存系统（内存 + 可选 Redis + 可选磁盘）

全局缓存对象为 [CacheManager](file:///data2/luxi/latentflow/main.py#L553-L634)：

- 内存缓存：进程内 `dict`
- Redis 缓存：启动时 `ping()`，不可用则自动降级仅用内存
- 磁盘缓存：若 `LATENTFLOW_DISK_CACHE=1`，会将结果落盘到 `Config.DISK_CACHE_DIR`（最大100个）

缓存主要用于两类中间结果：

- 特征：`type="features"`（提取结果 + labels + indices）
- 降维：`type="reduction"`（2D points + labels）

### 1.3 计算执行模型（避免阻塞事件循环 + busy 统计）

耗时计算统一通过 [_run_compute](file:///data2/luxi/latentflow/main.py#L676-L682) 调度到后台线程执行，并用 `_active_compute` 做计数：

- `GET /api/busy` 用于前端判断当前是否有计算任务在跑
- 这也是前端“散点图生成中”加载遮罩出现的时机（见第 4 节）

### 1.4 模型加载与设备选择

模型加载通过 [get_extractor](file:///data2/luxi/latentflow/main.py#L692-L698) 懒加载并缓存：

- 同一模型在同一 device 上只会初始化一次
- device 由 [pick_device](file:///data2/luxi/latentflow/main.py#L683-L690) 决定（按 `MODEL_DEVICE_MAP` 或 hash 分配到 GPU）

### 1.5 启动预热（可选）

启动事件为 [startup_event](file:///data2/luxi/latentflow/main.py#L1537-L1562)：

- 打印 device / GPU 数
- 若 `Config.DEVICE == "cpu"` 直接跳过
- `LATENTFLOW_WARMUP=0/false` 可关闭预热
- 若开启，会对每个模型跑一次 dummy forward，让模型提前加载到对应 device（减少首次请求卡顿）

## 2. 基本信息

- 默认监听：`http://localhost:8000`
- OpenAPI 文档：
  - Swagger UI：`GET /docs`
  - OpenAPI JSON：`GET /openapi.json`

## 3. 通用约定

### 3.1 Content-Type

- JSON 请求：`application/json`
- 图片上传：`multipart/form-data`

### 3.2 核心数据结构

**点（point）**

```json
{
  "id": 0,
  "x": 12.34,
  "y": -5.67,
  "label": 3,
  "dataset_index": 123
}
```

- `id`：本次采样结果的点序号（0..N-1）
- `dataset_index`：该点在原始数据集中的索引（可选；用于取回原图，前端会优先用它）

## 4. API 接口（全量）

### 4.1 接口总览

| 方法 | 路径 | 描述 | 前端是否使用 |
|---|---|---|---|
| GET | `/` | 直接返回前端 `index.html`（若存在），否则返回版本/设备信息 | 是（浏览器打开） |
| GET | `/api` | 后端基本信息 | 否 |
| GET | `/api/config` | 获取系统配置（数据集/模型/算法/采样） | 否（当前前端内置常量） |
| GET | `/api/busy` | 返回当前计算任务计数 | 否 |
| GET | `/api/datasets` | 列出可用数据集（含 label 名称） | 否 |
| GET | `/api/models` | 列出可用模型元信息 | 否 |
| GET | `/api/sample/image` | 取回数据集中某个 index 的原图（PNG） | 是 |
| POST | `/api/features/extract` | 提取特征（并缓存） | 否（由 compare/reduce 间接触发） |
| POST | `/api/reduce` | 单面板降维（并缓存） | 否（当前用 compare） |
| POST | `/api/compare` | 批量返回多面板（模型对比/算法对比） | 是 |
| POST | `/api/upload/image` | 上传图片并在当前空间中定位 | 是 |
| GET | `/api/health` | 健康检查 | 否 |

### 4.2 GET `/`

- 若 [index.html](file:///data2/luxi/latentflow/index.html) 与 `main.py` 同目录存在：直接返回页面
- 否则返回 JSON（版本、设备、GPU 等）

### 4.3 GET `/api/sample/image`

用于从数据集中取回原始图片（PNG），便于右侧详情展示。

- Query：
  - `dataset`：`cifar10` / `fashion_mnist`
  - `index`：数据集索引（0..len-1）
  - `train`：是否取训练集（默认 false）

说明：

- 首次调用可能触发 torchvision 的 dataset download（`download=True`），会比较慢
- 该接口在后端标记为 `include_in_schema=False`，因此不一定出现在 swagger

### 4.4 POST `/api/compare`

一次返回多个面板的数据，供前端“对比视图”直接渲染。

请求中的 `mode` 会被后端标准化（见 [normalize_mode](file:///data2/luxi/latentflow/main.py#L723-L728)）：

- `mode="model"`：模型对比（多模型 + 单算法）
- `mode="algo"`：算法对比（单模型 + 多算法）

**请求（模型对比）**

```json
{
  "mode": "model",
  "dataset": "cifar10",
  "sample_size": 500,
  "models": ["resnet50", "vit"],
  "algorithm": "tsne",
  "perplexity": 30,
  "learning_rate": 200,
  "n_neighbors": 15,
  "min_dist": 0.1,
  "rotate_deg": 0,
  "scale_x": 1.0,
  "scale_y": 1.0
}
```

**请求（算法对比）**

```json
{
  "mode": "algo",
  "dataset": "cifar10",
  "sample_size": 500,
  "model": "resnet50",
  "algorithms": ["tsne", "umap", "pca"],
  "algorithm": "tsne",
  "perplexity": 30,
  "learning_rate": 200,
  "n_neighbors": 15,
  "min_dist": 0.1,
  "rotate_deg": 0,
  "scale_x": 1.0,
  "scale_y": 1.0
}
```

**响应**

```json
{
  "mode": "model",
  "results": [
    {
      "model": "resnet50",
      "algorithm": "tsne",
      "points": [{"id": 0, "x": 1.2, "y": 3.4, "label": 2, "dataset_index": 123}],
      "labels": [2, 1, 0],
      "computation_time": 1.23
    }
  ],
  "total_computation_time": 3.12
}
```

### 4.5 POST `/api/upload/image`

上传图片并在当前特征空间中定位（最近邻 + 可选利用缓存的降维结果估计投影坐标）。

- 方法：`POST`
- Content-Type：`multipart/form-data`
- 表单字段：`file`
- Query 参数（前端会带齐，保持与当前面板一致）：
  - `dataset`
  - `model`
  - `reduction_algorithm`
  - `sample_size`
  - `perplexity` / `learning_rate` / `n_neighbors` / `min_dist` / `rotate_deg` / `scale_x` / `scale_y`

**响应示例**

```json
{
  "success": true,
  "projected_position": {"x": 0.12, "y": -1.23},
  "predicted_label": 3,
  "nearest_neighbors": [{"id": 12, "distance": 0.45, "label": 3}],
  "computation_time": 0.12
}
```

前置条件与注意事项：

- 必须先对同一 `dataset/model/sample_size` 跑过一次特征提取，否则返回 `400: Please load the dataset first`
  - 在当前前端里，只要散点图生成过一次（`/api/compare`），这个前置条件通常就满足了
- 上传文件 `content_type` 必须为 `image/*`，否则 `400: File must be an image`

### 4.6 GET `/api/health`

健康检查接口，返回状态、设备、GPU 与时间戳。

## 5. 前端功能 -> 按键/交互 -> API（全覆盖）

前端实现集中在 [index.html](file:///data2/luxi/latentflow/index.html)。核心机制是：任何会影响 `config` 或 `recomputeRevision` 的交互，都会触发一次 `useEffect`，向 [POST /api/compare](file:///data2/luxi/latentflow/index.html#L1658-L1737) 发请求并刷新面板数据。

### 5.1 头部（Header）

- “模型对比 / 算法对比”切换：点击后调用 `dispatch({type:'SET_MODE'})`，最终触发 `POST /api/compare`
  - 代码： [Header](file:///data2/luxi/latentflow/index.html#L922-L955)、[compare useEffect](file:///data2/luxi/latentflow/index.html#L1658-L1737)
- 主题切换、左右栏折叠：仅本地 UI 状态，不调用 API

### 5.2 左侧栏（Sidebar）

- 选择数据集（下拉框）：`SET_DATASET` → 触发 `POST /api/compare`
  - 代码：[Sidebar 数据集](file:///data2/luxi/latentflow/index.html#L983-L999)
- 采样数量（500/1000/2000）：`SET_SIZE` → 触发 `POST /api/compare`
  - 代码：[Sidebar 采样](file:///data2/luxi/latentflow/index.html#L991-L999)
- 模型对比模式：
  - 选择模型（多选 chip）：`TOGGLE_MODEL` → 触发 `POST /api/compare`
  - 选择算法（单选 chip）：`SET_COMPARE_ALGO` → 触发 `POST /api/compare`
  - 代码：[Sidebar 模型对比](file:///data2/luxi/latentflow/index.html#L1006-L1039)
- 算法对比模式：
  - 选择对比模型（单选 chip）：`SET_COMPARE_MODEL` → 触发 `POST /api/compare`
  - 选择算法（多选 chip）：`TOGGLE_ALGO` → 触发 `POST /api/compare`
  - 代码：[Sidebar 算法对比](file:///data2/luxi/latentflow/index.html#L1041-L1071)
- 参数调节（滑条）：
  - `SET_ALGO_PARAM` / `RESET_PARAMS` → 触发 `POST /api/compare`（会把参数写进 compare 的 payload）
  - “参数作用算法”下拉框仅影响本地 UI，不调用 API
  - 代码：[参数调节](file:///data2/luxi/latentflow/index.html#L1075-L1120)

### 5.3 主视图（MainView）

- “🔄 重新计算”按钮：只增加 `recomputeRevision`，从而强制触发一次 `POST /api/compare`
  - 代码：[MainView 按钮](file:///data2/luxi/latentflow/index.html#L1312-L1381)
- “重置视图”按钮：仅重置前端的选择/聚焦/高亮与 Plotly uirevision，不调用 API
- 散点图生成中加载遮罩：由 `isFetching` 控制（请求 compare 时置 true，请求结束置 false）
  - 代码：[loading overlay](file:///data2/luxi/latentflow/index.html#L1372-L1377)
- 点击散点选择点：本地 `setSelectedId`，不直接调用 API；图片请求发生在右侧详情（见下）

### 5.4 右侧详情（DetailPanel）

- 选中点后展示原图：拼接图片 URL 并请求 `GET /api/sample/image`
  - 优先使用点的 `dataset_index`，否则退回用点的 `id`
  - 代码：[sample image url](file:///data2/luxi/latentflow/index.html#L1383-L1446)
- 上传图片定位：
  - 拖拽/点击上传触发 `handleUploadFiles`，对每个文件请求 `POST /api/upload/image`（Query 参数与当前主面板一致）
  - 若后端请求失败，前端会用本地简化特征做降级匹配（不走后端）
  - 代码：[handleUploadFiles](file:///data2/luxi/latentflow/index.html#L1803-L1897)
- 图例点击聚焦类别、清空聚焦：本地交互，不调用 API


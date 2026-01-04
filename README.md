# 🔬 LatentFlow

> 深度学习特征空间可视化系统 - 可视化课程大作业

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.9+-green)
![License](https://img.shields.io/badge/license-MIT-orange)

## ✨ 功能特性

- 🎯 **双维度对比视图** - 模型对比 / 算法对比 一键切换
- 🧠 **多模型支持** - ResNet-50, ViT, CLIP, DINOv2
- 📊 **多种降维算法** - PCA, t-SNE, UMAP, ISOMAP
- ⚡ **实时参数调节** - 即时查看参数变化效果
- 📤 **图片上传定位** - 上传图片自动在特征空间中定位
- 🎨 **现代化UI** - 深色科技风格，流畅交互

## 🚀 快速开始

### 环境要求

- Python 3.9+
- 支持 CPU 运行；有 NVIDIA GPU（CUDA）会更快
- 需要联网（前端 `index.html` 通过 CDN 加载 React/Plotly）

### 安装步骤

```bash
# 1. 克隆项目
git clone <your-repo-url>
cd latentflow

# 2. 创建虚拟环境
conda create --name latentflow python=3.9
conda activate latentflow

# 3. 安装 PyTorch（torch/torchvision 从 PyTorch 官方 wheel 源安装）
# CPU 版：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# CUDA 版（示例：cu121，按你的 CUDA 版本选择对应源）：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. 安装其余依赖
pip install -r requirements.txt

# 5. （可选）提前下载数据集
python download_dataset.py

# 6. （可选）提前下载模型权重（首次启动更顺）
python download_model.py

# 7. （可选）预计算特征/降维结果（加速首次交互）
python precompute.py --quick

# 8. 启动服务（后端 + 前端同源）
export LATENTFLOW_WARMUP=0
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

访问：

- 前端 UI：`http://localhost:8000/`
- API 文档：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/api/health`

### 常见环境变量

- `LATENTFLOW_WARMUP=0`：关闭启动预热（默认会在 GPU 上预热并可能触发多模型下载）
- `LATENTFLOW_DISK_CACHE=0`：关闭磁盘缓存（默认开启，写入 `cache/disk/`）
- `REDIS_HOST` / `REDIS_PORT`：启用 Redis 缓存（Redis 不可用会自动降级到内存/磁盘）

## 📁 项目结构

```
.
├── main.py                # FastAPI 后端（同时在 / 提供 index.html）
├── index.html             # 前端页面（CDN React + Plotly）
├── precompute.py          # 预计算特征/降维结果（写入 cache）
├── download_dataset.py    # 下载 CIFAR-10 / Fashion-MNIST
├── download_model.py      # 下载模型权重（torchvision / huggingface）
├── requirements.txt       # Python 依赖
├── DESIGN.md              # 设计文档
├── data/                  # 数据集下载目录（运行时自动生成）
├── models/                # 模型缓存目录（运行时自动生成）
├── cache/                 # 计算缓存目录（运行时自动生成）
└── uploads/               # 上传图片临时目录（运行时自动生成）
```

## 🎮 使用指南

### 基本操作

| 操作 | 方式 |
|------|------|
| 缩放视图 | 滚轮 / 双指缩放 |
| 平移视图 | 拖拽 |
| 选中点 | 单击 |
| 查看详情 | 悬停 |

### 对比模式

1. **模型对比** - 固定降维算法，对比不同模型的特征表示
2. **算法对比** - 固定模型，对比不同降维算法的效果

### 参数调节

- **t-SNE Perplexity**: 5-50，控制局部/全局结构平衡
- **UMAP n_neighbors**: 5-50，影响邻域保持

## 🔧 API 接口

| 端点 | 方法 | 描述 |
|------|------|------|
| `/api/config` | GET | 获取系统配置 |
| `/api/datasets` | GET | 列出数据集 |
| `/api/models` | GET | 列出模型 |
| `/api/reduce` | POST | 降维计算 |
| `/api/compare` | POST | 对比可视化 |
| `/api/upload/image` | POST | 上传图片 |

详细API文档请访问: `http://localhost:8000/docs`

## 📊 支持的数据集

| 数据集 | 类别数 | 样本数 | 描述 |
|--------|--------|--------|------|
| CIFAR-10 | 10 | 10,000 | 自然图像 |
| Fashion-MNIST | 10 | 10,000 | 服装图像 |

## 🧠 支持的模型

| 模型 | 类型 | 参数量 | 特征维度 |
|------|------|--------|----------|
| ResNet-50 | CNN | 25.6M | 2048 |
| ViT-B/16 | Transformer | 86M | 768 |
| CLIP-ViT | 多模态 | 151M | 512 |
| DINOv2 | 自监督 | 86M | 768 |

## ⚡ 性能优化

- 多级缓存（内存 + Redis）
- GPU并行特征提取
- 增量计算（图片上传时）
- 预计算常用配置

## 📝 开发计划

- [x] 基础可视化
- [x] 双维度对比
- [x] 参数调节
- [x] 图片上传
- [ ] 模型上传（未来版本）
- [ ] 注意力图可视化（未来版本）
- [ ] 3D可视化（未来版本）

## 📄 许可证

MIT License

---

Made with ❤️ for Data Visualization Course

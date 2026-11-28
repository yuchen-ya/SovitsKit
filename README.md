# SovitsKit

面向 Windows x64 的 **GPT-SoVITS V2ProPlus** 本地流式语音合成工具包，提供 TypeScript / Node.js SDK、CLI 与独立 loopback HTTP 服务。每个 `Session` 独占一个隔离的 Python 推理进程，不耦合角色、对话或 WebUI 体系，便于直接集成到 Agent、桌宠、酒馆及其他本地应用。

> 主下载为轻量 npm 代码包（已编译 SDK、CLI、HTTP 服务与 Python 桥接代码），**不包含** Python 运行时、CUDA/TensorRT 二进制或模型权重。详见 [环境搭建](docs/developer-setup.md) 与 [自备模型清单](docs/models.md)。

## 核心特性

- **三计划（3-Plan）标准 TensorRT FP16 引擎**：
  - **GPT AR**：单引擎双 Profile `transformer.plan`（`unified-dual-profile-transformer-v3`，Profile 0 静态步进 + Profile 1 动态 Prefill + 单套原地 KV Cache + 单步 CUDA Graph）。
  - **SoVITS**：`encoder.plan` + 融合 `flow_decoder.plan`（`sovits-streaming-cores-v2`，流式分片 8–160 帧走 TRT，超出 160 帧自动无损回退 PyTorch）。
  - **共享 Scratch 显存**：所有 TRT `ExecutionContext` 共享单块按峰值分配的 CUDA Scratch 缓冲，并延迟加载/卸载被 TRT 接管的 PyTorch 权重以消除分配器碎片。
- **严格无损的显存与 CPU 优化（零声学量化）**：
  - `g2pwDevice: "cpu"` 默认开启：G2PW 运行于 CPU FP32，与 GPU 结果 100% 一致，立省 ~1.18 GiB 显存。
  - **22 层剪枝 BERT**：跳过未使用的第 23/24 层与 LM Head；默认 **档位 A**（`bertDevice: "cuda"` FP16）追求极致低延迟，一键切换 **档位 B**（`bertDevice: "cpu"` BF16 + 多句后台异步预取）可将暖态常驻显存压至 **+751 MiB**，音频与档位 A 逐位一致。
  - **纯 CPU 开箱加速（0 VRAM）**：跨请求说话人特征与 `ge` 缓存、静态预分配 KV Cache、SoVITS 流式文本分支与 SOLA 窗缓存、懒导入与去 TorchScript 冷启动。
- **生产级流式接口**：基于 `AsyncIterable` 的单声道 PCM16 (`s16le`) 流、有界背压、毫秒级 `AbortSignal` / `session.cancel()` 取消（保留常驻模型）、以及 OpenAI 风格本地 loopback HTTP 服务。

## 实测性能（严格无损 · 零声学量化）

测试环境：NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 9700X (4 threads) · GPT-SoVITS V2ProPlus（上游 `e91506f`）· 同权重同参考音频 · `zh` / `streaming=true` / `seed=9001` / `topK=5` / `topP=0.8` / `temperature=0.7`。数据与仓库内交互式 Demo (`demo/data.json`) 完全一致，测量口径见 [性能测量规范](docs/benchmark.md)。

### GPU 流式推理对比（20 次暖态请求，单句 ~4.9s 音频）

| 方案 | 暖态首包 TTFA (P50 / P95) | 整句耗时 (P50 / P95) | 实时倍率 | 暖态常驻显存增量 | 首次请求 | 取消响应 | Log-Mel 余弦相似度 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 官方 GPT-SoVITS (CUDA) | 166.3 ms / 192.4 ms | 671.3 ms / 738.7 ms | 7.27× | +3,315 MiB | 39.41 s | 5.9 ms | 1.0000（基准） |
| **SovitsKit 默认 · 档位 A** | **68.1 ms / 74.8 ms** (-59.0%) | **207.9 ms / 223.1 ms** (-69.0%) | **23.86×** | **+1,414 MiB** (-57.3%) | 17.55 s | 1.1 ms | 0.9991 |
| **SovitsKit 共卡 · 档位 B** | **87.7 ms / 91.1 ms** (-47.3%) | **227.3 ms / 237.7 ms** (-66.1%) | **21.82×** | **+751 MiB** (-77.3%) | **6.98 s** | 1.8 ms | 0.9991（与档位 A 逐位一致） |

### 纯 CPU 流式推理对比（0 VRAM · Ryzen 7 9700X 4 threads · 5.40s 音频）

| 方案 | 暖态首包 TTFA | 整句耗时 | 实时倍率 | 进程启动 | 暖态内存 RSS | 显存占用 | 波形相关性 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 官方 GPT-SoVITS (CPU) | 2,041.3 ms | 4,063.2 ms | 1.33× | 5,241 ms | 4,450 MiB | 0 MiB | 1.0000（基准） |
| **SovitsKit 纯 CPU** | **1,595.5 ms** (-21.8%) | **3,186.8 ms** (-21.6%) | **1.69×** | **4,743 ms** (-9.5%) | 4,281 MiB | 0 MiB | 0.9971 (BF16) / 1.0000 (FP32) |

## 快速开始

前置要求：Windows x64、Node.js 22+、独立 CPython 3.11（推荐 3.11.18 或更新 3.11 安全补丁）、固定版本上游源码及自备 V2ProPlus 权重。完整安装命令见 [开发者环境搭建](docs/developer-setup.md) 与 [自备模型清单](docs/models.md)。

### 1. 安装与初始化

```powershell
# 在应用目录安装 npm 包
npm install sovitskit
.\node_modules\.bin\sovitskit.cmd init
```

源码仓库本地构建：

```powershell
npm ci; npm run build; npm pack
```

编辑生成的 `sovitskit.local.json`，填入 Python 解释器、专用上游源码副本、模型路径与参考音频/逐字文本（相对路径基于配置文件所在目录解析）。`init` 会自动向 `.gitignore` 追加 `/.sovitskit/` 与 `/sovitskit.local.json`，且绝不覆盖已有文件。

### 2. 环境检查与命令行合成

```powershell
.\node_modules\.bin\sovitskit.cmd doctor --config sovitskit.local.json
.\node_modules\.bin\sovitskit.cmd synth --config sovitskit.local.json --text "你好，今天过得怎么样？" --out .sovitskit/outputs/hello.wav --stream
```

### 3. 典型配置速查

| 场景 | 关键配置字段（合并至 `sovitskit.local.json`） | 说明 |
| --- | --- | --- |
| **纯 CPU（0 VRAM）** | `"device": "cpu"`, `"cacheSpeaker": true`, `"g2pwDevice": "cpu"`, `"bertCpuDtype": "bf16"` | `init` 默认模板；设为 `"fp32"` 可与官方 CPU 逐位对齐 |
| **普通 CUDA** | `"device": "cuda"`, `"acceleration": "none"`, `"g2pwDevice": "cpu"` | 无需构建 TRT 引擎；显式设 `"g2pwDevice": "cuda"` 可切回 GPU G2PW |
| **GPU 档位 A（默认极速 TRT）** | `"device": "cuda"`, `"acceleration": "trt-gpt-sovits"`, `"g2pwDevice": "cpu"`, `"bertDevice": "cuda"`, `"trtGptDirectory": "..."`, `"trtSovitsDirectory": "..."` | 68.1 ms 首包，+1,414 MiB 常驻显存 |
| **GPU 档位 B（极致共卡省显存）** | 同档位 A，将 `"bertDevice": "cpu"`, `"bertCpuDtype": "bf16"` | 87.7 ms 首包，+751 MiB 常驻显存，与大模型/游戏共卡首选 |

### 4. 构建三计划 TensorRT 引擎（可选，仅 CUDA）

```powershell
.\node_modules\.bin\sovitskit.cmd prepare-trt-gpt --config sovitskit.local.json --out .sovitskit/engines/my-voice-gpt
.\node_modules\.bin\sovitskit.cmd prepare-trt-sovits --config sovitskit.local.json --out .sovitskit/engines/my-voice-sovits
```

引擎绑定权重、源码、OS/架构、GPU UUID 与 TensorRT 版本，输出到新目录并经数值校验后才会写入 `validated: true`。详见 [引擎兼容约定](docs/engine-compatibility.md)。

## TypeScript / Node.js SDK

```typescript
import { Session, loadConfig } from 'sovitskit';

const session = await Session.start(await loadConfig('sovitskit.local.json'));
try {
  const controller = new AbortController();
  const stream = session.synthesizeStream(
    { text: '早上好，今天也要打起精神。', language: 'zh', seed: 9001 },
    { signal: controller.signal },
  );
  for await (const { pcm, sampleRate, channels, format, requestId } of stream) {
    // pcm 为调用方持有的 Buffer：单声道 PCM16 (s16le)
    // 按序送入应用音频接收端；需要打断时调用 controller.abort()
  }
  console.log(await stream.completed);
} finally {
  await session.close();
}
```

- `AbortSignal`、迭代器关闭或 `session.cancel()` 仅取消当前请求并保留常驻模型；`session.close()` 关闭整个子进程。
- 每个 `Session` 同一时刻仅执行一个请求，消费队列施加有界背压；`session.synthesize(request, outWav)` 复用同一流式管线写入 WAV 并在取消后清理 `.part` 临时文件。完整契约见 [接口约定](docs/interfaces.md)。

## 本地流式 HTTP 服务

```powershell
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879
```

默认仅绑定 loopback (`127.0.0.1:9879`)，无排队队列（并发返回 `409`）：

- `GET /health`：返回生命周期状态（不可用时 `503`）、忙状态及实际启用的 TRT / PyTorch 模块列表。
- `POST /v1/audio/speech`：接受 OpenAI 风格 `input`（或 `text`）、`response_format: "pcm"`，返回原始单声道 S16LE PCM 流（采样率等元数据在响应头 `x-tts-*` 中）。
- `POST /v1/audio/cancel`：按 `request_id` 取消当前请求；客户端断连也会自动取消。

## 交互式性能对比与实机 Demo（GitHub 源码仓库）

源码仓库内置零依赖的交互式测速面板（不随 npm 包分发），支持直观对比 GPU 档位 A / B 与纯 CPU 指标、显存拆解、波形 A/B 试听，以及调用本机模型进行实时流式合成：

```powershell
npm run build
node demo/server.mjs
# 浏览器打开 http://127.0.0.1:9890（可用 DEMO_PORT、SOVITSKIT_DEMO_CONFIG 与 SOVITSKIT_DEMO_AUDIO_DIR 自定义）
```

## 后端模式总览

| 配置 (`device` / `acceleration`) | 实际推理路径 |
| --- | --- |
| `cpu` / `none` | 纯 CPU（含 G2PW CPU FP32、22 层 BERT BF16/FP32、静态 KV、说话人/ge 缓存），不初始化 CUDA |
| `cuda` / `none` | 普通 PyTorch CUDA FP16，支持流式合成，无需 TRT 引擎 |
| `cuda` / `trt-gpt-sovits` | 标准 TensorRT FP16：单引擎双 Profile `transformer.plan` + `encoder.plan` + 融合 `flow_decoder.plan`；前端文本、参考与边界回退保留 PyTorch |
| `cuda` / `trt-gpt` | 仅 GPT Transformer 走 `transformer.plan`，SoVITS 走 PyTorch CUDA |
| `cuda` / `trt-speaker` / `cuda-graph` | 独立可选项：`trt-speaker` 加速 ERes2NetV2 `forward3`；上游 `cuda-graph` 仅支持非流式模式 |

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [开发者环境搭建](docs/developer-setup.md) | 独立 Python 3.11、CPU / CUDA 12.8 / TRT 配方、离线 wheelhouse、分词预编译件与 3-Plan TRT 构建 |
| [自备模型清单](docs/models.md) | V2ProPlus 权重与辅助模型下载入口、目录布局与格式要求 |
| [接口约定](docs/interfaces.md) | Config 字段表、SDK PCM16 流、取消语义与本地 HTTP 服务契约 |
| [引擎兼容约定](docs/engine-compatibility.md) | 标准 TensorRT 3-Plan 缓存身份、Contract v2 校验、回退与 OOM 生命周期 |
| [性能测量规范](docs/benchmark.md) | 实测对比汇总、指标定义、`bench` 工具与外部 NVML / `nvidia-smi` 显存采样口径 |
| [持久化参考特征缓存](docs/reference-features.md) | 可选跨进程固定参考音频特征缓存 (`referenceFeaturesDirectory`) |
| [本地便携工具](docs/portable-runtime.md) | 可选本地运行时校验与便携启动脚本说明 |
| [0.2.0 发布说明](docs/releases/0.2.0.md) | 0.2.0 更新日志、三计划 TRT 升级说明与实测摘要（历史版本：[0.1.0](docs/releases/0.1.0.md)） |

## 许可证

自有代码采用 **MIT** 许可证；派生自 `GPT-SoVITS_minimal_inference` 的组件保留 **Apache-2.0** 许可证与归属声明。上游 GPT-SoVITS 源码、Python/原生依赖、模型权重与 NVIDIA 组件各自遵循其原始许可条款。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

# SovitsKit

[![npm version](https://img.shields.io/npm/v/sovitskit.svg)](https://www.npmjs.com/package/sovitskit)
[![CI](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml/badge.svg)](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20%26%20Apache--2.0-blue.svg)](THIRD_PARTY_NOTICES.md)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Node%2022%2B-informational.svg)](docs/developer-setup.md)

面向 Windows x64 的 **GPT-SoVITS V2ProPlus** 低延迟流式语音合成工具包，提供 TypeScript SDK、CLI 与独立 loopback HTTP 服务——**零声学量化、严格无损**，覆盖 TensorRT GPU 加速与纯 CPU（0 VRAM）开箱优化。

> 轻量 npm 包仅含 SDK、CLI、HTTP 服务与 Python 桥接/补丁，不含运行环境与模型权重。环境与权重准备见 [详细文档](#文档导航)。

---

## 实测对比（同模型 · 零声学量化）

> 测试环境：RTX 5080 (16 GB) · Ryzen 7 9700X (4 threads) · GPT-SoVITS V2ProPlus（上游 `e91506f`）· `streaming=true` · 同权重同参考音频同种子。数据与内置交互面板 (`demo/data.json`) 完全一致，测量口径见 [性能测量规范](docs/benchmark.md)。

### GPU 加速总览（默认档位 A `68.1 ms` · 极致共卡档位 B `+751 MiB` 显存）

![SovitsKit GPU 性能与显存总览](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-overview.png)

### 显存构成、帕累托前沿与流式体感

![SovitsKit 显存构成与帕累托前沿](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-pareto.png)

### 纯 CPU 对比（无显卡 · 0 VRAM）

![SovitsKit 纯 CPU 性能拆解](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-cpu-overview.png)

| 模式 | 方案 | 暖态首包 (TTFA) | 整句耗时 | 实时倍率 | 常驻显存增量 | 保真度 |
| --- | --- | --- | --- | --- | --- | --- |
| GPU | 官方 GPT-SoVITS (CUDA) | 166.3 ms | 671.3 ms | 7.27× | +3,315 MiB | 基准 |
| GPU | **SovitsKit 默认 · 档位 A** | **68.1 ms** (-59.0%) | **207.9 ms** (-69.0%) | **23.86×** | **+1,414 MiB** (-57.3%) | Log-Mel 0.9991 |
| GPU | **SovitsKit 共卡 · 档位 B** | **87.7 ms** (-47.3%) | **227.3 ms** (-66.1%) | **21.82×** | **+751 MiB** (-77.3%) | 与档位 A 逐位一致 |
| CPU | 官方 GPT-SoVITS (CPU) | 2,041.3 ms | 4,063.2 ms | 1.33× | 0 MiB | 基准 |
| CPU | **SovitsKit 纯 CPU** | **1,595.5 ms** (-21.8%) | **3,186.8 ms** (-21.6%) | **1.69×** | **0 MiB** | 0.9971 (BF16) / 1.0000 (FP32) |

在本地启动交互式对比面板（含实时体感竞赛与本机实测实验室）：

```powershell
npm run demo   # 打开 http://127.0.0.1:9890
```

---

## 快速开始

### 安装与 CLI

```powershell
npm install sovitskit
.\node_modules\.bin\sovitskit.cmd init
.\node_modules\.bin\sovitskit.cmd doctor --config sovitskit.local.json
.\node_modules\.bin\sovitskit.cmd synth --config sovitskit.local.json --text "你好，今天过得怎么样？" --out .sovitskit/outputs/hello.wav --stream
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879
```

### TypeScript / Node.js SDK

```typescript
import { Session, loadConfig } from 'sovitskit';

const session = await Session.start(await loadConfig('sovitskit.local.json'));
try {
  const controller = new AbortController();
  const stream = session.synthesizeStream(
    { text: '早上好，今天也要打起精神。', language: 'zh', seed: 9001 },
    { signal: controller.signal },
  );
  for await (const { pcm, sampleRate } of stream) {
    // 单声道 PCM16 (s16le)；需要打断时调用 controller.abort()
  }
} finally {
  await session.close();
}
```

---

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [开发者环境搭建](docs/developer-setup.md) | 独立 Python 3.11、CPU / CUDA / TensorRT 配方、上游补丁与 3-Plan 引擎构建 |
| [自备模型清单](docs/models.md) | V2ProPlus 权重与辅助模型下载入口及目录布局 |
| [接口约定](docs/interfaces.md) | 全部配置字段（档位 A/B、纯 CPU）、SDK PCM 流、取消语义与本地 HTTP API |
| [引擎兼容约定](docs/engine-compatibility.md) | 三计划 TRT 缓存（`transformer.plan` + `encoder.plan` + `flow_decoder.plan`）、校验与回退 |
| [性能测量规范](docs/benchmark.md) | 实测对比全表、指标定义、`bench` 工具与显存采样口径 |
| [持久化参考特征缓存](docs/reference-features.md) | 跨进程固定参考音频特征缓存 (`referenceFeaturesDirectory`) |
| [本地便携工具](docs/portable-runtime.md) | 可选本地运行时导入、校验与便携启动脚本 |
| [0.2.0 发布说明](docs/releases/0.2.0.md) | 0.2.0 更新日志与升级说明（历史：[0.1.0](docs/releases/0.1.0.md)） |
| [第三方许可声明](THIRD_PARTY_NOTICES.md) | MIT / Apache-2.0 归属、上游补丁修改说明与原生组件许可边界 |

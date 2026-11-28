# SovitsKit

[![npm version](https://img.shields.io/npm/v/sovitskit.svg)](https://www.npmjs.com/package/sovitskit)
[![CI](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml/badge.svg)](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20%26%20Apache--2.0-blue.svg)](THIRD_PARTY_NOTICES.md)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Node%2022%2B-informational.svg)](docs/developer-setup.md)

面向 Windows x64 的 **GPT-SoVITS V2ProPlus** 低延迟流式语音合成工具包，提供 TypeScript SDK、CLI 与独立 loopback HTTP 服务——**零声学量化（FP16 TensorRT）**，覆盖单引擎双 Profile TRT GPU 加速与纯 CPU（0 VRAM）开箱优化。

> 轻量 npm 包仅含 SDK、CLI、HTTP 服务与 Python 桥接/补丁，不含 Python 运行环境、模型权重或 `demo/` 面板。详见 [文档导航](#文档导航)。

---

## 历史实测对比（同模型 · 零声学量化）

> 单机环境：RTX 5080 (16 GB) · Ryzen 7 9700X (4 threads) · GPT-SoVITS V2ProPlus（上游 `e91506f`）· `streaming=true` · `seed=9001`。显存增量为单机空闲基线下的整卡 `nvidia-smi` 实测值（未与其他 GPU 应用并发实测）；所有首包分位数均按线性插值直接复算，脱敏原始样本与 PCM SHA-256 见 [benchmark-evidence-0.2.0.json](docs/benchmark-evidence-0.2.0.json)，口径见 [性能测量规范](docs/benchmark.md)。

### GPU 加速总览（档位 A `68.1 ms` · 低显存档位 B 暖态 `+751 MiB` / 峰值 `+1,132 MiB`）

![SovitsKit GPU 性能与显存总览](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-overview.png)

### 显存估算构成、帕累托前沿与历史耗时示意回放

![SovitsKit 显存构成与帕累托前沿](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-pareto.png)

### 纯 CPU 对比（无显卡 · 0 VRAM）

![SovitsKit 纯 CPU 性能拆解](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-cpu-overview.png)

| 模式 | 方案 | 暖态首包 (TTFA P50 / P95) | 整句耗时 | 实时倍率 | 暖态 / 峰值显存 Δ (NVML) | 音频一致性说明（已测样本） |
| --- | --- | --- | --- | --- | --- | --- |
| GPU | 官方 GPT-SoVITS (CUDA, `n=100`) | 166.3 / 192.4 ms | 671.3 ms | 7.27× | +3,152 / +3,315 MiB | 基准 (`9c04f515`) |
| GPU | **SovitsKit 默认 · 档位 A (`n=20`)** | **68.1 / 74.8 ms** (-59.1%) | **207.9 ms** (-69.0%) | **23.86×** | **+1,414** / +2,009 MiB | Log-Mel 0.9991 vs 官方（非逐位一致）；32/32 自一致 |
| GPU | **SovitsKit 低显存 · 档位 B (`n=20`)** | **87.7 / 91.1 ms** (-47.3%) | **227.3 ms** (-66.1%) | **21.82×** | **+751** / +1,132 MiB | Log-Mel 0.9991 vs 官方；已测 32+3 样本同 A 一致 |
| CPU | 官方 GPT-SoVITS (CPU) | 2,041.3 ms | 4,063.2 ms | 1.33× | 0 MiB | 基准 (`d49c8de9`) |
| CPU | **SovitsKit 纯 CPU** | **1,595.5 ms** (-21.8%) | **3,186.8 ms** (-21.6%) | **1.69×** | **0 MiB** | 相关系数 0.9971 (BF16) / 1.0000 (FP32 相关) |

在源码仓库中运行本地面板（区分「历史快照回放」与需配置本机运行时的「Live Lab 实时合成」；仓库不含试听 WAV，npm 包不含面板）：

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
| [原始脱敏实测数据](docs/benchmark-evidence-0.2.0.json) | 可直接复算的原始样本数组、NVML 显存里程碑与 PCM SHA-256 哈希 |
| [持久化参考特征缓存](docs/reference-features.md) | 跨进程固定参考音频特征缓存 (`referenceFeaturesDirectory`) |
| [本地便携工具](docs/portable-runtime.md) | 可选本地运行时导入、校验与便携启动脚本 |
| [0.2.0 发布说明](docs/releases/0.2.0.md) | 0.2.0 更新日志与升级说明（历史：[0.1.0](docs/releases/0.1.0.md)） |
| [第三方许可声明](THIRD_PARTY_NOTICES.md) | MIT / Apache-2.0 归属、上游补丁修改说明与原生组件许可边界 |

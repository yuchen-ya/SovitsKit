# SovitsKit

[![npm version](https://img.shields.io/npm/v/sovitskit.svg)](https://www.npmjs.com/package/sovitskit)
[![CI](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml/badge.svg)](https://github.com/yuchen-ya/SovitsKit/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20%26%20Apache--2.0-blue.svg)](THIRD_PARTY_NOTICES.md)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Node%2022%2B-informational.svg)](docs/developer-setup.md)

面向 Windows x64 的 **GPT-SoVITS V2ProPlus** 低延迟流式语音合成工具包，提供 TypeScript SDK、CLI 与可守护的独立 loopback HTTP 服务——**零声学量化**，覆盖 **TensorRT 独显**、**Zero-PyTorch 核显原生（0 独显）** 与 **纯 CPU（0 VRAM）** 全栈加速。

> 轻量 npm 包仅含 SDK、CLI、HTTP 服务、守护脚本与 Python 桥接/补丁，不含运行环境、编译 DLL、模型权重或 `demo/` 面板。详见 [文档导航](#文档导航)。

---

## 历史实测对比（同模型 · 零声学量化）

> 单机环境：RTX 5080 (16 GB) · Ryzen 7 9700X (4 threads · 内置 2-CU AMD 核显) · GPT-SoVITS V2ProPlus（上游 `e91506f`）· `streaming=true` · `seed=9001`。所有分位数均按线性插值直接复算，脱敏原始样本与 PCM SHA-256 见 [benchmark-evidence-0.3.0.json](docs/benchmark-evidence-0.3.0.json)，口径见 [性能测量规范](docs/benchmark.md)。

### GPU 加速总览（档位 A `68.1 ms` · 低显存档位 B 暖态 `+751 MiB` / 峰值 `+1,132 MiB`）

![SovitsKit GPU 性能与显存总览](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-overview.png)

### 核显原生 · Zero-PyTorch（`284.2 ms` 首包 · `5.24×` 实时 · `0 MiB` 独显 · `2.44 GiB` RSS）

![SovitsKit 核显原生 Zero-PyTorch 总览](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-igpu-overview.png)

### 显存估算构成、帕累托前沿与纯 CPU（0 VRAM）对比

![SovitsKit 显存构成与帕累托前沿](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-gpu-pareto.png)

![SovitsKit 纯 CPU 性能拆解](https://raw.githubusercontent.com/yuchen-ya/SovitsKit/main/docs/assets/demo-cpu-overview.png)

| 模式 | 方案 | 暖态首包 (TTFA P50 / P95) | 整句耗时 | 实时倍率 | 显存 / 内存占用 | 音频一致性说明（已测样本） |
| --- | --- | --- | --- | --- | --- | --- |
| GPU | 官方 GPT-SoVITS (CUDA, `n=100`) | 166.3 / 192.4 ms | 671.3 ms | 7.27× | +3,152 / +3,315 MiB 独显 | 基准 (`9c04f515`) |
| GPU | **SovitsKit 默认 · 档位 A (`n=20`)** | **68.1 / 74.8 ms** (-59.1%) | **207.9 ms** (-69.0%) | **23.86×** | **+1,414** / +2,009 MiB 独显 | Log-Mel 0.9991 vs 官方；32/32 自一致 |
| GPU | **SovitsKit 低显存 · 档位 B (`n=20`)** | **87.7 / 91.1 ms** (-47.3%) | **227.3 ms** (-66.1%) | **21.82×** | **+751** / +1,132 MiB 独显 | Log-Mel 0.9991 vs 官方；已测样本同 A 一致 |
| iGPU | **SovitsKit 核显原生 · BF16 (`n=9`)** | **284.2 / 292.8 ms** | **976.2 ms** | **5.24×** | **0 MiB 独显** · 175 MiB 核显 · 2.44 GiB RSS | 相对 SoVITS F32 Log-Mel 0.99994 (`d746fc41`) |
| iGPU | **SovitsKit 核显原生 · SoVITS F32 (`n=9`)** | **318.9 / 321.6 ms** | **1,139.3 ms** | **4.49×** | **0 MiB 独显** · 175 MiB 核显 · 2.61 GiB RSS | SoVITS FP32 基准 (`d54be9a6`, BERT BF16) |
| CPU | 官方 GPT-SoVITS (CPU, `n=4`) | 1,946.2 / 2,029.2 ms | 4,063.2 ms | 1.33× | 0 MiB 显存 · 4.35 GiB RSS | 基准 (`d49c8de9`) |
| CPU | **SovitsKit 纯 CPU (`n=4`)** | **1,595.5 / 1,713.9 ms** (-18.0%) | **3,186.8 ms** (-21.6%) | **1.69×** | **0 MiB** 显存 · 4.18 GiB RSS | 相关系数 0.9971 (BF16) / 1.0000 (FP32 相关) |

在源码仓库中运行本地面板（区分「历史快照回放」与需配置本机运行时的「Live Lab 实时合成」；仓库不含试听 WAV，对比试听需自行生成或放入本地 WAV，npm 包不含面板）：

```powershell
npm run demo   # 打开 http://127.0.0.1:9890
```

---

## 快速开始

### 安装、CLI 与后台守护服务

```powershell
npm install sovitskit
.\node_modules\.bin\sovitskit.cmd init
.\node_modules\.bin\sovitskit.cmd doctor --config sovitskit.local.json
.\node_modules\.bin\sovitskit.cmd synth --config sovitskit.local.json --text "你好，今天过得怎么样？" --out .sovitskit/outputs/hello.wav --stream
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879 --supervised --warmup --busy-policy preempt
# 可选：注册为 Windows 无窗口后台自启服务
powershell -File .\node_modules\sovitskit\scripts\service-windows.ps1 install -ConfigPath .\sovitskit.local.json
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
| [开发者环境搭建](docs/developer-setup.md) | 独立 Python 3.11、CPU / CUDA / TRT / **Zero-PyTorch 核显原生** 配方与 Windows 后台服务 |
| [自备模型清单](docs/models.md) | V2ProPlus 权重与辅助模型下载入口及目录布局 |
| [接口约定](docs/interfaces.md) | 全部配置字段（GPU 档位 A/B、核显 `ggml-ov-native`、纯 CPU）、`SupervisedSession` 与 HTTP API |
| [引擎兼容约定](docs/engine-compatibility.md) | 三计划 TRT 缓存、GGML Vulkan GPT 与 OpenVINO 缓存校验与安全回退 |
| [性能测量规范](docs/benchmark.md) | GPU / iGPU / CPU 实测全表、指标定义、`bench` 工具与显存/内存采样口径 |
| [原始脱敏实测数据](docs/benchmark-evidence-0.3.0.json) | 可直接复算的原始样本数组、NVML/RSS 里程碑与 PCM SHA-256 哈希 |
| [持久化参考特征缓存](docs/reference-features.md) | 跨进程固定参考音频特征缓存 (`referenceFeaturesDirectory`) |
| [本地便携工具](docs/portable-runtime.md) | 可选本地运行时导入、校验与便携启动脚本 |
| [0.3.1 发布说明](docs/releases/0.3.1.md) | 0.3.1 npm 消费端服务与核显源码打包修复（历史：[0.3.0](docs/releases/0.3.0.md) / [0.2.0](docs/releases/0.2.0.md) / [0.1.0](docs/releases/0.1.0.md)） |
| [第三方许可声明](THIRD_PARTY_NOTICES.md) | MIT / Apache-2.0 归属、`ggml` / OpenVINO / 上游补丁修改说明与许可边界 |

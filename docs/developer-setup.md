# 开发者自建与集成

SovitsKit 面向将 TTS 集成到自有应用的 Windows x64 开发者。npm 代码包不包含模型权重、Python 解释器、CUDA、TensorRT 或 FFmpeg 二进制；SDK、CLI 与本地服务共用用户自行准备的 Python 环境。

## 1. 构建或安装代码包

<a id="runtime-zip"></a>

### 使用完整预编译环境（可选）

适用于已取得 `sovitskit-0.2.0-win-x64-cpu.zip` 或 `sovitskit-0.2.0-win-x64-cuda128.zip`（或对应版本运行包）的开发者（公开附件以同版本发布说明为准）。CPU 包内置 CPU 版 Torch；普通 CUDA 包内置 Torch cu128、cuDNN 与含 RTX 50 原生内核的 ORT GPU（需本机已有兼容 NVIDIA 驱动）。两包均自带 Node、CPython、固定上游源码与 CLI。

1. 确认 Windows 10/11 x64 已安装 [Microsoft Visual C++ v14 x64 运行库 14.51+](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)，将 ZIP 解压至新的短路径空目录（大文件建议用 Windows 自带 `tar.exe -xf <包名>.zip -C <空目录>`）。
2. 按 [自备模型清单](models.md) 手动下载权重：将 G2PW、说话人编码器与语言识别模型放入包内 `state/runtimes/gpt-sovits/source/` 对应的 `GPT_SoVITS/...` 子路径；GPT、SoVITS、BERT、HuBERT 与参考 WAV 可放在任意目录。
3. 编辑包根目录 `sovitskit.local.json` 中的 `models`、`reference.audio`、`reference.text`（相对路径基于该文件目录解析）。
4. 运行验证与服务（应用 SDK 也可直接将同一配置文件传给 `loadConfig`）：

```powershell
.\sovitskit.cmd doctor
.\sovitskit.cmd synth --text "你好，今天过得怎么样？" --out hello.wav --stream
.\sovitskit.cmd serve --port 9879
```

### 从源码构建轻量代码包

前置：Windows x64、Node.js 22+（无需 C++ Node binding）。

```powershell
npm ci
npm test
npm run check:package
npm pack
```

`prepack` 会自动编译 TypeScript。`check:package` 在无 `dist/` 的临时目录中重新打包并离线安装自产 tarball，校验 ESM、CLI 与 TypeScript 类型消费（不下载外部依赖，不加载语音模型）。本地消费可执行 `npm install ./sovitskit-0.2.0.tgz`。

执行后续准备命令前，先在你的应用目录定位 SovitsKit 包目录（后续命令都在应用目录运行，私有状态写入应用目录 `.sovitskit/`）：

```powershell
$kit = (Resolve-Path './node_modules/sovitskit').Path
# 若直接从 SovitsKit 源码仓库运行：
# $kit = (Get-Location).Path
```

## 2. 准备独立 Python 3.11 环境

参考基线为 **Windows x64 / CPython 3.11.18**（或同 3.11 分支更新安全补丁；已发布哈希锁均针对 `cp311` ABI）。参考依赖组合：Torch / torchaudio `2.9.1`、`transformers 4.50.0`、`numpy 1.26.4`、`onnxruntime 1.23.2`（TRT 可选）。直接推理依赖列在 `requirements/runtime-zh.txt`（不含 WebUI 与训练入口），请勿与上游完整 `requirements.txt` 混装。

创建全新的独立 Python 3.11 环境（构建 `jieba_fast` 需要完整开发发行版，含 `include/Python.h` 与 `libs/python311.lib`）：

```powershell
# 方式 A：venv
py -3.11 -m venv .sovitskit/runtimes/dev
$python = Join-Path (Resolve-Path .sovitskit/runtimes/dev) "Scripts/python.exe"

# 方式 B：conda-forge（准备完成后运行时不再依赖 conda）
# conda create --prefix .sovitskit/runtimes/dev --override-channels -c conda-forge python=3.11.18 pip=26.2.1
# $python = (Resolve-Path .sovitskit/runtimes/dev/python.exe).Path

& $python -c "import sys; assert sys.version_info[:2] == (3, 11) and sys.version_info[:3] >= (3, 11, 18); print(sys.version)"
```

### 方式 2A：在线按 Profile 安装

在具备 x64 MSVC 工具链（参考 VS 2022 / MSVC 14.44）的 Developer PowerShell 中，先安装构建工具，再选择 **CPU** 或 **CUDA 12.8** 之一（不要混装进同一环境）：

```powershell
& $python -m pip install -r "$kit/requirements/build.txt"

# CPU-only：
& $python -m pip install --no-deps torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install --index-url https://pypi.org/simple -r "$kit/requirements/cpu.txt"

# 或普通 CUDA 12.8（与 CPU 环境分开准备）：
& $python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install --index-url https://pypi.org/simple -r "$kit/requirements/cuda128.txt"

# 可选：在 CUDA 12.8 环境上增加标准 TensorRT 10.x 构建/运行依赖：
& $python -m pip install --index-url https://pypi.org/simple -r "$kit/requirements/trt-cu13.txt"
```

> **RTX 50 系列普通 CUDA 说明**：若需要 G2PW 在 GPU 上运行（`g2pwDevice: "cuda"`），可用 `requirements/ort-rtx50-cu128.txt` 单独替换含 `sm_120a` 原生内核的微软 CUDA 12.8 ORT wheel：
> ```powershell
> & $python -m pip install --no-deps --force-reinstall --require-hashes -r "$kit/requirements/ort-rtx50-cu128.txt"
> ```
> 默认配置 `g2pwDevice: "cpu"` 在 CPU 上无损运行 G2PW 并节省 ~1.18 GiB 显存，通常无需更换 ORT GPU wheel。

### 方式 2B：使用固定哈希清单离线安装

代码包内置显式取件工具 `scripts/fetch-inputs.mjs`，按 `requirements/cpu-inputs.sources.json` 与 `gpu-inputs.sources.json` 校验 URL 与 SHA-256（支持 `--ca-bundle`、绝不自动执行、绝不下载模型）：

```powershell
# 查看 cpu / cuda128 / trt-cu13 任一 profile 的下载计划与真实字节数
node "$kit/scripts/fetch-inputs.mjs" --profile cpu --out .sovitskit/wheelhouse
# 确认后显式授权下载（CUDA/TRT 请按计划字节数调大 --max-download-bytes；Torch cu128 ~2.86 GB，TRT libs ~1.91 GB）
node "$kit/scripts/fetch-inputs.mjs" --profile cpu --out .sovitskit/wheelhouse --download --max-download-bytes 400000000

# 在具备 x64 MSVC 的 Developer PowerShell 中离线哈希安装
& $python -m pip install --no-index --require-hashes --find-links .sovitskit/wheelhouse -r "$kit/requirements/build-inputs.lock.txt"
& $python -m pip install --no-index --require-hashes --no-build-isolation --find-links .sovitskit/wheelhouse -r "$kit/requirements/cpu-inputs.lock.txt"
# CUDA / TRT 分别替换为 cuda128-inputs.lock.txt 或 trt-cu13-inputs.lock.txt
& $python -m pip check
```

原生依赖说明：
- **WAV 参考音频解码**：使用带 Windows `libsndfile` 的平台版 `SoundFile 0.13.1` wheel，常规 WAV 路径无需单独安装 FFmpeg 或 TorchCodec。
- **运行库与驱动**：Windows 需安装 [Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)；CPU 模式不要求 NVIDIA 驱动；CUDA / TRT 模式需要兼容驱动，无需预装完整 CUDA Toolkit / `nvcc`。详见 `requirements/README.md`。

## 3. 准备固定上游源码与自备模型

```powershell
if (-not (Test-Path ./sovitskit.local.json)) { node "$kit/dist/cli.js" init }
git clone --filter=blob:none --no-checkout https://github.com/RVC-Boss/GPT-SoVITS .sovitskit/checkouts/GPT-SoVITS
git -C .sovitskit/checkouts/GPT-SoVITS checkout --detach e91506f1fba265e1841617c3042a1573206a7351
& "$kit/scripts/prepare-runtime.ps1" -SourceCheckout ./.sovitskit/checkouts/GPT-SoVITS -AssetsRoot ./.sovitskit/assets -StateDir ./.sovitskit
```

`prepare-runtime.ps1` 会导出精确提交 `e91506f1fba265e1841617c3042a1573206a7351` 的专用副本，复制自备 G2PW / ERes2NetV2 / fastText 资产，并通过 `scripts/apply-upstream-patch.py` **自动应用随包附带的 `patches/gpt-sovits-e91506f1.patch`**（零外部依赖、幂等，覆盖 `AR/models/{t2s_model,utils}.py`、`module/models.py`、`text/g2pw/onnx_api.py` 与 `TTS_infer_pack/{TTS,TextPreprocessor}.py`，启用融合 SoVITS TRT 钩子、22 层 BERT 无损剪枝、档位 B CPU 异步预取、延迟上卡与纯 CPU 静态 KV 缓存）。

按 [自备模型清单](models.md) 编辑 `sovitskit.local.json`（填入 `python`、`models.*`、`reference.*`），然后执行三层校验：

```powershell
# 1. 包布局预检（不导入 Torch、不探测 GPU；可选 cpu / cuda128 / trt-cu13）
& $python -I -B "$kit/python/check_environment.py" --profile cpu
# 2. 文件与资产检查
node "$kit/dist/cli.js" doctor --config sovitskit.local.json
# 3. 真实流式推理与本地服务
node "$kit/dist/cli.js" synth --config sovitskit.local.json --text "早上好。" --out .sovitskit/outputs/hello.wav --stream
node "$kit/dist/cli.js" serve --config sovitskit.local.json --port 9879
```

> 使用 npm 安装时，将上述 `node "$kit/dist/cli.js"` 替换为 `.\node_modules\.bin\sovitskit.cmd`，切勿将模型或缓存写入 `node_modules`。

## 4. 构建三计划（3-Plan）TensorRT 引擎（仅 CUDA）

完成 `trt-cu13` 环境、固定源码与模型配置，并将配置中的 `device` 设为 `"cuda"` 后，向**未存在的新目录**导出并验证引擎（无需 C++ Node binding 或手工捕获张量）：

```powershell
.\node_modules\.bin\sovitskit.cmd prepare-trt-gpt --config sovitskit.local.json --out .sovitskit/engines/my-model-gpt
.\node_modules\.bin\sovitskit.cmd prepare-trt-sovits --config sovitskit.local.json --out .sovitskit/engines/my-model-sovits
```

- `prepare-trt-gpt`：导出单引擎双 Profile FP16 `transformer.plan`（`unified-dual-profile-transformer-v3`，Profile 0 静态步进 + Profile 1 动态 Prefill，支持 24 层 / 512 维 / batch 1 / Prefill 16–511 tokens / KV 容量 512），与 PyTorch 数值比对通过后写入 `validated: true`。
- `prepare-trt-sovits`：基于自备参考音频/文本做一次校准，导出 `encoder.plan`（16–512 帧、1–256 音素、语速 1）与融合 `flow_decoder.plan`（`sovits-streaming-cores-v2`，8–160 帧；超过 160 帧的分片自动无损回退 PyTorch），数值校验通过后写入 `validated: true`。
- 若导出失败，请保留失败目录用于排查，并更换新输出目录重试，切勿覆盖或使用未通过校验的目录。

在 `sovitskit.local.json` 中合并以下字段即可启用：

```json
{
  "device": "cuda",
  "acceleration": "trt-gpt-sovits",
  "g2pwDevice": "cpu",
  "bertDevice": "cuda",
  "bertCpuDtype": "bf16",
  "cacheSpeaker": true,
  "trtGptDirectory": ".sovitskit/engines/my-model-gpt",
  "trtSovitsDirectory": ".sovitskit/engines/my-model-sovits"
}
```

- **档位 A（默认极速）**：保持 `"bertDevice": "cuda"`（68.1 ms 暖首包，+1,414 MiB 单机暖态显存）。
- **档位 B（低显存档位）**：仅将 `"bertDevice"` 改为 `"cpu"`（87.7 ms 暖首包，+751 MiB 单机暖态显存 / +1,132 MiB 峰值，多句自动启用后台异步预取）。

构建采用 FP16、`builder_optimization_level = 5`、512 MiB workspace，不启用跨版本/跨卡兼容；详见 [引擎兼容约定](engine-compatibility.md)。

## 5. 核显原生 Zero-PyTorch 环境与 Windows 后台服务（0.3.0）

适用于无独显或不希望占用独显显存的 Windows 主机（如 AMD/Intel 核显）：

1. **构建原生 GGML-Vulkan GPT 桥接 DLL**（需 MSVC x64 与自备 `ggml.dll` / `ggml-base.dll` / `ggml-vulkan.dll` / `ggml-cpu-*.dll`，如来自官方 `llama.cpp` Vulkan 发行版；脚本会自动编译并将 `sovitskit_ggml_gpt.dll` 安装到 `-GgmlBinDir`，且在 npm 安装场景下不会向 `node_modules` 写入构建产物）：
   ```powershell
   powershell -File "$kit/native/ggml_gpt/build.ps1" -GgmlBinDir .sovitskit/runtimes/ggml-vulkan/bin
   ```
2. **一次性导出核显原生资产**（在装有 `requirements/igpu.txt` 的构建环境中执行一次，生成 `ggml-gpt/`、`ov-sovits/`、`ov-frontend/` 与 `reference/`）：
   ```powershell
   .\node_modules\.bin\sovitskit.cmd prepare-igpu-native --config sovitskit.local.json --out .sovitskit/engines/my-voice-igpu
   ```
3. **准备轻量 Zero-PyTorch 运行环境**（仅 7 个依赖包，无需 `torch` / `transformers` / `onnxruntime`；在具备 x64 MSVC 的 Developer PowerShell 中安装以编译 `jieba_fast`，亦可用第 2 节的 `conda-forge` 独立环境）：
   ```powershell
   py -3.11 -m venv .sovitskit/runtimes/igpu-native
   .\.sovitskit\runtimes\igpu-native\Scripts\python.exe -m pip install -r "$kit/requirements/build.txt"
   .\.sovitskit\runtimes\igpu-native\Scripts\python.exe -m pip install -r "$kit/requirements/igpu-native.txt"
   ```
4. **配置 `device: "igpu"`, `acceleration: "ggml-ov-native"`**（填入 `ggmlGptDirectory`、`ggmlBinDirectory`、`ovSovitsDirectory`、`ovFrontendDirectory`、`referenceNativePath`），可用 `ovSovitsPrecision: "bf16"`（默认推荐，`284 ms` 首包 / `5.24×` 实时）或 `"f32"`（SoVITS FP32 参考）。
5. **注册为 Windows 无窗口常驻后台服务（可选，适用于所有后端）**：
   ```powershell
   powershell -File "$kit/scripts/service-windows.ps1" install -ConfigPath .\sovitskit.local.json -BusyPolicy preempt
   powershell -File "$kit/scripts/service-windows.ps1" start
   powershell -File "$kit/scripts/service-windows.ps1" status
   ```
   - 所有服务状态（`service-launcher.vbs`、`service-install.json`、`logs\service.log`、`service.control.json`）均写入应用目录 `.sovitskit/`（绝不写入 `node_modules`），`install` 持久化全部参数后，后续 `start` / `stop` / `restart` / `status` / `logs` / `uninstall` 无需重复传参。
   - 默认 `-AutostartMode auto`：管理员权限下注册 `AtLogOn` 计划任务；普通非管理员权限下自动降级为当前用户 Windows 启动目录（`Startup`）无窗口快捷方式（也可显式指定 `-AutostartMode task` 或 `-AutostartMode startup`）。

### 核显首次启动调优

使用 `ggml-ov-native` 和核显解码时，首次启动会在本地试跑，结束后才发送 `ready`。每种组合先预热一次，再合成两种长度的固定中文短句，不播放、不写出语音。请为首次启动留出几十秒，尤其是 OpenVINO 还没有编译缓存时。显式选择 `ggmlDevice: "cpu"` 的配置沿用手动设置。

| `autoTune` | 选择方式 |
|---|---|
| `"eco"`（默认） | 比较每生成一秒声音消耗的进程 CPU 时间。在最低值的 5% 以内优先使用更少的线程，再比较 CPU 时间和首包延迟 |
| `"balanced"` | 用各自的最小值归一化 CPU 用时与首包延迟，选择两项之和最小的组合 |
| `"latency"` | 优先缩短首包等待 |
| `false` | 跳过试跑和调优缓存，按配置中的设备、线程、分块参数执行 |

自动档固定在 Vulkan 核显逐步解码。它先枚举物理设备，限定 GGML 只使用核显。没有符合条件的核显会报错。预填充比较核显和 CPU（要求有可用的预填充权重）。声学模型默认在 CPU 运行。若 Intel 核显也被 OpenVINO 确认为集成设备，还会试跑其 FP32 声学图。其他厂商的 OpenCL 声学路径未通过通用性验证，不纳入自动候选。

自动档会覆盖 `gptPrefillDevice` 和 `ovSovitsDevice`。线程上限取 `ovThreads`（未设时用 `threads`）、进程可用逻辑处理器数和 8 中的最小值。保留指定的 `fixedChunkFrames`，省略时比较 18 和 24 帧。分块和预填充位置都可能改变音频。调优时排除实时系数大于等于 1 或播放缓冲耗尽的组合。若所有组合都不达标，使用本轮的临时结果并返回 `limited`，下次重新试跑。

三档结果共用 `stateDir/cache/igpu-tuning/<标识>.json`，与 OpenVINO 编译缓存分开。原配置文件保持不变。更换核显、驱动、CPU、可用核心、模型、参考音频或相关设置会重新测。通过 `session.runtimeInfo.autoTune` 查看档位、状态、耗时、所选设置和本地文件路径。只删除该路径指向的调优文件即可在下次启动时重测。`/health` 的 `backend.autoTune` 提供不含文件路径的摘要。

### 流式播放动态调度

核显自动档默认启用 `dynamicScheduling`，可设为 `false` 单独关闭。使用 `autoTune: false` 手动固定设备时，可显式设 `dynamicScheduling: true`。核显自动档开启流水线并省略 `fixedChunkFrames` 时，实时首句先输出 6、6、12 帧，再恢复校准选定的 18 或 24 帧。首包保护只估算后续解码和声学渲染的耗时。裁剪句首静音时会留出下一块的生成与播放余量。分块可能改变音频接缝，显式指定块长可保留固定切分。写 WAV 和非流式请求跳过播放保护。

当第一块生成较慢时，核显会在声学模型渲染第一块期间提前准备下一块语义。SDK 根据生成速度和上一句的供音余量，将第一块的保护计时器设为 0 至 450 毫秒。渐进分块会在第一块生成期间采样整机 CPU 占用，达到 95% 时用足保护窗口。后续两块到齐、短句结束或取消时提前结束等待。系统忙时计时器回调可能略晚。Windows 下只提高当前核显提交线程一级优先级。启用 `pipelineOverlap` 时，播放余量高于 1.8 秒且推理足够快会错开两个阶段。低于 1.2 秒或推理耗时上升会恢复并行。推理长期慢于播放时仍可能断音。

SDK 默认按首块交付即播放估算缓冲。HTTP 无法得知远端播放进度。若播放器能取得真实队列时长，可在每次添加 PCM 后调用 `stream.reportBufferedMs?.(毫秒数)`。该值包括刚加入的音频，必须为非负有限数。每次请求独立计算。通过 `session.runtimeInfo.dynamicScheduling` 和 `/health` 的同名后端字段确认开关，通过 `stream.completed` 返回的 `profile` 查看首包保护时长、最小余量和可能断音的次数。

### 可选的 Q8_0 原生 GPT

使用本版本的 `build.ps1` 重新编译桥接 DLL 后，可在轻量运行环境中把已验证的 F16 GPT 转换到一个新目录。转换器会在核显上对照原始权重检查预填充和连续三步解码。仅用 CPU 验证时追加 `--device cpu`。

```powershell
$voice = ".sovitskit/engines/my-voice-igpu"
.\.sovitskit\runtimes\igpu-native\Scripts\python.exe "$kit/python/quantize_ggml_gpt.py" "$voice/ggml-gpt" "$voice/ggml-gpt-q8" --ggml-bin .sovitskit/runtimes/ggml-vulkan/bin
```

将配置副本的 `ggmlGptDirectory` 指向新目录，`ggmlBinDirectory` 指向新版 DLL。GGSV v2 采用 Q8_0 保存四个投影矩阵，保留 F32 偏置和归一化参数。设置 `gptPrefillDevice` 为 `"cpu"` 后，OpenVINO 直接从同一份权重构建预填充图，最后一层仅计算末位置的注意力输出和前馈网络，所有位置的键值都交给 GGML。无需复制 `prefill.onnx`。两种后端各自分配运行内存。

若希望核显负责逐步解码，使用 `ggmlDevice: "igpu"`。在 CPU 较强的机器上也可试 `ggmlDevice: "cpu"`，原生工作进程在未指定 `KMP_BLOCKTIME` 时将它设为 1 ms，以减少 OpenMP 在等待期间与 OpenVINO 的竞争。

流式首包可单独试用 `fixedChunkFrames: 18` 或 `21`。它会对所有子句按固定帧数切块，可能改变停顿、衔接和发音。量化也可能改变采样结果。请用自己的文本和参考音频试听。切回原配置并设 `autoTune: false` 即可恢复 F16 和原切分策略。

### 可选的 SoVITS 多相上采样

对于 `ggml-ov-native`，可以从已验证的原始 `ov-sovits` 目录生成独立的声学模型。这个转换与 GPT 权重格式无关。请为每个声学模型指定一个尚不存在的输出目录。

```powershell
$voice = ".sovitskit/engines/my-voice-igpu"
.\.sovitskit\runtimes\igpu-native\Scripts\python.exe "$kit/python/optimize_ov_sovits.py" "$voice/ov-sovits" "$voice/ov-sovits-ir"
```

转换器把声码器每层步长为 S 的转置卷积分解成 S 组普通卷积输出，按原采样顺序交错排列后裁掉两端的填充。编码器和流模型保留原计算结构。OpenVINO IR 使用 FP16 压缩权重，写入清单前用 FP32 对比新旧图在两种长度下的输出。浮点舍入可能改变波形，部署前应使用实际参考音频和运行精度试听。

把配置副本的 `ovSovitsDirectory` 指向新目录即可。手动对比时可设 `autoTune: false`、`ggmlDevice: "igpu"`、`gptPrefillDevice: "cpu"`、`ovSovitsDevice: "cpu"` 和 `ovThreads: 4`。若更重视减少 CPU 工作量，也可将预填充交给核显。该设置可能增加首包等待。更改 `ovThreads` 会同时影响文本前端、CPU 预填充和声学推理。

<a id="prebuilt-wheels"></a>

## 6. 可选预编译中文分词件（免 MSVC 编译）

选择 CPU 或普通 CUDA 时，可用配套中文分词 wheel 附件（如 `sovitskit-0.1.0-zh-wheels-cp311-win_amd64.zip` 或同 ABI 版本附件）跳过本地 MSVC 编译。附件含本机构建的 `jieba_fast` 原生扩展、精简纯 Python `jieba 0.42.1+sovitskit.1`（保留词典、HMM 与词性标注，移除可选 Paddle LAC）、来源与依赖锁：

```powershell
$kit = (Resolve-Path ./node_modules/sovitskit).Path
py -3.11 -m venv .sovitskit/runtime
$python = (Resolve-Path .sovitskit/runtime/Scripts/python.exe).Path
$profile = 'cpu'  # 普通 CUDA 改为 'cuda128' 并使用独立环境
$wheels = '.sovitskit/prebuilt'
$house = ".sovitskit/wheelhouse-$profile"

Expand-Archive ./sovitskit-*-zh-wheels-cp311-win_amd64.zip -DestinationPath $wheels
$plan = node "$kit/scripts/fetch-inputs.mjs" --profile $profile --out $house | ConvertFrom-Json
node "$kit/scripts/fetch-inputs.mjs" --profile $profile --out $house --download --max-download-bytes $plan.downloadBytes
& $python -m pip install --only-binary=:all: --no-index --require-hashes --find-links $house --find-links $wheels -r "$wheels/$profile-wheels.lock.txt"
& $python -m pip check
```

完成后按第 3 节准备上游源码与模型即可。

### 维护者复建附件参考

- 复建分词附件：`python scripts/build-frontend-wheels.py <WHEELHOUSE> <NEW_OUTPUT.zip>`（需 CPython 3.11 x64 + MSVC + CPU wheelhouse）。
- 装配完整运行 ZIP：`python scripts/build-runtime-zip.py --help`（使用 conda-forge CPython 3.11.18、固定提交 GPT-SoVITS、wheelhouse、分词附件、官方 Node 22 x64 ZIP、SDK TGZ，以及 `--system-vc` / `--intel-openmp` / `--sndfile-*` / `--soxr-*` 参数；组件清单写入包内 `runtime-components.json`）。

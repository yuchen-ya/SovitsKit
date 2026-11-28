# 自备模型清单（V2ProPlus / Windows x64）

SovitsKit **不分发、不自动下载**模型权重、声线或参考音频。`scripts/prepare-runtime.ps1` 仅将你显式指定的本地资产复制到私有状态目录。请仅加载来源可信的 PyTorch checkpoint。

## 1. 手动下载入口

初次试用可使用通用 V2ProPlus 基础权重（已有配套微调声线时，将前两项替换为自有权重）。魔搭主目录：[GPT-SoVITS-Pretrained](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/files)，对应固定上游 `e91506f` 的 `v2ProPlus` 配置。

| 配置字段或本地子路径 | 推荐下载入口（魔搭） |
| --- | --- |
| `models.gpt` | [s1v3.ckpt](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/pretrained_models/s1v3.ckpt) |
| `models.sovits` | [s2Gv2ProPlus.pth](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/pretrained_models/v2Pro/s2Gv2ProPlus.pth) |
| `models.bert` | 完整目录：[chinese-roberta-wwm-ext-large](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/files?path=pretrained_models%2Fchinese-roberta-wwm-ext-large) |
| `models.hubert` | 完整目录：[chinese-hubert-base](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/files?path=pretrained_models%2Fchinese-hubert-base) |
| `GPT_SoVITS/text/G2PWModel/` | 解压并将含 `g2pW.onnx` 的目录命名为 `G2PWModel`：[G2PWModel.zip](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/G2PWModel.zip) |
| `GPT_SoVITS/pretrained_models/sv/` | [pretrained_eres2netv2w24s4ep4.ckpt](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt) |
| `GPT_SoVITS/pretrained_models/fast_langdetect/` | [lid.176.bin](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/pretrained_models/fast_langdetect/lid.176.bin) |

后三项相对于传给 `prepare-runtime.ps1 -AssetsRoot` 的目录。参考音频由用户自备（推荐 3–10 秒清晰单人声 WAV，并填写准确逐字文本）。备用镜像：[HuggingFace GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS/tree/main)、[G2PWModel.zip](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip)、[fastText LID](https://fasttext.cc/docs/en/language-identification.html)。

## 2. 文件格式与用途要求

| 资产 | 必要文件 | 说明与边界 |
| --- | --- | --- |
| `models.gpt` | `.ckpt` | V2ProPlus 语义模型，需与所选 SoVITS 声线配套 |
| `models.sovits` | `.pth` | V2ProPlus 声学与声码器权重（其他版本需另行验收） |
| `models.bert` | `config.json`、tokenizer 文件、模型权重 | Chinese RoBERTa WWM ext large（运行时自动无损剪枝至 22 层，跳过未使用的第 23/24 层与 LM Head） |
| `models.hubert` | `config.json`、`preprocessor_config.json`、模型权重 | Chinese HuBERT base，需与前端特征维度一致 |
| `reference.*` | WAV、逐字文本、语言代码 | 固定上游支持 3–10 秒音频；当前重点验收中文路径 |
| `G2PWModel/` | `g2pW.onnx`、`config.py`、两个拼音 JSON、`MONOPHONIC_CHARS.txt`、`POLYPHONIC_CHARS.txt`、`version` | 中文多音字模型；默认在 CPU FP32 下无损运行 |
| `pretrained_eres2netv2w24s4ep4.ckpt` | speaker checkpoint | V2ProPlus 说话人特征提取必需，不可用声线 `.pth` 替代 |
| `lid.176.bin` | fastText 模型 | 语言检测与分段；遵循 CC BY-SA 3.0（独立于代码 MIT 许可） |

## 3. 放置与使用约定

- **只读引用**：`models.*` 与 `reference.audio` 支持相对/绝对只读路径，无需重复拷贝；`source` 必须是 `stateDir/runtimes/` 下的专用固定源码副本。
- **单模型 Session**：每个 `Session` / HTTP 服务只加载一套固定模型；切换声线时请关闭旧 `Session` 并以新配置重建。
- **与 TRT 引擎隔离**：模型与参考音频严禁提交到 Git 或打入 npm 包；TensorRT `.plan` 属于绑定本机 GPU 与版本的派生缓存，请存放在 `.sovitskit/engines/` 下，切勿当作跨机器通用模型分发。
- **其他语言**：`requirements/runtime-zh.txt` 针对中文前端；英文/日文等需按固定上游另行准备对应分词与词典依赖。

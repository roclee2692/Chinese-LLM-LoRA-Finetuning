# 🚀 Chinese-LLM-LoRA-Finetuning

简体中文 | [English](README_EN.md) | [Deutsch](README_DE.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

面向中文大语言模型的 Python LoRA 实验框架，包含数据预处理、PEFT 低秩适配训练、生成式评估、命令行推理和本地 Gradio 演示。适合学习参数高效微调及复现实验流程，不是已验证的生产级部署方案或多模型性能基准。

## ✨ 核心特性

- YAML 配置驱动的 LoRA 训练，提供 DistilGPT2、Qwen 及 ChatGLM3 示例配置。
- 支持通过 bitsandbytes 配置 4-bit 量化训练路径；实际兼容性取决于模型、GPU、系统及依赖版本。
- JSON/JSONL/CSV 指令数据加载、字段规范化和分词。
- BLEU/ROUGE 评估、命令行推理、Gradio 交互演示。
- 可配置 W&B/TensorBoard 实验记录；提供 Dockerfile，但未验证当前容器构建与部署。

## 🏗️ 架构设计

| 路径 | 作用 |
|---|---|
| [src/train.py](src/train.py) | 通用训练入口，加载配置与 PEFT 适配器 |
| [src/data_preprocessing.py](src/data_preprocessing.py) | 指令数据清洗、加载、格式化和分词 |
| [src/evaluate.py](src/evaluate.py) | 基于测试数据的生成与指标计算 |
| [src/inference.py](src/inference.py) | 命令行推理 |
| [configs/](configs/) | 模型与训练参数示例 |
| [demo/gradio_demo.py](demo/gradio_demo.py) | 本地 Web 演示 |
| [scripts/download_data.py](scripts/download_data.py) | 下载、枚举数据集与辅助检查 |
| [data/](data/) 和 [results/](results/) | 数据及实验产物目录；部分文件需自行准备或生成 |
| [ultimate_qwen_training.py](ultimate_qwen_training.py) | 独立的历史 Qwen 短步数测试入口 |

## 🚀 快速开始

### 1. 创建干净环境

```bash
git clone https://github.com/roclee2692/Chinese-LLM-LoRA-Finetuning.git
cd Chinese-LLM-LoRA-Finetuning
python -m venv .venv-lora
# Linux/macOS:
source .venv-lora/bin/activate
# Windows PowerShell: .venv-lora\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python verify_installation.py
```

不要使用仓库中已有的 `llm-lora/`：它包含已提交的 Windows 虚拟环境文件（该次审计统计 624 个文件），并非可移植环境；部分旧批处理也指向此目录。请使用新的、尚不存在的本地环境路径，不提交生成的环境文件。

[requirements.txt](requirements.txt) 是带版本下限的依赖清单，不是锁文件；PyTorch/CUDA、量化库、旧模型远程代码与 Transformers 版本必须匹配。环境检查脚本打印诊断信息，但不运行实际训练，也不保证失败时返回非零退出码。通用训练器默认使用 BF16 加载非量化模型并默认开启 BF16 训练，不能据此保证 CPU 或 macOS 可直接运行。涉及 `trust_remote_code` 的模型只在确认来源、检查代码及信任其版本后使用。

### 2. 准备数据

[quick_test.yaml](configs/quick_test.yaml) 使用自备 UTF-8 JSONL：`data/processed/train.jsonl` 和 `data/processed/val.jsonl`。创建目录，将训练和独立验证记录分开，每行一个对象：

```json
{"instruction":"将英文翻译成中文。","input":"Good morning.","output":"早上好。"}
```

验证集应为不同样本，而不是训练记录的重复。使用有权使用的数据。上述示例仅展示格式，不是训练数据集。

- `python scripts/download_data.py --list` 可查看数据集选项；不加参数只打印帮助。下载与拆分/转换是不同步骤。
- 不要直接使用 `fix_data_format.py` 写出的 token-only 行作为通用训练器输入：训练器会重新格式化并分词，缺失的指令/回复字段会变成空文本。其回退输出也不在 quick-test 配置的两个文件路径。
- 原始数据说明见 [data/README.md](data/README.md)，其中的历史统计并不构成本次验证。

### 3. 配置与训练

```bash
python src/train.py --config configs/quick_test.yaml
```

先检查模型下载、目标模块、数据文件及显存/精度兼容性。当前示例使用 DistilGPT2、LoRA rank 8、1 epoch、batch size 1、梯度累积 8、最大序列长度 256；`save_steps: 50` 和 `eval_steps: 50` 是间隔，并非 50 步训练上限。通用训练器没有将 `max_steps` 传给 Trainer。

| 示例配置 | 实际模型与说明 |
|---|---|
| [quick_test.yaml](configs/quick_test.yaml) | DistilGPT2；原始指令 JSONL；非中文专用基准 |
| [production_training.yaml](configs/production_training.yaml) | Qwen/Qwen-1_8B-Chat，4-bit 量化，另有自己的 train.json/val.json 路径；文件名“production”不代表生产验收 |
| [chatglm3_lora.yaml](configs/chatglm3_lora.yaml) | THUDM/chatglm3-6b；BELLE 数据配置；未在本次审计重新训练 |

其他模型或系统需分别验证加载、目标模块、数据和训练，不能用配置存在代替测试结果。

### 4. 推理、评估、Gradio

训练实际生成适配器后，使用匹配的基础模型。下列路径是 quick-test 的配置输出，尚未随仓库提供成品权重。

```bash
python src/inference.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --interactive
python src/inference.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --instruction "Explain LoRA"
python src/evaluate.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --test_data data/processed/test.jsonl --output_file results/evaluation/test.json
python demo/gradio_demo.py
```

`--test_data` 支持 JSON/JSONL，测试集需另行准备并与训练/验证分离。推理支持 `--input`（可选输入），不存在 `--input_file`。访问 http://127.0.0.1:7860 后，在界面选择并加载模型；启动界面不等于模型加载成功。默认仅本机访问，不使用公开分享。

BLEU 使用 jieba 分词；ROUGE 直接调用默认英文导向的 rouge-score 分词器，中文结果必须先验证分词/参考答案处理是否适用。评估循环遇到异常会跳过样本，应检查输出数量和失败记录；文本重叠指标也不是指令遵循质量的充分证据。

## 📈 历史实验与证据边界

[TRAINING_SUCCESS_PROOF.md](TRAINING_SUCCESS_PROOF.md) 记录了 2025-09-21 在 Windows 11、NVIDIA RTX 4060 Laptop GPU（8 GB）上进行的 Qwen-1.8B-Chat LoRA 试跑。按 [匹配脚本](ultimate_qwen_training.py) 和历史记录核对：

| 项目 | 历史记录及源代码 |
|---|---|
| LoRA | rank 8，batch size 1，梯度累积 1 |
| 数据 | 200 条暂存样本，实际由 5 条英语句子重复 40 次构成；不是 200 条独立中文对话 |
| 步数 | 配置 max_steps=10；非完整训练集遍历 |
| 计时 | 报告 4.536 秒；脚本在模型/数据初始化后开始计时，包含 Trainer.train() 和显式模型、分词器保存 |
| 导出 | 历史报告记录 6.3 MB 适配器；当前 Git 树未包含对应权重、checkpoint 或 trainer_state 文件，未独立复核产物 |

这是历史训练/适配器导出的冒烟测试记录，不是中文指令质量、持出集表现、量化加速比或生产就绪的证明。旧图表的 44.09 samples/s 来自 200 条存储样本除以 4.536 秒，并非实测处理吞吐量；源脚本记录的是数据集长度与配置上限而不是实测累计样本数。[可视化脚本](visualize_training_results.py) 和历史图表仍保留，不应将其当作独立基准。

本次 README 审计仅核查源代码、配置、仓库树和记录之间的一致性；未重新运行 GPU 训练、模型推理、Docker 构建或 Web 测试。未发现 CI 工作流，`tests/` 仅有占位文件与空初始化文件；根目录另有诊断脚本，但未执行。

## 🛠️ 工具与故障排除

- 依赖检查：[verify_installation.py](verify_installation.py)；查看实际导入版本和 CUDA 状态。
- 数据问题：检查文件存在、UTF-8 JSONL 每行对象、原始指令和回复，避免重复分词。
- 显存问题：减少 batch size/最大序列长度，按设备核实量化与精度配置；不要把固定显存数字视为保证。
- [Dockerfile](Dockerfile) 会复制整个构建上下文，包含旧环境目录且无 .dockerignore；应先审查上下文和依赖，不能视为轻量镜像或已验收部署。
- [notebooks/data_analysis.ipynb](notebooks/data_analysis.ipynb) 和 [scripts/generate_report.py](scripts/generate_report.py) 是辅助资源；历史脚本、记录、图表及批处理保留，运行前核对其路径与参数。

## 🤝 贡献与许可证

欢迎修复、实测记录和文档改进；见 [CONTRIBUTING.md](CONTRIBUTING.md)。仓库项目代码采用 MIT，见 [LICENSE](LICENSE)；模型、数据及第三方依赖各自的许可不由该许可证替代。

致谢：[Hugging Face Transformers](https://github.com/huggingface/transformers)、[Microsoft LoRA](https://github.com/microsoft/LoRA)、[PEFT](https://github.com/huggingface/peft)、[Gradio](https://github.com/gradio-app/gradio)、[ChatGLM](https://github.com/THUDM/ChatGLM-6B)、[Qwen](https://github.com/QwenLM/Qwen)。

联系：[@roclee2692](https://github.com/roclee2692) 或 GitHub Issues。

## English

The English documentation has moved to [README_EN.md](README_EN.md).

# QuestionAgent

QuestionAgent 是一个基于大语言模型（LLM）的智能问答与题目生成代理系统。它利用蒙特卡洛树搜索（MCTS）算法和自我反思机制，通过迭代优化的方式生成高质量的教育相关问题或内容。

## 项目简介

本项目旨在通过智能代理自动根据给定的教育需求生成和优化内容。核心流程包括：
1.  **初始生成**：根据输入的需求，利用基础 LLM 生成初始的想法或问题。
2.  **迭代搜索 (MCTS)**：使用蒙特卡洛树搜索算法探索可能的改进方向。
3.  **自我反思**：在搜索过程中，利用反思模型对生成的中间结果进行评估和反馈，指导搜索方向。
4.  **结果输出**：经过多轮迭代和优化后，输出最终的高质量内容。

项目支持多种大模型后端，包括 OpenAI (GPT系列)、DeepSeek 和智谱 AI (GLM系列)。

## Data (数据下载)
原始数据文件可从以下链接下载：
https://drive.google.com/file/d/1EQB3Xs0y5p-nW8JQsiLC6wli-ecLILyi/view?usp=drive_link

## 环境安装

请确保您的环境中安装了 Python 3.8 或更高版本。

项目依赖以下主要 Python 库：
-   `numpy`
-   `openai`
-   `zhipuai`
-   `pyyaml`
-   `tqdm`

您可以手动安装这些依赖：
```bash
pip install numpy openai zhipuai pyyaml tqdm
```

## 配置说明

项目的核心配置位于 `config.yaml` 文件中。您可以根据需要修改以下设置：

### 基础设置
-   `log_dir`: 日志文件保存目录，默认为 `./logs/`。
-   `data_dir`: 输入数据文件的路径。
-   `base_model_setting`: 基础生成模型的配置。
    -   `model_type`: 模型类型 (支持 `gpt`, `deepseek`, `glm`)。
    -   `model_name`: 具体模型名称 (如 `gpt-4o`, `deepseek-chat`)。

### 搜索设置 (search_setting)
控制 MCTS 搜索过程的参数：
-   `iteration_num`: 迭代次数，决定了搜索的轮数。
-   `depth_limit`: 搜索树的最大深度。
-   `expand_times`: 每个节点的最大扩展次数。
-   `min_depth`: 最小深度，用于提前停止判断。
-   `w_exp`: 探索与利用的平衡权重 (Exploration-Exploitation trade-off)。

### 反思设置 (reflection_setting)
控制反思模型的参数，用于评估和改进生成内容：
-   `model_type`: 反思使用的模型类型。
-   `model_name`: 反思使用的具体模型名称。
-   `num_new_thoughts`: 每次反思产生的改进想法数量。

## 使用指南

### 1. 准备数据
请确保您的输入数据格式符合要求（通常为 JSON 格式），并在 `config.yaml` 中正确配置 `data_dir` 路径。

### 2. 配置 API Key
在使用之前，您需要在代码中配置相应的 API Key。目前项目在 `agent/utils/utils.py` 中初始化模型客户端。请根据您使用的模型服务商（OpenAI, DeepSeek, 或 智谱AI），填入对应的 API Key 和 Base URL。

### 3. 运行项目
使用以下命令启动程序：
```bash
python main.py
```

程序将读取配置文件，加载数据，并使用多线程并发处理每一个需求条目。

### 4. 运行参数
您也可以通过命令行参数覆盖部分配置：
-   `--config_dir`: 指定配置文件路径 (默认为 `./config.yaml`)。
-   `--num_threads`: 指定并发线程数 (默认为 4)。
-   `--need_id`: 指定仅处理特定的需求 ID。

示例：
```bash
python main.py --num_threads 8
```

## 项目结构说明

-   **agent/**: 核心代理逻辑目录。
    -   **iterative_process/**: 包含 MCTS (蒙特卡洛树搜索) 的实现，负责搜索和优化路径。
    -   **reflection/**: 包含反思机制的实现，负责对生成内容进行打分和提建议。
    -   **prompts/**: 存放与 LLM 交互的提示词模板。
    -   **utils/**: 包含 LLM 模型调用的封装工具类。
-   **data/**: 存放训练和测试数据文件。
-   **logs/**: 存放运行时的日志文件。
-   **main.py**: 程序的主入口文件，负责初始化和任务分发。
-   **config.yaml**: 项目的全局配置文件。

## 注意事项

-   请确保在使用 API 时网络环境畅通，且账户有足够的额度。
-   多线程运行时请注意 API 的并发限制 (Rate Limit)，以免触发服务商的限流。

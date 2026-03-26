# vlm1.0

面向 **多模态数学推理** 的轻量项目，复用 SPORT 的核心思想：
- ReAct 风格 step 生成（Thought + Code）
- Python 代码执行
- 工具调用（visual_qa / calculator / text_reader / final_answer）

本版本专注：**在 MathVista 七类题目上测试 Qwen3-VL-8B 的 step+tool 能力**。

## 1. 数据要求
默认数据根目录：
`/home/yiyao/hyx/vlm1.0/data/MathVista`

需要包含：
- 7 个类别目录（每个目录有 `data.jsonl`）
- `images/` 目录

## 2. 安装
```bash
cd /home/yiyao/hyx/vlm1.0
pip install -r requirements.txt
```

## 3. 模型服务（本地 vLLM，不走云 API）
项目默认调用 **你本地部署的 Qwen3-VL-8B-Instruct**。

先启动 vLLM（已提供脚本，参考你给的部署参数）：
```bash
bash scripts/start_vllm.sh
```

默认配置见 `configs/config.yaml`：
```yaml
model:
  backend: local_vllm
  model_name: qwen3-vl-8b-instruct
  base_url: http://127.0.0.1:8000/v1
```

## 4. 运行
```bash
python main.py \
  --data-root /home/yiyao/hyx/vlm1.0/data/MathVista \
  --config configs/config.yaml \
  --output-root runs
```

可选：
- `--categories "algebraic reasoning" "geometry reasoning"`
- `--max-samples 100`（快速调试）

## 5. 输出
运行结果目录：`output/mathvista_step_tools_YYYYmmdd_HHMMSS/`
- `predictions.jsonl`：逐题预测
- `metrics.json`：整体与分类型统计
- `by_category/*.jsonl`：每个类别一个 jsonl，逐题包含 `steps`（仅 `thought`/`code`/`observation`）与 `extracted_answer`
- `summary.json`：汇总报告（每个类别准确率 + 推理时间 + 总体准确率）
- `trajectories/*.json`：每题 step 轨迹（thought / code / observation / final_answer）

> 说明：如果数据中的 `answer` 为空（你当前数据大部分为空），`metrics.json` 会只统计样本数，不会得到可用 accuracy。

## 6. 核心代码
- `vlm1/react_agent.py`：step 生成 + 代码执行
- `vlm1/tools.py`：工具定义与注册
- `vlm1/runner.py`：批处理推理与结果保存
- `vlm1/dataset.py`：MathVista 七类数据读取

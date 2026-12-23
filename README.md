# 小狗推理（puppy-infer）v1.0.0

本地模型推理管理：模型注册表、显存/内存估算、调用本地端点（Ollama / llama.cpp 兼容 HTTP）、基准测速记录。

## 功能
- 模型扫描与注册表：递归扫描 gguf/safetensors/onnx/bin/pt/pth（跳过 mmproj 投影器），从文件名解析量化（Q4_K_M 等）、参数量（含 MoE 的 35B-A3B 激活参数）、家族；读 GGUF 文件头（版本/张量数/元数据数）；登记别名/标签/备注、去重、搜索（关键词/标签/量化/家族）、文件丢失校验，JSON 持久化
- 显存/内存估算：权重（参数量×bpw/8 或文件大小）+ KV 缓存（有层数/KV头/head_dim 时用结构公式 2×层×KV头×head_dim×ctx×字节，缺时经验系数并标注）+ 开销；判定 FULL_GPU / HYBRID 分层 / OOM 风险，建议 GPU 层数；批量 fit 分级 great/ok/tight/no
- 推理参数配置：temperature/top_p/top_k/repeat_penalty/ctx/max_tokens/seed 范围校验，预设 精确/均衡/创意/代码
- 调用本地端点：自动探测 Ollama（/api/tags、/api/generate）与 OpenAI 兼容（/v1/models、/v1/chat/completions，llama.cpp server 即此类）；真请求、真计时，token 数以端点报告为准，无报告时按字数估并标注；失败诚实报错
- 基准测速：多提示词×多轮，平均/最小/最大 tok/s 与延迟，历史记录 JSON、多模型对比
- 硬件检测：CPU/内存、nvidia-smi 显存（检测不到诚实说明，不假装）、ollama/llama-server 命令是否存在
- 启动命令生成：llama-server（含 -ngl、KV 量化 -ctk/-ctv、--flash-attn）/ ollama run，只生成不擅自执行

## 运行
```bash
python puppy_infer.py                 # 图形界面
python puppy_infer.py --version
python puppy_infer.py scan D:/models --register models.json
python puppy_infer.py estimate --params-b 7 --quant Q4_K_M --vram-gb 12 --ram-gb 32
python puppy_infer.py fit D:/models --vram-gb 12
python puppy_infer.py probe --endpoint http://127.0.0.1:11434
python puppy_infer.py infer "你好" --model qwen2.5:7b --preset 均衡
python puppy_infer.py bench --model qwen2.5:7b --repeats 3
python puppy_infer.py launch-cmd --model-path model.gguf --gpu-layers 28 --kv-dtype q8_0
python -m unittest discover -s tests -v
```

纯标准库 + tkinter，无广告、无会员、无捆绑弹窗。打包：`pip install pyinstaller && python build.py`。

## 诚实说明
- **本软件不是推理引擎，不内置任何模型权重**。真正的推理需用户自备 Ollama 或 llama.cpp（llama-server）等本地服务；端点连不上时明确报错，绝不编造回复。
- 显存估算是公式估算（bpw 表+KV 公式/经验系数），实际占用受引擎实现与并发影响，请留 10–20% 余量；文件名解析不到的量化/参数量会留空不猜。
- 只检测 NVIDIA GPU（nvidia-smi）；AMD/Apple 统一内存请手动填显存数估算。
- 模型文件请从可信来源获取并遵守各模型许可证。

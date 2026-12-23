# 调研（2026-12-23 browser.search 真实搜索，只学思路自写，不抄代码）
| 搜了谁 | 抽什么优点 | 落地 | 没做及理由 |
|---|---|---|---|
| Strata（Niko1221/Strata，MIT，C++） | 按显存档位选模型包（12/24/32GiB）、三层内存（显存/内存/SSD）、OpenAI+Anthropic 兼容 API、一键安装 | 显存适配判定 FULL_GPU/HYBRID/OOM 与 fit 分级；OpenAI 兼容端点调用 | 不做推理引擎本体（C++/GPU 内核超出纯 Python 标准库范围）；不内置模型包；诚实定位为管理层 |
| Magnitude（magnitudedev/magnitude，Apache-2.0，Rust） | MoE 专家在显存/内存/SSD 间流式预取、按芯片调内核、投机解码、多平台 | MoE 文件名解析（总参数/激活参数分开记）；分层卸载的 HYBRID 判定与建议 GPU 层数 | 不做专家预取/内核调优：需引擎层实现，本软件只管理与估算 |
| Ollama / llama.cpp 生态 | Ollama /api/generate 与 options（num_ctx/num_predict）；llama-server OpenAI 兼容 /v1/chat/completions、-ngl GPU 层、-ctk/-ctv KV 量化、--flash-attn | 双风格端点探测与调用、参数映射、启动命令生成 | 不打包引擎二进制；用户自装，检测不到诚实提示 |
| llm-vram-fit（PyPI）/ llmscan（GitHub）/ LLMFit | GGUF+KV 缓存数学、bpw 表、FULL_GPU/HYBRID/OOM 分类、great/ok/tight/no 分级、bench tok/s、硬件扫描 | 同思路自写估算公式与分级、基准测速记录、硬件检测 | 不内置模型目录/HF 搜索下载：避免替用户下载大文件与许可证问题；只扫描本地已有文件 |
| LlamaForge（MIT） | 模型列表+VRAM 落点预览、GGUF 元数据卡（架构/量化/层数）、每模型参数 | 注册表+GGUF 文件头读取+每模型估算 | 不做 200+ llama-server flag 全量 UI：只暴露常用参数，避免假装全懂 |

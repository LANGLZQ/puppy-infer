import argparse, json, os, sys
from . import core, __version__
def _print(obj): print(json.dumps(obj,ensure_ascii=False,indent=2))
def main(argv=None):
    ap=argparse.ArgumentParser(prog="puppy-infer",description="小狗推理（本地模型管理，不内置模型）")
    ap.add_argument("--version","-V",action="version",version=f"puppy-infer {__version__}")
    sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("scan",help="扫描目录里的模型文件"); p.add_argument("folder")
    p.add_argument("--no-recursive",action="store_true"); p.add_argument("--register",help="同时登记进注册表文件")
    p=sub.add_parser("register",help="登记单个模型"); p.add_argument("path")
    p.add_argument("--alias"); p.add_argument("--tags",default=""); p.add_argument("--notes",default="")
    p.add_argument("--endpoint-model"); p.add_argument("--registry",default="models.json"); p.add_argument("--overwrite",action="store_true")
    p=sub.add_parser("list",help="列/搜注册表"); p.add_argument("--registry",default="models.json")
    p.add_argument("--query",default=""); p.add_argument("--tag"); p.add_argument("--quant"); p.add_argument("--family")
    p.add_argument("--verify",action="store_true")
    p=sub.add_parser("remove"); p.add_argument("alias"); p.add_argument("--registry",default="models.json")
    p=sub.add_parser("estimate",help="显存/内存估算")
    p.add_argument("--params-b",type=float); p.add_argument("--quant",default="Q4_K_M")
    p.add_argument("--file-size-gb",type=float); p.add_argument("--model",help="注册表别名（自动取大小/量化）")
    p.add_argument("--registry",default="models.json"); p.add_argument("--ctx",type=int,default=8192)
    p.add_argument("--layers",type=int); p.add_argument("--kv-heads",type=int); p.add_argument("--head-dim",type=int)
    p.add_argument("--kv-dtype",default="fp16"); p.add_argument("--vram-gb",type=float); p.add_argument("--ram-gb",type=float)
    p=sub.add_parser("fit",help="扫描目录并按显存分级"); p.add_argument("folder")
    p.add_argument("--vram-gb",type=float,required=True); p.add_argument("--ram-gb",type=float); p.add_argument("--ctx",type=int,default=8192)
    sub.add_parser("presets",help="推理参数预设")
    sub.add_parser("hardware",help="硬件与引擎检测")
    p=sub.add_parser("probe",help="探测本地推理端点"); p.add_argument("--endpoint",default="http://127.0.0.1:11434")
    p=sub.add_parser("infer",help="调用本地端点推理"); p.add_argument("prompt")
    p.add_argument("--model",required=True); p.add_argument("--endpoint",default="http://127.0.0.1:11434")
    p.add_argument("--style",default="auto",choices=["auto","ollama","openai"])
    p.add_argument("--preset"); p.add_argument("--temperature",type=float,default=0.7)
    p.add_argument("--ctx",type=int,default=8192); p.add_argument("--max-tokens",type=int,default=1024)
    p=sub.add_parser("bench",help="基准测速并记录"); p.add_argument("--model",required=True)
    p.add_argument("--endpoint",default="http://127.0.0.1:11434"); p.add_argument("--style",default="auto",choices=["auto","ollama","openai"])
    p.add_argument("--repeats",type=int,default=1); p.add_argument("--prompt",action="append",help="可多次")
    p.add_argument("--history",default="bench_history.json"); p.add_argument("--preset")
    p=sub.add_parser("history",help="测速历史对比"); p.add_argument("--history",default="bench_history.json")
    p=sub.add_parser("launch-cmd",help="生成启动命令（只生成不执行）")
    p.add_argument("--model-path"); p.add_argument("--ollama-model"); p.add_argument("--ctx",type=int,default=8192)
    p.add_argument("--gpu-layers",type=int); p.add_argument("--port",type=int,default=8080); p.add_argument("--kv-dtype")
    a=ap.parse_args(argv)
    try:
        if a.cmd=="scan":
            models=core.scan_models(a.folder,recursive=not a.no_recursive); _print(models)
            if a.register:
                reg=core.ModelRegistry(a.register); r=reg.add_scan(a.folder,recursive=not a.no_recursive); reg.save()
                print(f"已登记 {len(r['added'])} 个，跳过 {len(r['skipped'])} 个",file=sys.stderr)
        elif a.cmd=="register":
            reg=core.ModelRegistry(a.registry)
            rec=reg.add(a.path,alias=a.alias,tags=[t for t in a.tags.split(",") if t],notes=a.notes,
                        endpoint_model=a.endpoint_model,overwrite=a.overwrite); reg.save(); _print(rec)
        elif a.cmd=="list":
            reg=core.ModelRegistry(a.registry)
            _print(reg.verify_files() if a.verify else reg.search(a.query,a.tag,a.quant,a.family))
        elif a.cmd=="remove":
            reg=core.ModelRegistry(a.registry); reg.remove(a.alias); reg.save(); print("已移除登记",a.alias)
        elif a.cmd=="estimate":
            params_b,quant,size=a.params_b,a.quant,a.file_size_gb
            if a.model:
                rec=core.ModelRegistry(a.registry).get(a.model)
                params_b=params_b or rec.get("params_b") or rec.get("params_b_est")
                quant=rec.get("quant") or quant; size=size or rec.get("size_gb")
            _print(core.estimate_memory(params_b=params_b,quant=quant,file_size_gb=size,ctx=a.ctx,
                layers=a.layers,kv_heads=a.kv_heads,head_dim=a.head_dim,kv_dtype=a.kv_dtype,
                vram_gb=a.vram_gb,ram_gb=a.ram_gb))
        elif a.cmd=="fit": _print(core.fit_report(core.scan_models(a.folder),a.vram_gb,a.ram_gb,a.ctx))
        elif a.cmd=="presets": _print(core.PARAM_PRESETS)
        elif a.cmd=="hardware": _print(core.hardware_info())
        elif a.cmd=="probe":
            r=core.probe_endpoint(a.endpoint); _print(r); return 0 if r["ok"] else 1
        elif a.cmd=="infer":
            params=core.validate_params(temperature=a.temperature,ctx=a.ctx,max_tokens=a.max_tokens,preset=a.preset)
            r=core.infer(a.endpoint,a.model,a.prompt,params=params,style=a.style)
            print(r["text"]); print(f"[{r['style']} {r['elapsed_s']}s {r['tokens_per_s']} tok/s（{r['tps_source']}）]",file=sys.stderr)
        elif a.cmd=="bench":
            params=core.validate_params(preset=a.preset) if a.preset else None
            _print(core.run_benchmark(a.endpoint,a.model,prompts=a.prompt,repeats=a.repeats,
                                      params=params,style=a.style,history_path=a.history))
        elif a.cmd=="history": _print(core.compare_benchmarks(core.load_benchmark_history(a.history)))
        elif a.cmd=="launch-cmd":
            _print(core.launch_command(a.model_path,a.ollama_model,a.ctx,a.gpu_layers,a.port,a.kv_dtype))
    except Exception as e: print("错误:",e,file=sys.stderr); return 1
    return 0

"""小狗推理核心：本地模型注册表 / 显存估算 / 端点调用 / 基准测速。

诚实边界：本软件不是推理引擎，不内置任何模型权重，也不做 GPU 计算。
真正的推理由用户自备的 Ollama / llama.cpp(llama-server) 等本地服务完成；
本软件负责扫描登记模型文件、估算内存占用、组装参数、调用端点并记录测速。
端点连不上时明确报错，绝不编造回复。
"""
import json, os, re, shutil, struct, subprocess, time, urllib.request, urllib.error

MODEL_EXTS={".gguf",".safetensors",".onnx",".bin",".pt",".pth"}
# 量化每权重比特数（公开常识量级：Q4_K_M≈4.85bpw、Q8_0≈8.5bpw、F16=16bpw），估算用
QUANT_BPW={"IQ1_S":1.56,"IQ2_XXS":2.06,"IQ2_XS":2.31,"IQ3_XXS":3.06,"IQ3_XS":3.3,
 "IQ4_XS":4.25,"IQ4_NL":4.5,"Q2_K":2.63,"Q3_K_S":3.5,"Q3_K_M":3.91,"Q3_K_L":4.27,
 "Q4_0":4.5,"Q4_K_S":4.37,"Q4_K_M":4.85,"Q5_0":5.5,"Q5_K_S":5.54,"Q5_K_M":5.69,
 "Q6_K":6.59,"Q8_0":8.5,"F16":16.0,"BF16":16.0,"F32":32.0}
FAMILIES=["qwen","llama","mistral","gemma","deepseek","phi","yi","glm","baichuan","chatglm","internlm","minicpm","smollm","tinyllama","falcon","command","starcoder","codellama","vicuna","moonshot","kimi"]

def parse_model_filename(name):
    """从文件名解析量化/参数量/家族（解析不到就诚实留 None，不猜）。"""
    stem=os.path.splitext(os.path.basename(name))[0]
    upper=stem.upper()
    quant=None
    for q in sorted(QUANT_BPW,key=len,reverse=True):
        if q in upper: quant=q; break
    m=re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*B(?![A-Za-z])",upper)
    params_b=float(m.group(1)) if m else None
    # MoE 命名如 35B-A3B：总参数 35B、激活 3B
    active_b=None
    m2=re.search(r"-A(\d+(?:\.\d+)?)B(?![A-Za-z])",upper)
    if m2: active_b=float(m2.group(1))
    low=stem.lower(); family=next((f for f in FAMILIES if f in low),None)
    return {"quant":quant,"params_b":params_b,"active_params_b":active_b,"family":family}

def read_gguf_header(path):
    """读 GGUF 文件头：magic/version/tensor_count/metadata_kv_count（格式公开规范）。
    不是 GGUF 或文件太短时返回 None 并在 error 里说明，不假装解析成功。"""
    try:
        with open(path,"rb") as f: head=f.read(24)
    except OSError as e:
        return {"ok":False,"error":str(e)}
    if len(head)<24 or head[:4]!=b"GGUF":
        return {"ok":False,"error":"文件头不是 GGUF magic（可能不是 gguf 或已损坏）"}
    version,tensors,kvs=struct.unpack("<IQQ",head[4:24])
    return {"ok":True,"gguf_version":version,"tensor_count":tensors,"metadata_kv_count":kvs}

def describe_model_file(path):
    if not os.path.isfile(path): raise ValueError(f"模型文件不存在: {path}")
    size=os.path.getsize(path); meta=parse_model_filename(path)
    info={"name":os.path.basename(path),"path":os.path.abspath(path),
          "ext":os.path.splitext(path)[1].lower(),"size_bytes":size,
          "size_gb":round(size/1e9,3),**meta}
    if info["ext"]==".gguf": info["gguf"]=read_gguf_header(path)
    # 由文件大小+量化反推参数量（文件名没写时），标注为估算
    if info["params_b"] is None and meta["quant"]:
        info["params_b_est"]=round(size*8/QUANT_BPW[meta["quant"]]/1e9,2)
    return info

def scan_models(folder,recursive=True):
    """扫描目录里的模型文件（gguf/safetensors/onnx/bin/pt/pth），跳过明显不是模型的 mmproj。"""
    if not os.path.isdir(folder): raise ValueError(f"目录不存在: {folder}")
    out=[]
    for root,dirs,files in os.walk(folder):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in MODEL_EXTS: continue
            if "mmproj" in fn.lower(): continue  # 多模态投影器不是主模型
            try: out.append(describe_model_file(os.path.join(root,fn)))
            except (ValueError,OSError): continue
        if not recursive: break
    return sorted(out,key=lambda m:-m["size_bytes"])

class ModelRegistry:
    """模型注册表：登记/标签/备注/搜索，JSON 持久化；同路径去重。"""
    def __init__(self,path=None):
        self.path=path; self.models={}
        if path and os.path.isfile(path):
            with open(path,encoding="utf-8") as f: self.models=json.load(f).get("models",{})
    def save(self,path=None):
        p=path or self.path
        if not p: raise ValueError("未指定注册表文件路径")
        os.makedirs(os.path.dirname(os.path.abspath(p)),exist_ok=True)
        with open(p,"w",encoding="utf-8") as f: json.dump({"models":self.models},f,ensure_ascii=False,indent=2)
        self.path=p; return p
    def add(self,model_path,alias=None,tags=None,notes="",endpoint_model=None,overwrite=False):
        info=describe_model_file(model_path)
        key=alias or info["name"]
        if key in self.models and not overwrite: raise ValueError(f"已登记: {key}（overwrite=True 可覆盖）")
        for k,v in self.models.items():
            if v["path"]==info["path"] and k!=key and not overwrite:
                raise ValueError(f"同一文件已以别名 {k} 登记，避免重复")
        rec={**info,"alias":key,"tags":list(tags or []),"notes":notes,
             "endpoint_model":endpoint_model or key,"added_at":int(time.time())}
        self.models[key]=rec; return rec
    def add_scan(self,folder,recursive=True):
        added,skipped=[],[]
        for m in scan_models(folder,recursive):
            try: added.append(self.add(m["path"])["alias"])
            except ValueError as e: skipped.append({"name":m["name"],"reason":str(e)})
        return {"added":added,"skipped":skipped}
    def remove(self,key):
        if key not in self.models: raise ValueError(f"未登记的模型: {key}")
        return self.models.pop(key)
    def get(self,key):
        if key not in self.models: raise ValueError(f"未登记的模型: {key}")
        return self.models[key]
    def search(self,query="",tag=None,quant=None,family=None):
        out=[]
        for rec in self.models.values():
            if query and query.lower() not in (rec["alias"]+" "+rec["name"]+" "+rec["notes"]).lower(): continue
            if tag and tag not in rec["tags"]: continue
            if quant and rec.get("quant")!=quant.upper(): continue
            if family and rec.get("family")!=family.lower(): continue
            out.append(rec)
        return sorted(out,key=lambda r:-r["size_bytes"])
    def verify_files(self):
        return [{"alias":k,"status":"ok" if os.path.isfile(v["path"]) else "missing","path":v["path"]}
                for k,v in sorted(self.models.items())]

# ---- 显存/内存估算 ----
def estimate_memory(params_b=None,quant="Q4_K_M",file_size_gb=None,ctx=8192,
                    layers=None,kv_heads=None,head_dim=None,kv_dtype="fp16",
                    vram_gb=None,ram_gb=None):
    """估算权重+KV缓存+运行时开销。公式明示：
    权重GB≈参数量(B)×bpw/8；KV缓存=2(K+V)×层数×KV头数×head_dim×ctx×每元素字节。
    缺层数等结构参数时用经验系数估 KV 并标注 estimated。结果是估算不是保证。"""
    quant=(quant or "Q4_K_M").upper()
    if quant not in QUANT_BPW: raise ValueError(f"未知量化: {quant}（可选 {sorted(QUANT_BPW)}）")
    if file_size_gb:
        weights_gb=float(file_size_gb); weights_src="文件大小"
        if not params_b: params_b=weights_gb*8/QUANT_BPW[quant]
    elif params_b:
        weights_gb=float(params_b)*QUANT_BPW[quant]/8; weights_src=f"参数量×{QUANT_BPW[quant]}bpw/8"
    else:
        raise ValueError("需要 params_b 或 file_size_gb 之一才能估算")
    kv_bytes={"fp16":2.0,"bf16":2.0,"q8_0":1.0,"q4_0":0.5}.get(kv_dtype.lower())
    if kv_bytes is None: raise ValueError("kv_dtype 仅支持 fp16/bf16/q8_0/q4_0")
    if layers and kv_heads and head_dim:
        kv_gb=2*layers*kv_heads*head_dim*ctx*kv_bytes/1e9; kv_src="结构公式 2×层×KV头×head_dim×ctx×字节"
    else:
        # 经验估算：7B@8k fp16 KV 约 1GB 量级，按参数量与 ctx 线性缩放（GQA 模型实际更小）
        kv_gb=0.018*float(params_b)*(ctx/1024)*kv_bytes; kv_src="经验系数估算（缺层数/KV头数，GQA 模型实际可能更小）"
    overhead_gb=max(0.3,weights_gb*0.05)
    total=weights_gb+kv_gb+overhead_gb
    verdict=None; suggested_gpu_layers=None
    if vram_gb is not None:
        if total<=vram_gb: verdict="FULL_GPU（可全放显存）"
        elif ram_gb is not None and total<=vram_gb+ram_gb: verdict="HYBRID（显存+内存分层，部分层卸载 CPU，会变慢）"
        else: verdict="OOM 风险（显存+内存都不够）"
        if layers and total>vram_gb:
            frac=max(0.0,min(1.0,(vram_gb-kv_gb-overhead_gb)/weights_gb)) if weights_gb else 0
            suggested_gpu_layers=int(layers*frac)
    return {"params_b":round(float(params_b),2),"quant":quant,"bpw":QUANT_BPW[quant],
            "weights_gb":round(weights_gb,2),"weights_source":weights_src,
            "kv_cache_gb":round(kv_gb,2),"kv_source":kv_src,"ctx":ctx,"kv_dtype":kv_dtype,
            "overhead_gb":round(overhead_gb,2),"total_gb":round(total,2),
            "vram_gb":vram_gb,"ram_gb":ram_gb,"verdict":verdict,
            "suggested_gpu_layers":suggested_gpu_layers,
            "note":"估算值：实际占用受引擎实现、碎片、并发会话影响，请留 10–20% 余量"}

def fit_report(models,vram_gb,ram_gb=None,ctx=8192):
    """把一批已扫描/登记模型按显存适配分级（学 llmscan/vram-fit 的 fit 分级思路自写）。"""
    out=[]
    for m in models:
        est=estimate_memory(params_b=m.get("params_b") or m.get("params_b_est"),
                            quant=m.get("quant") or "Q4_K_M",file_size_gb=m.get("size_gb"),
                            ctx=ctx,vram_gb=vram_gb,ram_gb=ram_gb)
        ratio=est["total_gb"]/vram_gb if vram_gb else 9
        grade="great" if ratio<=0.8 else "ok" if ratio<=1.0 else "tight" if ratio<=1.3 else "no"
        out.append({"name":m.get("alias") or m["name"],"grade":grade,
                    "total_gb":est["total_gb"],"verdict":est["verdict"]})
    return sorted(out,key=lambda x:x["total_gb"])

# ---- 推理参数 ----
PARAM_PRESETS={
 "精确":{"temperature":0.2,"top_p":0.9,"top_k":20,"repeat_penalty":1.05,"desc":"事实问答/抽取，少发散"},
 "均衡":{"temperature":0.7,"top_p":0.95,"top_k":40,"repeat_penalty":1.1,"desc":"日常对话默认"},
 "创意":{"temperature":1.1,"top_p":0.98,"top_k":60,"repeat_penalty":1.05,"desc":"写作发散"},
 "代码":{"temperature":0.3,"top_p":0.95,"top_k":40,"repeat_penalty":1.0,"desc":"代码生成，低温保语法"},
}
def validate_params(temperature=0.7,top_p=0.95,top_k=40,repeat_penalty=1.1,
                    ctx=8192,max_tokens=1024,seed=None,preset=None):
    if preset:
        if preset not in PARAM_PRESETS: raise ValueError(f"未知参数预设: {preset}（{list(PARAM_PRESETS)}）")
        base=PARAM_PRESETS[preset]
        temperature,top_p,top_k,repeat_penalty=(base["temperature"],base["top_p"],base["top_k"],base["repeat_penalty"])
    def clamp(v,lo,hi,name):
        v=float(v)
        if not lo<=v<=hi: raise ValueError(f"{name}={v} 超出范围 [{lo},{hi}]")
        return v
    return {"temperature":clamp(temperature,0,2,"temperature"),"top_p":clamp(top_p,0.01,1,"top_p"),
            "top_k":int(clamp(top_k,0,200,"top_k")),"repeat_penalty":clamp(repeat_penalty,0.5,2,"repeat_penalty"),
            "ctx":int(clamp(ctx,256,1048576,"ctx")),"max_tokens":int(clamp(max_tokens,1,131072,"max_tokens")),
            "seed":seed,"preset":preset}

# ---- 本地端点调用（Ollama / OpenAI 兼容即 llama.cpp server 等）----
def _post_json(url,payload,timeout):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8","replace"))
def probe_endpoint(base_url,timeout=5):
    """探测端点：先试 Ollama /api/tags，再试 OpenAI 兼容 /v1/models。连不上诚实返回 ok=False。"""
    base=(base_url or "").strip().rstrip("/")
    if not re.match(r"^https?://[^/\s]+",base): return {"ok":False,"error":f"端点地址不合法: {base_url}"}
    errors=[]
    for style,path in (("ollama","/api/tags"),("openai","/v1/models")):
        try:
            req=urllib.request.Request(base+path)
            with urllib.request.urlopen(req,timeout=timeout) as r:
                obj=json.loads(r.read().decode("utf-8","replace"))
            if style=="ollama":
                names=[m.get("name") for m in obj.get("models",[])]
            else:
                names=[m.get("id") for m in obj.get("data",[])]
            return {"ok":True,"style":style,"base_url":base,"models":names}
        except Exception as e:
            errors.append(f"{path}: {e}")
    return {"ok":False,"base_url":base,"error":"端点无响应（请确认 Ollama/llama-server 已启动）: "+"; ".join(errors)}
def infer(base_url,model,prompt,params=None,style="auto",timeout=300):
    """真调用本地端点。style: ollama=/api/generate；openai=/v1/chat/completions（llama.cpp server 兼容）。
    返回文本与耗时；端点给 token 数时算 tok/s，否则按字数估并标注 estimated。失败抛 RuntimeError。"""
    if not (prompt or "").strip(): raise ValueError("提示词不能为空")
    base=(base_url or "").strip().rstrip("/")
    if not re.match(r"^https?://[^/\s]+",base):
        raise ValueError("未配置推理端点：本软件不内置模型，请先启动 Ollama（默认 http://127.0.0.1:11434）或 llama-server 并填地址")
    p=params or validate_params()
    if style=="auto":
        probe=probe_endpoint(base,timeout=min(timeout,10))
        if not probe["ok"]: raise RuntimeError(probe["error"])
        style=probe["style"]
    t0=time.time()
    try:
        if style=="ollama":
            obj=_post_json(base+"/api/generate",
                {"model":model,"prompt":prompt,"stream":False,
                 "options":{"temperature":p["temperature"],"top_p":p["top_p"],"top_k":p["top_k"],
                            "repeat_penalty":p["repeat_penalty"],"num_ctx":p["ctx"],
                            "num_predict":p["max_tokens"],**({"seed":p["seed"]} if p.get("seed") is not None else {})}},timeout)
            text=obj.get("response",""); gen_tokens=obj.get("eval_count"); prompt_tokens=obj.get("prompt_eval_count")
        elif style=="openai":
            obj=_post_json(base+"/v1/chat/completions",
                {"model":model,"messages":[{"role":"user","content":prompt}],
                 "temperature":p["temperature"],"top_p":p["top_p"],"max_tokens":p["max_tokens"],
                 **({"seed":p["seed"]} if p.get("seed") is not None else {})},timeout)
            text=obj["choices"][0]["message"]["content"]
            usage=obj.get("usage") or {}
            gen_tokens=usage.get("completion_tokens"); prompt_tokens=usage.get("prompt_tokens")
        else: raise ValueError(f"未知端点风格: {style}（auto/ollama/openai）")
    except ValueError: raise
    except Exception as e:
        raise RuntimeError(f"推理端点请求失败（{base}，style={style}，model={model}）：{e}。本软件不内置模型，不编造回复。")
    elapsed=time.time()-t0
    if gen_tokens:
        tps=round(gen_tokens/elapsed,2); tps_src="端点报告 token 数"
    else:
        gen_tokens=None; tps=round(len(text)/elapsed,2) if elapsed else 0; tps_src="按输出字数估算（字/秒，非 token）"
    return {"text":text,"model":model,"style":style,"elapsed_s":round(elapsed,3),
            "gen_tokens":gen_tokens,"prompt_tokens":prompt_tokens,
            "tokens_per_s":tps,"tps_source":tps_src,"params":p}

# ---- 基准测速 ----
DEFAULT_BENCH_PROMPTS=["用一句话介绍你自己。","写一个 Python 快速排序函数。","把这句话翻译成英文：本地推理可以保护隐私。"]
def run_benchmark(base_url,model,prompts=None,repeats=1,params=None,style="auto",timeout=300,history_path=None):
    prompts=prompts or DEFAULT_BENCH_PROMPTS
    if repeats<1: raise ValueError("repeats 至少 1")
    runs=[]
    for i in range(repeats):
        for prompt in prompts:
            r=infer(base_url,model,prompt,params=params,style=style,timeout=timeout)
            runs.append({"prompt":prompt,"elapsed_s":r["elapsed_s"],"gen_tokens":r["gen_tokens"],
                         "tokens_per_s":r["tokens_per_s"],"tps_source":r["tps_source"],
                         "output_chars":len(r["text"])})
    tps=[r["tokens_per_s"] for r in runs]; lat=[r["elapsed_s"] for r in runs]
    summary={"model":model,"base_url":base_url,"runs":len(runs),
             "avg_tokens_per_s":round(sum(tps)/len(tps),2),"min_tokens_per_s":min(tps),"max_tokens_per_s":max(tps),
             "avg_latency_s":round(sum(lat)/len(lat),3),"details":runs,"ts":int(time.time())}
    if history_path: save_benchmark(summary,history_path)
    return summary
def save_benchmark(summary,path):
    hist=load_benchmark_history(path); hist.append(summary)
    os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
    with open(path,"w",encoding="utf-8") as f: json.dump(hist,f,ensure_ascii=False,indent=2)
    return path
def load_benchmark_history(path):
    if not path or not os.path.isfile(path): return []
    with open(path,encoding="utf-8") as f: return json.load(f)
def compare_benchmarks(history):
    """每个模型取最近一次测速，按平均 tok/s 排序对比。"""
    latest={}
    for h in history: latest[h["model"]]=h
    return sorted(({"model":m,"avg_tokens_per_s":h["avg_tokens_per_s"],
                    "avg_latency_s":h["avg_latency_s"],"runs":h["runs"],"ts":h["ts"]}
                   for m,h in latest.items()),key=lambda x:-x["avg_tokens_per_s"])

# ---- 硬件与启动命令 ----
def hardware_info():
    info={"cpu_cores":os.cpu_count(),"ram_gb":None,"gpus":[],"note":""}
    try:
        with open("/proc/meminfo",encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram_gb"]=round(int(line.split()[1])/1048576,1); break
    except OSError:
        try: info["ram_gb"]=round(os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/1e9,1)
        except (ValueError,OSError,AttributeError): pass
    smi=shutil.which("nvidia-smi")
    if smi:
        try:
            out=subprocess.run([smi,"--query-gpu=name,memory.total","--format=csv,noheader,nounits"],
                               capture_output=True,text=True,timeout=10).stdout.strip()
            for line in out.splitlines():
                name,mem=line.rsplit(",",1)
                info["gpus"].append({"name":name.strip(),"vram_gb":round(int(mem)/1024,1),"vendor":"NVIDIA"})
        except Exception as e:
            info["note"]=f"nvidia-smi 调用失败: {e}"
    if not info["gpus"]:
        info["note"]=(info["note"]+" 未检测到 NVIDIA GPU（nvidia-smi 不存在或无卡）；AMD/Apple 显存请手动填写估算，"
                      "本软件不假装检测到。").strip()
    info["engines"]={n:shutil.which(n) for n in ("ollama","llama-server","llama-cli")}
    return info
def launch_command(model_path=None,ollama_model=None,ctx=8192,gpu_layers=None,port=8080,kv_dtype=None):
    """生成可复制的启动命令（只生成不执行，避免擅自起服务占资源）。"""
    if ollama_model:
        return {"engine":"ollama","command":f"ollama run {ollama_model}",
                "note":f"Ollama 服务默认 http://127.0.0.1:11434；ctx 等参数在推理请求 options 里传（本软件已支持）"}
    if not model_path: raise ValueError("需要 model_path（llama.cpp）或 ollama_model 之一")
    parts=["llama-server","-m",f'"{model_path}"',"-c",str(ctx),"--port",str(port)]
    if gpu_layers is not None: parts+=["-ngl",str(gpu_layers)]
    if kv_dtype and kv_dtype.lower() in ("q8_0","q4_0"):
        parts+=["-ctk",kv_dtype.lower(),"-ctv",kv_dtype.lower(),"--flash-attn"]
    return {"engine":"llama.cpp","command":" ".join(parts),
            "note":f"启动后本软件端点填 http://127.0.0.1:{port}（OpenAI 兼容风格）"}

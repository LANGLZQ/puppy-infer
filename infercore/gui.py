import os, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from . import core, __version__
BG="#f4f7fb"; ACC="#3b82f6"; FG="#1f2937"
def run():
    root=tk.Tk(); root.title(f"小狗推理 v{__version__}"); root.geometry("920x700"); root.configure(bg=BG)
    reg=core.ModelRegistry(os.path.join(os.getcwd(),"models.json"))
    tk.Label(root,text="小狗推理",font=("",18,"bold"),bg=BG,fg=FG).pack(anchor="w",padx=14,pady=8)
    tk.Label(root,text="本地模型管理：扫描登记、显存估算、调用 Ollama/llama.cpp 端点、基准测速。本软件不内置模型。",
             bg=BG,fg="#555").pack(anchor="w",padx=14)
    # 模型区
    g1=tk.LabelFrame(root,text="模型注册表",bg=BG,fg=FG); g1.pack(fill="both",expand=True,padx=14,pady=6)
    lst=tk.Listbox(g1,height=8,bg="white",fg=FG,font=("",10)); lst.pack(fill="both",expand=True,padx=8,pady=8)
    # 参数区
    g2=tk.LabelFrame(root,text="推理端点与参数",bg=BG,fg=FG); g2.pack(fill="x",padx=14,pady=4)
    row=tk.Frame(g2,bg=BG); row.pack(fill="x",padx=8,pady=6)
    tk.Label(row,text="端点",bg=BG,fg=FG).pack(side="left")
    endpoint=tk.Entry(row,width=28,bg="white",fg=FG); endpoint.insert(0,"http://127.0.0.1:11434"); endpoint.pack(side="left",padx=4)
    tk.Label(row,text="模型名",bg=BG,fg=FG).pack(side="left",padx=(8,2))
    model=tk.Entry(row,width=22,bg="white",fg=FG); model.pack(side="left")
    tk.Label(row,text="预设",bg=BG,fg=FG).pack(side="left",padx=(8,2))
    preset=ttk.Combobox(row,values=list(core.PARAM_PRESETS),state="readonly",width=8); preset.set("均衡"); preset.pack(side="left")
    tk.Label(row,text="显存GB",bg=BG,fg=FG).pack(side="left",padx=(8,2))
    vram=tk.Spinbox(row,from_=1,to=256,increment=1,width=6); vram.delete(0,"end"); vram.insert(0,"12"); vram.pack(side="left")
    # 提示词与输出
    g3=tk.LabelFrame(root,text="提示词 / 输出",bg=BG,fg=FG); g3.pack(fill="both",expand=True,padx=14,pady=4)
    prompt=tk.Text(g3,height=3,font=("",11),bg="white",fg=FG); prompt.pack(fill="x",padx=8,pady=6)
    prompt.insert("1.0","用一句话介绍本地推理的好处。")
    out=tk.Text(g3,height=7,font=("",11),bg="white",fg=FG); out.pack(fill="both",expand=True,padx=8,pady=6)
    status=tk.Label(root,text="",bg=BG,fg="#555"); status.pack(pady=2)
    def show(text):
        out.delete("1.0","end"); out.insert("1.0",text)
    def refresh():
        lst.delete(0,"end")
        for r in reg.search():
            lst.insert("end",f"{r['alias']}  {r['size_gb']}GB  量化={r.get('quant') or '?'}  参数={r.get('params_b') or r.get('params_b_est') or '?'}B  {r['path']}")
        if not reg.models: lst.insert("end","（暂无登记，点「扫描登记」选择模型目录）")
    def guard(fn):
        def wrap():
            try: fn()
            except Exception as e: messagebox.showwarning("提示",str(e)); status.config(text=str(e)[:90])
        return wrap
    @guard
    def scan_register():
        folder=filedialog.askdirectory(title="选择模型目录")
        if not folder: return
        r=reg.add_scan(folder); reg.save(); refresh()
        status.config(text=f"扫描登记 {len(r['added'])} 个，跳过 {len(r['skipped'])} 个")
    @guard
    def estimate_selected():
        sel=lst.curselection()
        if not sel: raise ValueError("先在列表选中一个模型")
        rec=reg.search()[sel[0]]
        est=core.estimate_memory(params_b=rec.get("params_b") or rec.get("params_b_est"),
            quant=rec.get("quant") or "Q4_K_M",file_size_gb=rec["size_gb"],vram_gb=float(vram.get()))
        show(f"{rec['alias']}\n权重 {est['weights_gb']}GB（{est['weights_source']}）\n"
             f"KV缓存 {est['kv_cache_gb']}GB（ctx={est['ctx']}，{est['kv_source']}）\n"
             f"开销 {est['overhead_gb']}GB，总计约 {est['total_gb']}GB\n判定：{est['verdict']}\n{est['note']}")
    @guard
    def probe():
        r=core.probe_endpoint(endpoint.get().strip())
        show(str(r)); status.config(text="端点可用" if r["ok"] else "端点无响应，请先启动 Ollama/llama-server")
        if r["ok"] and r["models"] and not model.get(): model.insert(0,r["models"][0])
    @guard
    def do_infer():
        if not model.get().strip(): raise ValueError("填模型名（端点里的模型名，如 qwen2.5:7b）")
        params=core.validate_params(preset=preset.get())
        r=core.infer(endpoint.get().strip(),model.get().strip(),prompt.get("1.0","end").strip(),params=params)
        show(r["text"]); status.config(text=f"{r['style']} {r['elapsed_s']}s {r['tokens_per_s']} tok/s（{r['tps_source']}）")
    @guard
    def do_bench():
        if not model.get().strip(): raise ValueError("填模型名")
        s=core.run_benchmark(endpoint.get().strip(),model.get().strip(),
                             history_path=os.path.join(os.getcwd(),"bench_history.json"))
        show(f"模型 {s['model']} 共 {s['runs']} 次\n平均 {s['avg_tokens_per_s']} tok/s"
             f"（{s['min_tokens_per_s']}–{s['max_tokens_per_s']}）\n平均延迟 {s['avg_latency_s']}s\n已记录到 bench_history.json")
    @guard
    def hardware():
        h=core.hardware_info()
        show(f"CPU {h['cpu_cores']} 核，内存 {h['ram_gb']}GB\nGPU: {h['gpus'] or '未检测到'}\n"
             f"引擎: {h['engines']}\n{h['note']}")
    bar=tk.Frame(root,bg=BG); bar.pack(pady=8)
    for label,fn in [("扫描登记",scan_register),("显存估算",estimate_selected),("探测端点",probe),
                     ("推理",do_infer),("基准测速",do_bench),("硬件检测",hardware)]:
        tk.Button(bar,text=label,command=fn,bg=ACC,fg="white",padx=10,pady=5).pack(side="left",padx=4)
    tk.Label(root,text="无广告无会员。推理需自备 Ollama/llama.cpp 服务，本软件不内置模型、不编造回复。",
             bg=BG,fg="#888").pack()
    refresh(); root.mainloop()

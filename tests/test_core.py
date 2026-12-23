import json, os, struct, sys, tempfile, threading, unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
from infercore import core
def mk_gguf(d,name="Qwen2.5-7B-Instruct-Q4_K_M.gguf",size=4096):
    p=os.path.join(d,name)
    with open(p,"wb") as f:
        f.write(b"GGUF"+struct.pack("<IQQ",3,291,24)); f.write(b"\x00"*(size-24))
    return p
class T(unittest.TestCase):
    def test_parse_filename(self):
        m=core.parse_model_filename("Qwen3-35B-A3B-Q4_K_M.gguf")
        self.assertEqual((m["quant"],m["params_b"],m["active_params_b"],m["family"]),("Q4_K_M",35.0,3.0,"qwen"))
        m2=core.parse_model_filename("model.safetensors")
        self.assertIsNone(m2["quant"]); self.assertIsNone(m2["params_b"])
    def test_gguf_header(self):
        with tempfile.TemporaryDirectory() as d:
            h=core.read_gguf_header(mk_gguf(d))
            self.assertTrue(h["ok"]); self.assertEqual((h["gguf_version"],h["tensor_count"]),(3,291))
            bad=os.path.join(d,"bad.gguf")
            with open(bad,"wb") as f: f.write(b"NOPE"+b"\x00"*40)
            self.assertFalse(core.read_gguf_header(bad)["ok"])
    def test_scan_and_registry(self):
        with tempfile.TemporaryDirectory() as d:
            mk_gguf(d); mk_gguf(d,"llama-3.1-8B-Q8_0.gguf",8192)
            with open(os.path.join(d,"readme.txt"),"w") as f: f.write("x")
            with open(os.path.join(d,"mmproj-model-f16.gguf"),"wb") as f: f.write(b"GGUF"+b"\x00"*100)
            models=core.scan_models(d); self.assertEqual(len(models),2)
            reg=core.ModelRegistry(os.path.join(d,"models.json")); r=reg.add_scan(d)
            self.assertEqual(len(r["added"]),2); reg.save()
            reg2=core.ModelRegistry(os.path.join(d,"models.json"))
            self.assertEqual(len(reg2.search(quant="Q8_0")),1)
            self.assertEqual(len(reg2.search(family="qwen")),1)
            self.assertTrue(all(x["status"]=="ok" for x in reg2.verify_files()))
            self.assertRaises(ValueError,lambda:reg2.add(models[0]["path"]))
            reg2.remove(models[0]["name"]); self.assertEqual(len(reg2.models),1)
    def test_estimate_weights_and_kv_formula(self):
        est=core.estimate_memory(params_b=7,quant="Q4_K_M",ctx=8192,layers=28,kv_heads=4,head_dim=128,vram_gb=12)
        self.assertAlmostEqual(est["weights_gb"],7*4.85/8,delta=0.01)
        self.assertAlmostEqual(est["kv_cache_gb"],2*28*4*128*8192*2/1e9,delta=0.01)
        self.assertIn("FULL_GPU",est["verdict"])
    def test_estimate_oom_and_hybrid_and_layers(self):
        est=core.estimate_memory(params_b=70,quant="Q4_K_M",ctx=8192,layers=80,vram_gb=12,ram_gb=64)
        self.assertIn("HYBRID",est["verdict"]); self.assertIsNotNone(est["suggested_gpu_layers"])
        self.assertLess(est["suggested_gpu_layers"],80)
        est2=core.estimate_memory(params_b=70,quant="F16",vram_gb=12,ram_gb=32)
        self.assertIn("OOM",est2["verdict"])
        self.assertRaises(ValueError,lambda:core.estimate_memory())
        self.assertRaises(ValueError,lambda:core.estimate_memory(params_b=7,quant="Q99"))
    def test_estimate_from_file_size(self):
        est=core.estimate_memory(file_size_gb=4.68,quant="Q4_K_M")
        self.assertEqual(est["weights_gb"],4.68); self.assertAlmostEqual(est["params_b"],7.72,delta=0.05)
    def test_fit_report_grades(self):
        models=[{"name":"a-7B.gguf","size_gb":4.0,"params_b":7,"quant":"Q4_K_M"},
                {"name":"b-70B.gguf","size_gb":40.0,"params_b":70,"quant":"Q4_K_M"}]
        rep=core.fit_report(models,vram_gb=12,ram_gb=64)
        self.assertEqual(rep[0]["grade"],"great"); self.assertEqual(rep[1]["grade"],"no")
    def test_validate_params(self):
        p=core.validate_params(preset="代码"); self.assertEqual(p["temperature"],0.3)
        self.assertRaises(ValueError,lambda:core.validate_params(temperature=9))
        self.assertRaises(ValueError,lambda:core.validate_params(preset="nope"))
        self.assertRaises(ValueError,lambda:core.validate_params(ctx=10))
    def test_probe_honest_failure(self):
        r=core.probe_endpoint("http://127.0.0.1:9",timeout=2)
        self.assertFalse(r["ok"]); self.assertIn("error",r)
        self.assertFalse(core.probe_endpoint("not-a-url")["ok"])
    def test_infer_honest_without_endpoint(self):
        self.assertRaises(ValueError,lambda:core.infer("","m","你好"))
        with self.assertRaises(RuntimeError) as cm:
            core.infer("http://127.0.0.1:9","m","你好",style="ollama",timeout=2)
        self.assertIn("不编造",str(cm.exception))
    def _fake_server(self,style):
        from http.server import BaseHTTPRequestHandler,HTTPServer
        seen={}
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                obj={"models":[{"name":"fake:7b"}]} if self.path=="/api/tags" else {"data":[{"id":"fake-7b"}]}
                data=json.dumps(obj).encode(); self.send_response(200)
                self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers()
                self.wfile.write(data)
            def do_POST(self):
                seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if self.path=="/api/generate":
                    obj={"response":"你好，我是本地模型。","eval_count":20,"prompt_eval_count":5}
                else:
                    obj={"choices":[{"message":{"content":"Hello local."}}],
                         "usage":{"completion_tokens":10,"prompt_tokens":4}}
                data=json.dumps(obj).encode(); self.send_response(200)
                self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers()
                self.wfile.write(data)
            def log_message(self,*a): pass
        srv=HTTPServer(("127.0.0.1",0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
        return srv,seen
    def test_infer_ollama_and_openai_fake_endpoint(self):
        srv,seen=self._fake_server("ollama")
        try:
            base=f"http://127.0.0.1:{srv.server_port}"
            probe=core.probe_endpoint(base); self.assertTrue(probe["ok"]); self.assertEqual(probe["style"],"ollama")
            r=core.infer(base,"fake:7b","你好",params=core.validate_params(preset="精确"))
            self.assertIn("本地模型",r["text"]); self.assertEqual(r["gen_tokens"],20)
            self.assertEqual(seen["options"]["temperature"],0.2)
            r2=core.infer(base,"fake-7b","hi",style="openai")
            self.assertEqual(r2["text"],"Hello local."); self.assertEqual(r2["gen_tokens"],10)
        finally: srv.shutdown(); srv.server_close()
    def test_benchmark_and_history(self):
        srv,_=self._fake_server("ollama")
        try:
            base=f"http://127.0.0.1:{srv.server_port}"
            with tempfile.TemporaryDirectory() as d:
                hist=os.path.join(d,"bench.json")
                s=core.run_benchmark(base,"fake:7b",prompts=["问题一","问题二"],repeats=2,history_path=hist)
                self.assertEqual(s["runs"],4); self.assertGreater(s["avg_tokens_per_s"],0)
                loaded=core.load_benchmark_history(hist); self.assertEqual(len(loaded),1)
                comp=core.compare_benchmarks(loaded); self.assertEqual(comp[0]["model"],"fake:7b")
        finally: srv.shutdown(); srv.server_close()
    def test_hardware_and_launch_command(self):
        h=core.hardware_info(); self.assertIn("cpu_cores",h); self.assertIn("ollama",h["engines"])
        c=core.launch_command(model_path="/m/qwen.gguf",ctx=8192,gpu_layers=28,kv_dtype="q8_0")
        self.assertIn("llama-server",c["command"]); self.assertIn("-ngl 28",c["command"]); self.assertIn("-ctk q8_0",c["command"])
        self.assertIn("ollama run",core.launch_command(ollama_model="qwen2.5:7b")["command"])
        self.assertRaises(ValueError,lambda:core.launch_command())
    def test_version(self):
        from infercore import __version__; self.assertEqual(__version__,"1.0.0")
        from infercore.cli import main
        with self.assertRaises(SystemExit) as cm: main(["--version"])
        self.assertEqual(cm.exception.code,0)
if __name__=="__main__": unittest.main()

#!/usr/bin/env python3
import subprocess, sys
cmd=[sys.executable,"-m","PyInstaller","--noconfirm","--onefile","--windowed","--name","puppy-infer","--collect-all","infercore","puppy_infer.py"]
print("Running:"," ".join(cmd)); raise SystemExit(subprocess.call(cmd))

"""Extend a still-unqualified frozen reference without changing its proposal."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
where=HERE/'full/20261116/reference/frozen'
while True:
    p=where/'reference_summary.json'
    if p.exists():
        try:s=json.loads(p.read_text())
        except json.JSONDecodeError:s={}
        if s.get('status')=='complete':break
        if s.get('n',0)>=20480 and (where/'reference_population.npz').exists():
            subprocess.run([sys.executable,str(HERE/'production_hcp.py'),'resume_reference',
                '--batch-size','1024','--workers','3','--max-reference-batches','64'],check=True)
            break
    time.sleep(1)

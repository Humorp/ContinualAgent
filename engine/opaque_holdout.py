"""Fresh rule-instance tests with task/SKU identifiers hiding phase labels."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from continual_stream import digest
from second_cycle_stream import generate

def opaque(path:Path,seed:int,source:Path|None=None):
    payload=(json.loads(source.read_text(encoding="utf-8")) if source else generate(path,seed))
    original_sha=payload["sha256"]
    payload.pop("sha256")
    for index,row in enumerate(payload["entries"]):
        row["task_id"]="T-"+hashlib.sha256(f"task:{seed}:{index}".encode()).hexdigest()[:16]
        row["sku"]="P-"+hashlib.sha256(f"sku:{seed}:{index}".encode()).hexdigest()[:16]
    payload["identifier_policy"]="opaque task and SKU hashes; phase labels remain private to runner"
    if source:
        payload["source_manifest_sha256"]=original_sha
        payload["identifier_seed"]=seed
    payload["sha256"]=digest(payload)
    path.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    return payload

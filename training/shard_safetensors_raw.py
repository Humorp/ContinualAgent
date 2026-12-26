"""Split a large safetensors file into byte-identical tensor shards on disk."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path


def plan(source: Path, max_shard_bytes: int) -> tuple[bytes, list[list[tuple[str, dict]]]]:
    if max_shard_bytes < 1:
        raise ValueError("max_shard_bytes must be positive")
    with source.open("rb") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header_bytes = file.read(header_size)
    header = json.loads(header_bytes)
    tensors = sorted(((name, meta) for name, meta in header.items()
                      if name != "__metadata__"),
                     key=lambda pair: pair[1]["data_offsets"][0])
    offset = 0
    groups: list[list[tuple[str, dict]]] = []
    current: list[tuple[str, dict]] = []
    size = 0
    for name, meta in tensors:
        start, end = meta["data_offsets"]
        if start != offset or end < start:
            raise ValueError(f"Noncontiguous tensor offsets near {name}")
        offset = end
        length = end - start
        if current and size + length > max_shard_bytes:
            groups.append(current)
            current, size = [], 0
        current.append((name, meta))
        size += length
    if current:
        groups.append(current)
    if source.stat().st_size != 8 + header_size + offset:
        raise ValueError("Source body length differs from safetensors header")
    return header_bytes, groups


def shard(source: Path, target: Path, *, max_shard_bytes: int,
          expected_sha256: str, plan_only: bool = False) -> dict:
    header_bytes, groups = plan(source, max_shard_bytes)
    source_metadata = json.loads(header_bytes).get("__metadata__")
    total = sum(meta["data_offsets"][1] - meta["data_offsets"][0]
                for group in groups for _, meta in group)
    result = {"source": str(source), "target": str(target),
              "source_sha256": expected_sha256.lower(),
              "shards": len(groups), "tensors": sum(map(len, groups)),
              "tensor_bytes": total,
              "largest_shard_tensor_bytes": max(
                  meta["data_offsets"][1] - meta["data_offsets"][0]
                  for group in groups for _, meta in group)}
    if plan_only:
        return result
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Target directory must be empty")
    target.mkdir(parents=True, exist_ok=True)
    for path in source.parent.iterdir():
        if path.is_file() and path.name not in {
                source.name, "model.safetensors.index.json"}:
            shutil.copy2(path, target / path.name)
    original_hasher = hashlib.sha256()
    original_hasher.update(struct.pack("<Q", len(header_bytes)))
    original_hasher.update(header_bytes)
    weight_map = {}
    shard_hashes = {}
    count = len(groups)
    with source.open("rb") as reader:
        body_start = 8 + len(header_bytes)
        for number, group in enumerate(groups, 1):
            filename = f"model-{number:05d}-of-{count:05d}.safetensors"
            shard_header = ({"__metadata__": source_metadata}
                            if source_metadata else {})
            write_offset = 0
            for name, meta in group:
                length = meta["data_offsets"][1] - meta["data_offsets"][0]
                shard_header[name] = {**meta,
                                      "data_offsets": [write_offset,
                                                       write_offset + length]}
                weight_map[name] = filename
                write_offset += length
            raw_header = json.dumps(shard_header, separators=(",", ":"),
                                    ensure_ascii=False).encode()
            raw_header += b" " * ((-len(raw_header)) % 8)
            partial = target / (filename + ".partial")
            with partial.open("wb") as writer:
                writer.write(struct.pack("<Q", len(raw_header)))
                writer.write(raw_header)
                for _, meta in group:
                    start, end = meta["data_offsets"]
                    reader.seek(body_start + start)
                    remaining = end - start
                    while remaining:
                        chunk = reader.read(min(16 * 2**20, remaining))
                        if not chunk:
                            raise IOError("Unexpected end of source tensor")
                        writer.write(chunk)
                        original_hasher.update(chunk)
                        remaining -= len(chunk)
            partial.replace(target / filename)
            shard_hasher = hashlib.sha256()
            with (target / filename).open("rb") as written:
                for chunk in iter(lambda: written.read(16 * 2**20), b""):
                    shard_hasher.update(chunk)
            shard_hashes[filename] = shard_hasher.hexdigest()
            print(f"Wrote {number}/{count}: {filename}", flush=True)
    actual = original_hasher.hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError(f"Source hash mismatch: {actual}")
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total},
                    "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8")
    result["shard_sha256"] = shard_hashes
    (target / "shard_provenance.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--max-shard-gib", type=float, default=3.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(shard(args.source, args.target,
                           max_shard_bytes=int(args.max_shard_gib * 2**30),
                           expected_sha256=args.expected_sha256,
                           plan_only=args.plan_only), indent=2))

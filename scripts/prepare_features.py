#!/usr/bin/env python3
from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cachetraj.semantics import serialize_summary, stable_anonymous_id, summarize_browser_log


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare packet sequences and anonymized cache-semantic summaries.")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with sample_id,domain,category,condition,interval,split,pcap_path,browser_log_path.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=5000)
    parser.add_argument("--anonymize-domains", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def is_private_ipv4(addr: str) -> bool:
    return addr.startswith("10.") or addr.startswith("192.168.") or any(addr.startswith(f"172.{i}.") for i in range(16, 32))


def signed_sequence_from_pcap(path: Path, seq_len: int) -> np.ndarray:
    values = []
    with path.open("rb") as handle:
        reader = dpkt.pcap.Reader(handle)
        linktype = reader.datalink()
        for _, raw in reader:
            try:
                if linktype == dpkt.pcap.DLT_EN10MB:
                    packet = dpkt.ethernet.Ethernet(raw).data
                elif hasattr(dpkt.pcap, "DLT_RAW") and linktype == dpkt.pcap.DLT_RAW:
                    packet = dpkt.ip.IP(raw)
                else:
                    continue
            except Exception:
                continue
            if not isinstance(packet, dpkt.ip.IP):
                continue
            src = socket.inet_ntoa(packet.src)
            dst = socket.inet_ntoa(packet.dst)
            if is_private_ipv4(src):
                sign = 1
            elif is_private_ipv4(dst):
                sign = -1
            else:
                sport = getattr(packet.data, "sport", None)
                dport = getattr(packet.data, "dport", None)
                sign = 1 if dport == 443 else -1 if sport == 443 else 0
            if sign == 0:
                continue
            values.append(max(-32767, min(32767, sign * int(packet.len))))
            if len(values) >= seq_len:
                break
    out = np.zeros(seq_len, dtype=np.int16)
    if values:
        out[: len(values)] = np.asarray(values, dtype=np.int16)
    return out


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.manifest)
    sequences = []
    semantic_rows = []
    for _, row in metadata.iterrows():
        sequences.append(signed_sequence_from_pcap(Path(row["pcap_path"]), args.seq_len))
        domain = str(row.get("domain", ""))
        site_id = stable_anonymous_id(domain) if args.anonymize_domains else domain
        metadata.loc[_, "domain"] = site_id
        log_path = Path(str(row.get("browser_log_path", "")))
        if log_path.exists():
            summary = summarize_browser_log(log_path, str(row["sample_id"]), site_id=site_id)
            semantic_rows.append({**summary, "semantic_text": serialize_summary(summary)})
    np.savez_compressed(args.output_dir / "sequences_int16.npz", sequences=np.stack(sequences), sample_id=metadata["sample_id"].astype(str).to_numpy())
    metadata.drop(columns=[c for c in ["pcap_path", "browser_log_path"] if c in metadata.columns]).to_csv(args.output_dir / "metadata.csv", index=False)
    if semantic_rows:
        pd.DataFrame(semantic_rows).to_csv(args.output_dir / "semantic_summary.csv", index=False)
    print(f"Wrote features to {args.output_dir}")


if __name__ == "__main__":
    main()

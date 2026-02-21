#!/usr/bin/env python3
import argparse, gzip, re, os
from collections import defaultdict, Counter
from pathlib import Path
from io import StringIO
from intervaltree import IntervalTree
import numpy as np
import pandas as pd
from Bio import SeqIO


def open_maybe_gz(path, mode="rt"):
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def parse_bedrmod_header_and_df(path):
    header = {}
    data_lines = []
    with open_maybe_gz(path) as f:
        for line in f:
            if line.startswith("#"):
                m = re.match(r"^#([^=]+)=(.*)$", line.strip())
                if m:
                    header[m.group(1).strip()] = m.group(2).strip()
                continue
            if line.strip():
                data_lines.append(line)

    df = pd.read_csv(StringIO("".join(data_lines)), sep="\t", header=None,
                     dtype={0: str, 5: str}, comment=None)
    if df.shape[1] < 11:
        raise ValueError(f"Expected >=11 columns, got {df.shape[1]}")
    df = df.iloc[:, :11].copy()
    df.columns = ["chrom","chromStart","chromEnd","mod_short","score","strand",
                  "thickStart","thickEnd","itemRgb","coverage","frequency"]
    return header, df


def parse_gtf_exons(gtf_path):
    tx_exons = defaultdict(list)

    def get_attr(attrs, key):
        m = re.search(rf'{key} "([^"]+)"', attrs)
        return m.group(1) if m else None

    with open_maybe_gz(gtf_path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            chrom, _, feature, start, end, _, strand, _, attrs = line.rstrip("\n").split("\t")
            if feature != "exon":
                continue
            tid = get_attr(attrs, "transcript_id")
            gid = get_attr(attrs, "gene_id")
            if tid is None:
                continue
            tx_exons[tid].append((chrom, strand, gid, int(start) - 1, int(end)))

    exons_by_tx = {}
    for tid, rows in tx_exons.items():
        chrom, strand, gid = rows[0][0], rows[0][1], rows[0][2]
        exons = [(r[3], r[4]) for r in rows]
        exons.sort(key=lambda x: x[0], reverse=(strand == "-"))
        exons_by_tx[tid] = {"chrom": chrom, "strand": strand, "gene_id": gid, "exons": exons}

    return exons_by_tx


def build_exon_interval_index(exons_by_tx):
    trees = defaultdict(IntervalTree)
    for tid, info in exons_by_tx.items():
        chrom, strand, gid, exons = info["chrom"], info["strand"], info["gene_id"], info["exons"]
        offset0 = 0
        for (s, e) in exons:
            trees[(chrom, strand)].addi(s, e, (tid, s, e, offset0, gid))
            offset0 += (e - s)
    return trees


def load_cdna_sequences(cdna_fa):
    seqs = {}
    for rec in SeqIO.parse(open_maybe_gz(cdna_fa), "fasta"):
        tid = rec.id.split(".")[0]
        seqs[tid] = str(rec.seq).upper().replace("T", "U")
    return seqs


def make_seq_decoded(seq_raw, mod_by_pos1):
    out = []
    for i, base in enumerate(seq_raw, start=1):
        out.append(f"[{mod_by_pos1[i]['mod_short']}]" if i in mod_by_pos1 else base)
    return "".join(out)


def process_bedrmod(bedrmod_path, trees, tx_seqs, min_frequency):
    header, bed = parse_bedrmod_header_and_df(bedrmod_path)
    mods_by_tx = defaultdict(dict)

    for row in bed.itertuples(index=False):
        chrom     = str(row.chrom)
        strand    = row.strand
        start     = int(row.chromStart)
        end       = int(row.chromEnd)
        mod_short = str(row.mod_short)
        score     = float(row.score) if str(row.score) != "." else np.nan
        coverage  = int(row.coverage) if str(row.coverage).isdigit() else 0
        frequency = float(row.frequency)

        if frequency < min_frequency:
            continue

        for gpos in range(start, end):
            hits = trees.get((chrom, strand), IntervalTree()).overlap(gpos, gpos + 1)
            for iv in hits:
                tid, exon_s, exon_e, exon_tx_offset0, gid = iv.data
                seq = tx_seqs.get(tid)
                if not seq:
                    continue
                idx_in_exon0 = gpos - exon_s if strand == "+" else (exon_e - 1) - gpos
                pos1 = exon_tx_offset0 + idx_in_exon0 + 1
                if pos1 < 1 or pos1 > len(seq):
                    continue
                prev = mods_by_tx[tid].get(pos1)
                if (prev is None) or (np.nan_to_num(score, nan=-1) > np.nan_to_num(prev["score"], nan=-1)):
                    mods_by_tx[tid][pos1] = {
                        "mod_short": mod_short, "frequency": frequency,
                        "coverage": coverage, "score": score,
                        "gene_id": gid, "chrom": chrom,
                        "strand": strand, "gpos0": gpos
                    }

    molecule_rows, position_rows = [], []

    for tid, modmap in mods_by_tx.items():
        seq_raw = tx_seqs.get(tid)
        if not seq_raw:
            continue
        length      = len(seq_raw)
        base_counts = Counter(seq_raw)
        mod_counts  = Counter([v["mod_short"] for v in modmap.values()])
        seq_decoded = make_seq_decoded(seq_raw, modmap)

        molecule_rows.append({
            "transcript_id": tid,
            "gene_id": next(iter(modmap.values()))["gene_id"] if modmap else None,
            "source_file": Path(bedrmod_path).name,
            "assembly": header.get("assembly"),
            "annotation_source": header.get("annotation_source"),
            "annotation_version": header.get("annotation_version"),
            "length": length,
            "seq_raw": seq_raw,
            "seq_decoded": seq_decoded,
            "n_modified_positions_any": len(modmap),
            "n_A": base_counts.get("A", 0),
            "n_C": base_counts.get("C", 0),
            "n_G": base_counts.get("G", 0),
            "n_U": base_counts.get("U", 0),
            "n_m6A": mod_counts.get("m6A", 0),
            "n_m5C": mod_counts.get("m5C", 0),
            "n_Y":   mod_counts.get("Y", 0),
        })

        for pos1 in range(1, length + 1):
            info = modmap.get(pos1)
            position_rows.append({
                "transcript_id": tid,
                "pos1": pos1,
                "base": seq_raw[pos1 - 1],
                "mod_short": info["mod_short"] if info else None,
                "frequency": info["frequency"] if info else np.nan,
                "coverage": info["coverage"] if info else np.nan,
                "score": info["score"] if info else np.nan,
                "is_any_mod": int(info is not None),
                "is_m6A": int(info is not None and info["mod_short"] == "m6A"),
                "is_m5C": int(info is not None and info["mod_short"] == "m5C"),
                "is_psi": int(info is not None and info["mod_short"] == "Y"),
            })

    return header, molecule_rows, position_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bedrmod_dir", required=True)
    ap.add_argument("--gtf",         required=True)
    ap.add_argument("--cdna_fa",     required=True)
    ap.add_argument("--out_folder", default="Results")
    ap.add_argument("--out_prefix",  default="scimodom_overlay")
    ap.add_argument("--min_frequency", type=float, default=0.0)
    args = ap.parse_args()

    print("Loading GTF...")
    exons_by_tx = parse_gtf_exons(args.gtf)
    print("Building interval index...")
    trees = build_exon_interval_index(exons_by_tx)
    print("Loading cDNA sequences...")
    tx_seqs = load_cdna_sequences(args.cdna_fa)

    bedrmod_files = sorted(
        f for f in Path(args.bedrmod_dir).iterdir()
        if f.name.endswith(".bedrmod") or f.name.endswith(".bedrmod.gz")
    )

    if not bedrmod_files:
        print(f"No .bedrmod files found in {args.bedrmod_dir}")
        return

    os.makedirs(args.out_folder, exist_ok=True)

    for bedrmod_path in bedrmod_files:
        print(f"\nProcessing: {bedrmod_path.name}")
        stem = bedrmod_path.name.replace(".bedrmod.gz", "").replace(".bedrmod", "")
        out_prefix = f"{args.out_prefix}_{stem}"

        try:
            _, molecule_rows, position_rows = process_bedrmod(
                bedrmod_path, trees, tx_seqs, args.min_frequency
            )
        except Exception as e:
            print(f"  SKIPPED: {e}")
            continue

        out_mol = f"./{args.out_folder}/{out_prefix}_molecules.csv"
        out_pos = f"./{args.out_folder}/{out_prefix}_positions.csv"
        pd.DataFrame(molecule_rows).to_csv(out_mol, index=False)
        pd.DataFrame(position_rows).to_csv(out_pos, index=False)
        print(f" {out_mol}")
        print(f" {out_pos}")


if __name__ == "__main__":
    main()

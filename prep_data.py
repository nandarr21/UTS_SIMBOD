import argparse
import json
import os

from data_utils import agregasi_mentah


def main():
    ap = argparse.ArgumentParser(description="Agregasi data 311 menjadi data harian.")
    ap.add_argument("csv", help="path CSV mentah 311")
    ap.add_argument("--out", default="data/harian.csv.gz")
    ap.add_argument("--top", type=int, default=12, help="jumlah jenis pengaduan teratas")
    ap.add_argument("--chunk", type=int, default=500_000)
    args = ap.parse_args()

    df, info = agregasi_mentah(args.csv, chunksize=args.chunk, top_n=args.top,
                               progres=lambda n: print(f"  {n:,} baris dibaca...", flush=True))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    print(f"Tersimpan: {args.out} ({len(df):,} baris)")


if __name__ == "__main__":
    main()

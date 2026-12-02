"""Count, per model, the words it said that the other model did not, from smith_waterman.py --redirect-unaligned output.

Every unaligned word of a model falls into one of:
  only_this_model          - the other model said nothing at that time
  different_word_in_other  - the other model said a different word at that time
  no_timestamp             - the word has no timestamp, so it cannot be placed

Words seen more than X times (all categories together) are written to the CSV,
first for manifest 1, then for manifest 2, each sorted by count.

With --whole-transcript, timestamps are ignored: a word is counted when a model said it and the
word appears nowhere in the other model's transcript of the same audio (needs text_1/text_2,
i.e. a file made by the current smith_waterman.py).

Example:
  python count_unaligned_words.py SpeD-GabiP-canary.jsonl 50 --name-1 SpeD --name-2 canary -o counts.csv
  python count_unaligned_words.py SpeD-GabiP-canary.jsonl 50 --name-1 SpeD --name-2 canary --whole-transcript
"""
import argparse
import csv
import os
import sys
from collections import Counter

try:
    import orjson
    loads = orjson.loads
except ImportError:
    import json
    loads = json.loads

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

KINDS = ("only_this_model", "different_word_in_other", "no_timestamp")
MIN_DUR = 0.02  # zero-length words still need a width to overlap anything


def intervals(words):
    out = []
    for w in words:
        ts = w.get("timestamp")
        if ts:
            s, e = float(ts[0]), float(ts[1])
            out.append((s, max(e, s + MIN_DUR)))
        else:
            out.append(None)
    return out


def classify(words, own, other, counts):
    for w, iv in zip(words, own):
        if iv is None:
            kind = "no_timestamp"
        elif any(o is not None and min(iv[1], o[1]) > max(iv[0], o[0]) for o in other):
            kind = "different_word_in_other"
        else:
            kind = "only_this_model"
        counts[kind][w.get("word", "")] += 1


def missing_in_other(words, other_words, occ, docs):
    other = set(other_words)
    missing = [w for w in words if w not in other]
    occ.update(missing)
    docs.update(set(missing))


def write_whole_transcript(writer, names, sides, x):
    writer.writerow(["model", "word", "count", "transcripts", "pct_of_model_missing"])
    for name, (occ, docs) in zip(names, sides):
        grand = sum(occ.values())
        kept = [(w, n) for w, n in occ.most_common() if n > x]
        for w, n in kept:
            writer.writerow([name, w, n, docs[w], f"{100 * n / grand:.3f}"])
        print(f"\n{name}: {grand:,} words absent from the other transcript, {len(occ):,} distinct, "
              f"{len(kept):,} said more than {x} times. Top 10:")
        for w, n in kept[:10]:
            print(f"  {w:<20} {n:>10,}  (in {docs[w]:,} transcripts)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("unaligned", help="JSONL written by smith_waterman.py --redirect-unaligned")
    p.add_argument("x", type=int, help="Keep words a model said more than X times")
    p.add_argument("--name-1", default="manifest1", help="Name of the first model (manifest1)")
    p.add_argument("--name-2", default="manifest2", help="Name of the second model (manifest2)")
    p.add_argument("-o", "--output", default=None,
                   help="Output CSV (default: <input>_word_counts_gt<X>.csv next to the input)")
    p.add_argument("--whole-transcript", action="store_true",
                   help="Count words a model said that appear nowhere in the other model's transcript "
                        "of the same audio (ignores timestamps)")
    args = p.parse_args()

    if not os.path.isfile(args.unaligned):
        p.error(f"File not found: {args.unaligned}")
    suffix = "_transcript" if args.whole_transcript else ""
    out = args.output or f"{os.path.splitext(args.unaligned)[0]}_word_counts{suffix}_gt{args.x}.csv"

    sides = [{k: Counter() for k in KINDS} for _ in range(2)]
    whole = [(Counter(), Counter()) for _ in range(2)]
    lines = bad = no_text = 0
    bar = tqdm(total=os.path.getsize(args.unaligned), unit="B", unit_scale=True, desc="Reading") if tqdm else None
    with open(args.unaligned, "rb", buffering=16 * 1024 * 1024) as f:
        for line in f:
            if bar:
                bar.update(len(line))
            if not line.strip():
                continue
            try:
                rec = loads(line)
            except ValueError:
                bad += 1
                continue
            lines += 1
            if args.whole_transcript:
                if "text_1" not in rec:
                    no_text += 1
                    continue
                t1, t2 = (rec.get("text_1") or "").split(), (rec.get("text_2") or "").split()
                missing_in_other(t1, t2, *whole[0])
                missing_in_other(t2, t1, *whole[1])
                continue
            w1, w2 = rec.get("manifest1") or [], rec.get("manifest2") or []
            i1, i2 = intervals(w1), intervals(w2)
            classify(w1, i1, i2, sides[0])
            classify(w2, i2, i1, sides[1])
    if bar:
        bar.close()
    if args.whole_transcript and no_text == lines:
        sys.exit("No line has text_1/text_2; regenerate the file with the current smith_waterman.py.")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if args.whole_transcript:
            write_whole_transcript(writer, (args.name_1, args.name_2), whole, args.x)
        else:
            write_timed(writer, (args.name_1, args.name_2), sides, args.x)

    print(f"\nRead {lines:,} lines ({bad:,} unparsable"
          + (f", {no_text:,} without text_1/text_2 skipped" if no_text else "") + f"). Wrote {out}")


def write_timed(writer, names, sides, x):
    writer.writerow(["model", "word", "count", *KINDS, "pct_of_model_unaligned"])
    for name, counts in zip(names, sides):
        total = Counter()
        for c in counts.values():
            total.update(c)
        grand = sum(total.values())
        kept = [(w, n) for w, n in total.most_common() if n > x]
        for w, n in kept:
            writer.writerow([name, w, n, *(counts[k][w] for k in KINDS), f"{100 * n / grand:.3f}"])
        print(f"\n{name}: {grand:,} unaligned words, {len(total):,} distinct, "
              f"{len(kept):,} said more than {x} times. Top 10:")
        for w, n in kept[:10]:
            print(f"  {w:<20} {n:>10,}  (only: {counts['only_this_model'][w]:,}, "
                  f"different: {counts['different_word_in_other'][w]:,})")


if __name__ == "__main__":
    sys.exit(main())

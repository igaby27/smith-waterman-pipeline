"""Word-level Smith-Waterman local alignment between two NeMo manifests.

Utterances are paired by `audio_filepath`. Words are compared exactly as they are (no
normalization; the input is expected to be normalized already):
  identical words                  -> --match     (M)
  otherwise                        -> --mismatch  (X)
  word present in only one output  -> --gap       (D = only in manifest 1, I = only in manifest 2)

With timestamps (a {"word", "start", "end"} list as --field, or --timestamps-field), two words are
at the same time when their overlap is at least --min-containment of the shorter word OR their
midpoints are at most --error-ms apart (same rule as get-tuples-from-smith-waterman.py).
Identical words that are not at the same time are mismatches.

With --timestamps-field, the words come from a text field (e.g. pred_text) and each one takes
the time of the timed word it was spoken as (e.g. all of "două sute treizeci și unu" get the
time of "231").

Every result has an "alignment" string over the whole utterance and the same as a list in
"alignment_items":
  word                    both manifests agree
  <don't match: a | b>    different words at the same time (any mismatch when there are no timestamps)
  <only in 1: ...>        only in manifest 1 (also one side of a mismatch that is not at the same time)
  <only in 2: ...>        only in manifest 2

Example:
  python smith_waterman.py A.jsonl B.jsonl --field pred_text -o sw.jsonl
  python smith_waterman.py A.jsonl B.jsonl --field word --max-segments 5 --min-words 3
  python smith_waterman.py A.jsonl B.jsonl --field pred_text --timestamps-field word --redirect-unaligned
"""
import argparse
import json
import os
import re
import sys
from contextlib import nullcontext
from difflib import SequenceMatcher
from multiprocessing import Pool

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it

AUDIO_RE = re.compile(r'"audio_filepath"\s*:\s*"((?:[^"\\]|\\.)*)"')
OPS = "MX"
MASKED = -1e6

CFG = {}


def borrow_timestamps(words, items):
    """Return (starts, ends) for text `words` from the timed words in `items` they were spoken as."""
    src, owner = [], []
    for k, item in enumerate(items):
        for w in str(item.get("word", "")).split():
            src.append(w)
            owner.append(k)
    nan = np.full(len(words), np.nan)
    if not src:
        return nan, nan.copy()
    idx = np.full(len(words), -1)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src, words, autojunk=False).get_opcodes():
        if tag in ("equal", "replace"):
            for j in range(j1, j2):
                idx[j] = owner[i1 + (j - j1) * (i2 - i1) // (j2 - j1)]
    # Text words with no timed counterpart take the previous word's time (the next one's at the start).
    for order in (range(len(idx)), range(len(idx) - 1, -1, -1)):
        last = -1
        for j in order:
            if idx[j] >= 0:
                last = idx[j]
            else:
                idx[j] = last
    if idx[0] < 0:
        return nan, nan.copy()
    starts = np.array([float(it.get("start", np.nan)) for it in items])[idx]
    ends = np.array([float(it.get("end", np.nan)) for it in items])[idx]
    return starts, ends


def extract(record: dict, field: str, ts_field: str = None):
    """Return (words, times); times is (starts, ends) or None without timestamps."""
    value = record.get(field)
    if value is None:
        return [], None
    if isinstance(value, list) and value and isinstance(value[0], dict):
        items = [it for it in value if str(it.get("word", "")).strip()]
        starts = np.array([float(it.get("start", np.nan)) for it in items])
        ends = np.array([float(it.get("end", np.nan)) for it in items])
        return [str(it["word"]) for it in items], (starts, ends)
    words = value.split() if isinstance(value, str) else [str(w) for w in value if str(w).strip()]
    ts = record.get(ts_field) if ts_field else None
    if words and isinstance(ts, list) and ts and isinstance(ts[0], dict):
        return words, borrow_timestamps(words, ts)
    return words, None


def same_time_matrix(t1, t2):
    """True where word i of manifest 1 and word j of manifest 2 are at the same time (unknown times pass)."""
    s1, e1 = t1
    s2, e2 = t2
    with np.errstate(invalid="ignore"):
        overlap = np.maximum(0.0, np.minimum(e1[:, None], e2[None, :]) - np.maximum(s1[:, None], s2[None, :]))
        shorter = np.maximum(np.minimum((e1 - s1)[:, None], (e2 - s2)[None, :]), 1e-6)
        mid_diff = np.abs((s1 + e1)[:, None] - (s2 + e2)[None, :]) * 0.5
        same = (overlap / shorter >= CFG["min_containment"]) | (mid_diff <= CFG["error_sec"] + 1e-9)
    return same | np.isnan(s1)[:, None] | np.isnan(s2)[None, :]


@njit(cache=True)
def sw_fill(S, gap):
    n, m = S.shape
    H = np.zeros((n + 1, m + 1))
    best, bi, bj = 0.0, 0, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            h = H[i - 1, j - 1] + S[i - 1, j - 1]
            up = H[i - 1, j] + gap
            left = H[i, j - 1] + gap
            if up > h:
                h = up
            if left > h:
                h = left
            if h < 0.0:
                h = 0.0
            H[i, j] = h
            if h > best:
                best, bi, bj = h, i, j
    return H, best, bi, bj


def traceback(H, S, C, bi, bj, gap):
    i, j, ops = bi, bj, []
    while i > 0 and j > 0 and H[i, j] > 0:
        if abs(H[i, j] - (H[i - 1, j - 1] + S[i - 1, j - 1])) < 1e-9:
            ops.append(OPS[C[i - 1, j - 1]])
            i, j = i - 1, j - 1
        elif abs(H[i, j] - (H[i - 1, j] + gap)) < 1e-9:
            ops.append("D")
            i -= 1
        else:
            ops.append("I")
            j -= 1
    return i, j, "".join(reversed(ops))


def align(w1, w2, same):
    c = CFG
    C = (np.array(w1)[:, None] != np.array(w2)[None, :]).astype(np.int8)
    if same is not None:
        C[~same] = 1
    S = np.array([c["match"], c["mismatch"]], dtype=np.float64)[C]

    segments = []
    for _ in range(c["max_segments"]):
        H, best, bi, bj = sw_fill(S, c["gap"])
        if best <= 0:
            break
        i0, j0, ops = traceback(H, S, C, bi, bj, c["gap"])
        if ops.count("M") < c["min_words"]:
            break
        if any(i0 < s["end_1"] and s["start_1"] < bi or j0 < s["end_2"] and s["start_2"] < bj for s in segments):
            break
        segments.append({"start_1": i0, "end_1": bi, "start_2": j0, "end_2": bj,
                         "score": float(best), "ops": ops})
        S[i0:bi, :] = MASKED
        S[:, j0:bj] = MASKED
    segments.sort(key=lambda s: s["start_1"])
    return segments


def full_text(value, raw_words):
    return value if isinstance(value, str) else " ".join(raw_words)


def matched_indices(segments):
    m1, m2 = set(), set()
    for s in segments:
        i, j = s["start_1"], s["start_2"]
        for op in s["ops"]:
            if op == "M":
                m1.add(i)
                m2.add(j)
            if op in "MXD":
                i += 1
            if op in "MXI":
                j += 1
    return m1, m2


def time_of(t, k):
    if t is None or k is None or np.isnan(t[0][k]):
        return None
    return [round(float(t[0][k]), 3), round(float(t[1][k]), 3)]


def unaligned_words(words, t, matched):
    return [{"word": w, "index": k, "timestamp": time_of(t, k)}
            for k, w in enumerate(words) if k not in matched]


def build_alignment(segments, w1, w2, t1, t2, same):
    """Items over the whole utterance: Smith-Waterman decides the pairs, timestamps refine mismatches."""
    pairs_, seen1, seen2, anchor_of2 = [], set(), set(), {}
    for s in segments:
        i, j = s["start_1"], s["start_2"]
        for op in s["ops"]:
            if op in "MX":
                if op == "M" or same is None or same[i, j]:
                    pairs_.append((i, j, "match" if op == "M" else "don't match"))
                    anchor_of2[j] = i
                else:
                    pairs_ += [(i, None, "only in 1"), (None, j, "only in 2")]
                seen1.add(i)
                seen2.add(j)
                i, j = i + 1, j + 1
            elif op == "D":
                pairs_.append((i, None, "only in 1"))
                seen1.add(i)
                i += 1
            else:
                pairs_.append((None, j, "only in 2"))
                seen2.add(j)
                j += 1
    pairs_ += [(i, None, "only in 1") for i in range(len(w1)) if i not in seen1]
    pairs_ += [(None, j, "only in 2") for j in range(len(w2)) if j not in seen2]

    # Each gap reads: words only in 1, then words only in 2, then the next paired word.
    next_anchor, nxt = {}, len(w1)
    for j in range(len(w2) - 1, -1, -1):
        next_anchor[j] = nxt
        nxt = anchor_of2.get(j, nxt)
    pairs_.sort(key=lambda p: (p[0], 0, p[1] if p[1] is not None else -1) if p[0] is not None
                else (next_anchor[p[1]] - 0.5, 1, p[1]))
    return [{"op": op,
             "word_1": w1[i] if i is not None else None, "word_2": w2[j] if j is not None else None,
             "time_1": time_of(t1, i), "time_2": time_of(t2, j)} for i, j, op in pairs_]


def alignment_text(items):
    parts = []
    for it in items:
        op = it["op"]
        if op == "match":
            parts.append(it["word_1"])
        elif op == "don't match":
            parts.append(f"<don't match: {it['word_1']} | {it['word_2']}>")
        else:
            w = it["word_1"] if op == "only in 1" else it["word_2"]
            if parts and isinstance(parts[-1], list) and parts[-1][0] == op:
                parts[-1][1].append(w)
            else:
                parts.append([op, [w]])
    return " ".join(p if isinstance(p, str) else f"<{p[0]}: {' '.join(p[1])}>" for p in parts)


def process_pair(pair):
    line1, line2 = pair
    try:
        d1, d2 = json.loads(line1), json.loads(line2)
    except json.JSONDecodeError:
        return None
    w1, t1 = extract(d1, CFG["field1"], CFG["ts_field"])
    w2, t2 = extract(d2, CFG["field2"], CFG["ts_field"])
    n1, n2 = len(w1), len(w2)
    same = same_time_matrix(t1, t2) if t1 is not None and t2 is not None and n1 and n2 else None
    segments = align(w1, w2, same) if n1 and n2 else []

    for s in segments:
        s["text_1"] = " ".join(w1[s["start_1"]:s["end_1"]])
        s["text_2"] = " ".join(w2[s["start_2"]:s["end_2"]])
        s.update({k: s["ops"].count(op) for k, op in
                  (("matches", "M"), ("mismatches", "X"), ("only_1", "D"), ("only_2", "I"))})
        if t1 is not None:
            s["time_1"] = [round(float(t1[0][s["start_1"]]), 3), round(float(t1[1][s["end_1"] - 1]), 3)]
        if t2 is not None:
            s["time_2"] = [round(float(t2[0][s["start_2"]]), 3), round(float(t2[1][s["end_2"] - 1]), 3)]

    items = build_alignment(segments, w1, w2, t1, t2, same)
    alignment = alignment_text(items)
    best = max((s["score"] for s in segments), default=0.0)
    denom = CFG["match"] * min(n1, n2)
    both_empty = n1 == 0 and n2 == 0
    text1, text2 = full_text(d1.get(CFG["field1"]), w1), full_text(d2.get(CFG["field2"]), w2)
    res = {
        "audio_filepath": d1.get("audio_filepath"),
        "n_words_1": n1,
        "n_words_2": n2,
        "both_empty": both_empty,
        "full_text_1": text1,
        "full_text_2": text2,
        "sw_score": best,
        "sw_norm": round(best / denom, 4) if denom else 0.0,
        "coverage_1": round(sum(s["end_1"] - s["start_1"] for s in segments) / n1, 4) if n1 else 0.0,
        "coverage_2": round(sum(s["end_2"] - s["start_2"] for s in segments) / n2, 4) if n2 else 0.0,
        "segments": segments,
        "alignment": alignment,
        "alignment_items": items,
    }
    if CFG["unaligned"]:
        m1, m2 = matched_indices(segments)
        res["_unaligned"] = {
            "audio_filepath": d1.get("audio_filepath"),
            "text_1": " ".join(w1),
            "text_2": " ".join(w2),
            "alignment": alignment,
            "manifest1": unaligned_words(w1, t1, m1),
            "manifest2": unaligned_words(w2, t2, m2),
            "alignment_items": items,
        }
    if CFG["create_manifests"]:
        res["_m1"] = {"audio_filepath": d1.get("audio_filepath"), "duration": d1.get("duration"), "text": text1}
        res["_m2"] = {"audio_filepath": d2.get("audio_filepath"), "duration": d2.get("duration"), "text": text2}
    return res


def init_worker(cfg):
    CFG.update(cfg)


def key_of(line):
    m = AUDIO_RE.search(line)
    if not m:
        return None
    raw = m.group(1)
    return json.loads(f'"{raw}"') if "\\" in raw else raw


def build_index(path):
    index, pos = {}, 0
    with open(path, "rb") as f:
        for line in f:
            k = key_of(line.decode("utf-8", errors="replace"))
            if k is not None:
                index.setdefault(k, pos)
            pos += len(line)
    return index


def pairs(man1, man2, stats, max_lines):
    """Yield (line1, line2); stays in lockstep while keys match, otherwise looks keys up in manifest 2."""
    index = None
    with open(man1, encoding="utf-8") as f1, open(man2, "rb") as f2:
        for n, line1 in enumerate(f1):
            if max_lines and n >= max_lines:
                break
            k1 = key_of(line1)
            if k1 is None:
                stats["unparsable"] += 1
                continue
            if index is None:
                line2 = f2.readline().decode("utf-8")
                if key_of(line2) == k1:
                    yield line1, line2
                    continue
                print("\nManifests are not in the same order; indexing manifest 2 by audio_filepath...",
                      file=sys.stderr)
                index = build_index(man2)
            pos = index.get(k1)
            if pos is None:
                stats["missing_in_2"] += 1
                continue
            f2.seek(pos)
            yield line1, f2.readline().decode("utf-8")


def parse_interval(text):
    try:
        lo, hi = (float(x) for x in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LOW-HIGH, e.g. 0.4-0.6, got '{text}'")
    if lo > hi:
        raise argparse.ArgumentTypeError(f"LOW must be <= HIGH, got '{text}'")
    return lo, hi


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest1")
    p.add_argument("manifest2")
    p.add_argument("--field", default="pred_text", help="Field to align (default: pred_text). "
                   "A list of {word,start,end} dicts (e.g. 'word') enables the timing check.")
    p.add_argument("--field2", default=None, help="Field in manifest 2 if different (default: same as --field)")
    p.add_argument("--timestamps-field", default=None,
                   help="Timed field ({word,start,end} list, e.g. 'word') to take timestamps from when --field "
                        "is plain text (e.g. pred_text); words and output text still come from --field")
    p.add_argument("-o", "--output", default=None, help="Output JSONL (default: next to this script)")
    p.add_argument("--match", type=float, default=2.0)
    p.add_argument("--mismatch", type=float, default=-1.0)
    p.add_argument("--gap", type=float, default=-1.0)
    p.add_argument("--error-ms", type=float, default=200.0,
                   help="Same time: max midpoint distance in ms when containment is below --min-containment "
                        "(default 200)")
    p.add_argument("--min-containment", type=float, default=0.3,
                   help="Same time: min overlap / shorter word duration (default 0.3)")
    p.add_argument("--max-segments", type=int, default=1, help="Local alignments per utterance (repeated SW)")
    p.add_argument("--min-words", type=int, default=1, help="Min matched words for a segment")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--max-lines", type=int, default=None, help="Stop after N lines (quick tests)")
    p.add_argument("--redirect", "--reddirect", action="store_true",
                   help="Also write results whose sw_norm is inside --interval to a separate file")
    p.add_argument("--interval", type=parse_interval, default=None,
                   help="sw_norm interval LOW-HIGH, inclusive (e.g. 0.4-0.6); required with --redirect")
    p.add_argument("--redirect-output", default=None,
                   help="File for redirected lines (default: <output>_sw_norm_LOW-HIGH.jsonl)")
    p.add_argument("--create-manifests", action="store_true",
                   help="Write 2 new manifests {audio_filepath, duration, text} with the utterances whose "
                        "sw_norm is inside --interval (text = the aligned --field)")
    p.add_argument("--manifests-dir", default=None,
                   help="Folder for --create-manifests output (default: folder of --output)")
    p.add_argument("--redirect-unaligned", action="store_true",
                   help="Write, per utterance, the words of both manifests that are not matched (M) "
                        "in any segment, with their timestamps")
    p.add_argument("--unaligned-output", default=None,
                   help="File for --redirect-unaligned (default: <output>_unaligned.jsonl)")
    args = p.parse_args()
    if (args.redirect or args.create_manifests) and args.interval is None:
        p.error("--redirect / --create-manifests require --interval, e.g. --interval 0.8-1")

    for path in (args.manifest1, args.manifest2):
        if not os.path.isfile(path):
            p.error(f"File not found: {path}")
    field2 = args.field2 or args.field
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"sw_{os.path.splitext(os.path.basename(args.manifest1))[0]}__"
        f"{os.path.splitext(os.path.basename(args.manifest2))[0]}__{args.field}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    lo, hi = args.interval or (None, None)
    redirect_out = None
    if args.redirect:
        redirect_out = args.redirect_output or f"{os.path.splitext(out)[0]}_sw_norm_{lo:g}-{hi:g}.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(redirect_out)), exist_ok=True)
    man_outs = None
    if args.create_manifests:
        mdir = args.manifests_dir or os.path.dirname(os.path.abspath(out))
        os.makedirs(mdir, exist_ok=True)
        stems = [os.path.splitext(os.path.basename(m))[0] for m in (args.manifest1, args.manifest2)]
        if stems[0] == stems[1]:
            stems = [f"{stems[0]}_1", f"{stems[1]}_2"]
        man_outs = [os.path.join(mdir, f"{s}_sw_norm_{lo:g}-{hi:g}.jsonl") for s in stems]
        if any(os.path.abspath(m) in map(os.path.abspath, (args.manifest1, args.manifest2)) for m in man_outs):
            p.error("--create-manifests would overwrite an input manifest; use --manifests-dir")
    unaligned_out = None
    if args.redirect_unaligned:
        unaligned_out = args.unaligned_output or f"{os.path.splitext(out)[0]}_unaligned.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(unaligned_out)), exist_ok=True)

    cfg = {"field1": args.field, "field2": field2, "match": args.match,
           "mismatch": args.mismatch, "gap": args.gap,
           "error_sec": args.error_ms / 1000.0, "min_containment": args.min_containment,
           "max_segments": args.max_segments, "min_words": args.min_words,
           "create_manifests": args.create_manifests, "unaligned": args.redirect_unaligned,
           "ts_field": args.timestamps_field}

    stats = {"unparsable": 0, "missing_in_2": 0}
    written, norm_sum, cov_sum, n_segments, n_both_empty, redirected, kept = 0, 0.0, 0.0, 0, 0, 0, 0
    n_unaligned = 0
    buckets = np.zeros(5, dtype=np.int64)
    with Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool, \
            open(out, "w", encoding="utf-8") as fout, \
            (open(redirect_out, "w", encoding="utf-8") if redirect_out else nullcontext()) as fred, \
            (open(man_outs[0], "w", encoding="utf-8") if man_outs else nullcontext()) as fm1, \
            (open(man_outs[1], "w", encoding="utf-8") if man_outs else nullcontext()) as fm2, \
            (open(unaligned_out, "w", encoding="utf-8") if unaligned_out else nullcontext()) as fun:
        for res in tqdm(pool.imap(process_pair, pairs(args.manifest1, args.manifest2, stats, args.max_lines),
                                  chunksize=256), desc="Aligning", unit="utt"):
            if res is None:
                stats["unparsable"] += 1
                continue
            m1, m2 = res.pop("_m1", None), res.pop("_m2", None)
            ua = res.pop("_unaligned", None)
            if fun and (ua["manifest1"] or ua["manifest2"]):
                fun.write(json.dumps(ua, ensure_ascii=False) + "\n")
                n_unaligned += 1
            in_interval = lo is not None and lo <= res["sw_norm"] <= hi
            line = json.dumps(res, ensure_ascii=False) + "\n"
            fout.write(line)
            if fred and in_interval:
                fred.write(line)
                redirected += 1
            if fm1 and in_interval:
                fm1.write(json.dumps(m1, ensure_ascii=False) + "\n")
                fm2.write(json.dumps(m2, ensure_ascii=False) + "\n")
                kept += 1
            written += 1
            norm_sum += res["sw_norm"]
            cov_sum += res["coverage_1"]
            n_segments += len(res["segments"])
            n_both_empty += res["both_empty"]
            buckets[min(int(res["sw_norm"] * 5), 4)] += 1

    print(f"\nWrote {written:,} utterances to {out}")
    if redirect_out:
        print(f"Redirected {redirected:,} utterances with sw_norm in [{lo:g}, {hi:g}] to {redirect_out}")
    if man_outs:
        print(f"Created manifests with {kept:,} lines each (sw_norm in [{lo:g}, {hi:g}]):\n  {man_outs[0]}\n  {man_outs[1]}")
    if unaligned_out:
        print(f"Wrote unaligned words for {n_unaligned:,} utterances to {unaligned_out}")
    print(f"Missing in manifest 2: {stats['missing_in_2']:,} | unparsable lines: {stats['unparsable']:,} | "
          f"both empty (scored 0): {n_both_empty:,}")
    if written:
        print(f"Mean sw_norm: {norm_sum / written:.4f} | mean coverage_1: {cov_sum / written:.4f} | "
              f"segments: {n_segments:,}")
        for k, cnt in enumerate(buckets):
            print(f"  sw_norm [{k / 5:.1f}, {(k + 1) / 5:.1f}{']' if k == 4 else ')'}: "
                  f"{cnt:>10,} ({100 * cnt / written:5.2f}%)")


if __name__ == "__main__":
    main()

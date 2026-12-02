import argparse
import re
import time
from collections import Counter
from multiprocessing import Pool, cpu_count
from typing import Any, Dict, List, Optional, Tuple

# Use orjson if installed (~5-10x faster on 2M+ JSONL lines), otherwise fall back to stdlib json
try:
    import orjson

    def json_loads(line: str) -> Dict[str, Any]:
        return orjson.loads(line)

    def json_dumps(obj: Any) -> str:
        return orjson.dumps(obj).decode("utf-8")

except ImportError:
    import json

    def json_loads(line: str) -> Dict[str, Any]:
        return json.loads(line)

    def json_dumps(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False)


TimestampInterval = List[float]  # [start_sec, end_sec]
DiffTuple = Tuple[str, str, TimestampInterval, TimestampInterval]

# Worker-level config initialized once per process
_WORKER_ERROR_SEC: float = 80.0
_WORKER_NORMALIZE: bool = True
_WORKER_SKIP_IDENTICAL: bool = True
_WORKER_EMPTY_TOKEN: str = "<empty>"


def _normalize_word(word: str) -> str:
    return re.sub(r"[^\w\s-]", "", word.lower()).strip()


def _has_null_manifest_data(record: Dict[str, Any]) -> bool:
    """Returns True if manifests, text fields, or any word/timestamp inside them is null."""
    if ("text_1" in record and record["text_1"] is None) or (
        "text_2" in record and record["text_2"] is None
    ):
        return True

    m1 = record.get("manifest1")
    m2 = record.get("manifest2")
    if m1 is None or m2 is None:
        return True

    for manifest in (m1, m2):
        for item in manifest:
            if not isinstance(item, dict):
                return True
            if item.get("word") is None:
                return True
            ts = item.get("timestamp")
            if (
                not isinstance(ts, (list, tuple))
                or len(ts) < 2
                or ts[0] is None
                or ts[1] is None
            ):
                return True

    return False


def extract_manifest_diffs(
    manifest1: Optional[List[Dict[str, Any]]],
    manifest2: Optional[List[Dict[str, Any]]],
    error_ms: float = 80.0,
    normalize: bool = True,
    skip_identical: bool = True,
    empty_token: str = "<empty>",
) -> List[DiffTuple]:
    """
    Aligns manifest1 and manifest2 entries by start timestamp within +-error_ms.
    Returns [] immediately if either manifest or any word/timestamp inside them is null.
    """
    if manifest1 is None or manifest2 is None:
        return []

    for item in (*manifest1, *manifest2):
        if not isinstance(item, dict) or item.get("word") is None:
            return []
        ts = item.get("timestamp")
        if not isinstance(ts, (list, tuple)) or len(ts) < 2 or ts[0] is None or ts[1] is None:
            return []

    # Small epsilon (1e-9) avoids IEEE-754 float misses such as abs(3.52 - 3.6) == 0.08000000000000007
    error_sec = (error_ms / 1000.0) + 1e-9

    # Sort by start timestamp just in case entries aren't strictly monotonic
    seq1 = sorted(manifest1, key=lambda x: float(x["timestamp"][0]))
    seq2 = sorted(manifest2, key=lambda x: float(x["timestamp"][0]))

    n, m = len(seq1), len(seq2)
    if n == 0 and m == 0:
        return []

    GAP_COST = 1.0
    dp: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
    backtrack: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]] = {}

    levels: List[List[Tuple[int, int]]] = [[] for _ in range(n + m + 1)]
    levels[0].append((0, 0))
    visited = {(0, 0)}

    def push(ni: int, nj: int, new_cost: float, action: str, prev: Tuple[int, int]) -> None:
        if new_cost < dp.get((ni, nj), float("inf")):
            dp[(ni, nj)] = new_cost
            backtrack[(ni, nj)] = (prev, action)
            if (ni, nj) not in visited:
                visited.add((ni, nj))
                levels[ni + nj].append((ni, nj))

    for level in levels:
        for i, j in level:
            cur_cost = dp[(i, j)]

            if i == n and j < m:
                push(i, j + 1, cur_cost + GAP_COST, "ins", (i, j))
                continue
            if j == m and i < n:
                push(i + 1, j, cur_cost + GAP_COST, "del", (i, j))
                continue
            if i == n and j == m:
                continue

            w1 = seq1[i]["word"]
            w2 = seq2[j]["word"]
            t1 = float(seq1[i]["timestamp"][0])
            t2 = float(seq2[j]["timestamp"][0])
            time_diff = t1 - t2

            # Prune states outside the +-error_ms window
            if time_diff < -error_sec:
                push(i + 1, j, cur_cost + GAP_COST, "del", (i, j))
                continue
            if time_diff > error_sec:
                push(i, j + 1, cur_cost + GAP_COST, "ins", (i, j))
                continue

            push(i + 1, j, cur_cost + GAP_COST, "del", (i, j))
            push(i, j + 1, cur_cost + GAP_COST, "ins", (i, j))

            norm1 = _normalize_word(w1) if normalize else w1
            norm2 = _normalize_word(w2) if normalize else w2

            # Tie-breaker [0, 0.1] favoring closer start timestamps
            time_penalty = (abs(time_diff) / error_sec) * 0.1

            if norm1 == norm2:
                push(i + 1, j + 1, cur_cost + time_penalty, "match", (i, j))
            else:
                # 1.2 < 2 * GAP_COST (2.0): prefers pairing two words at the same timestamp
                # over emitting two separate <empty> entries
                push(i + 1, j + 1, cur_cost + 1.2 + time_penalty, "sub", (i, j))

    diffs: List[DiffTuple] = []
    cur = (n, m)
    while cur != (0, 0):
        prev, action = backtrack[cur]
        pi, pj = prev
        if action == "sub":
            ts1 = [float(seq1[pi]["timestamp"][0]), float(seq1[pi]["timestamp"][1])]
            ts2 = [float(seq2[pj]["timestamp"][0]), float(seq2[pj]["timestamp"][1])]
            diffs.append((seq1[pi]["word"], seq2[pj]["word"], ts1, ts2))
        elif action == "del":
            ts1 = [float(seq1[pi]["timestamp"][0]), float(seq1[pi]["timestamp"][1])]
            diffs.append((seq1[pi]["word"], empty_token, ts1, ts1))
        elif action == "ins":
            ts2 = [float(seq2[pj]["timestamp"][0]), float(seq2[pj]["timestamp"][1])]
            diffs.append((empty_token, seq2[pj]["word"], ts2, ts2))
        elif action == "match" and not skip_identical:
            ts1 = [float(seq1[pi]["timestamp"][0]), float(seq1[pi]["timestamp"][1])]
            ts2 = [float(seq2[pj]["timestamp"][0]), float(seq2[pj]["timestamp"][1])]
            diffs.append((seq1[pi]["word"], seq2[pj]["word"], ts1, ts2))
        cur = prev

    diffs.reverse()
    return diffs


def _init_worker(error_ms: float, normalize: bool, skip_identical: bool, empty_token: str) -> None:
    global _WORKER_ERROR_SEC, _WORKER_NORMALIZE, _WORKER_SKIP_IDENTICAL, _WORKER_EMPTY_TOKEN
    _WORKER_ERROR_SEC = error_ms
    _WORKER_NORMALIZE = normalize
    _WORKER_SKIP_IDENTICAL = skip_identical
    _WORKER_EMPTY_TOKEN = empty_token


def _process_batch(lines: List[str]) -> Tuple[List[str], Counter, int]:
    """Processes a batch of JSONL lines inside a worker process, skipping records with null fields."""
    out_lines: List[str] = []
    pair_counts: Counter = Counter()
    skipped_null = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        record = json_loads(line)

        if _has_null_manifest_data(record):
            skipped_null += 1
            continue

        diffs = extract_manifest_diffs(
            manifest1=record["manifest1"],
            manifest2=record["manifest2"],
            error_ms=_WORKER_ERROR_SEC,
            normalize=_WORKER_NORMALIZE,
            skip_identical=_WORKER_SKIP_IDENTICAL,
            empty_token=_WORKER_EMPTY_TOKEN,
        )
        if diffs:
            for w1, w2, _, _ in diffs:
                pair_counts[(w1, w2)] += 1

            out_record = {
                "audio_filepath": record["audio_filepath"],
                "diffs": [list(d) for d in diffs],
            }
            out_lines.append(json_dumps(out_record))

    return out_lines, pair_counts, skipped_null


def _batched_reader(filepath: str, batch_size: int = 2000):
    """Streams lines in batches without loading the whole file into memory."""
    batch: List[str] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            batch.append(line)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def process_jsonl_file(
    input_path: str,
    output_path: str,
    error_ms: float = 80.0,
    workers: Optional[int] = None,
    batch_size: int = 2000,
    normalize: bool = True,
    skip_identical: bool = True,
    empty_token: str = "<empty>",
) -> Counter:
    """
    Streams an input JSONL manifest (even 2M+ lines), extracts differing word tuples
    within +-error_ms across multiple CPU cores, and writes results to output_path.
    """
    num_workers = workers or max(1, cpu_count() - 1)
    total_lines = 0
    total_utterances_with_diffs = 0
    total_skipped_null = 0
    global_pair_counts: Counter = Counter()
    start_time = time.time()

    with open(output_path, "w", encoding="utf-8") as out_f, Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(error_ms, normalize, skip_identical, empty_token),
    ) as pool:
        for out_lines, batch_counts, skipped_null in pool.imap_unordered(
            _process_batch, _batched_reader(input_path, batch_size=batch_size)
        ):
            total_lines += batch_size
            total_utterances_with_diffs += len(out_lines)
            total_skipped_null += skipped_null
            global_pair_counts.update(batch_counts)

            if out_lines:
                out_f.write("\n".join(out_lines) + "\n")

            if total_lines % 100_000 == 0:
                elapsed = time.time() - start_time
                print(
                    f"Processed ~{total_lines:,} lines | "
                    f"Total diffs: {sum(global_pair_counts.values()):,} | "
                    f"Skipped null: {total_skipped_null:,} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s.")
    print(f"Utterances with differences: {total_utterances_with_diffs:,}")
    print(f"Skipped records (null manifest/text/timestamp): {total_skipped_null:,}")
    print(f"Total difference tuples: {sum(global_pair_counts.values()):,}")
    print("\nTop 20 most frequent differences:")
    for (w1, w2), cnt in global_pair_counts.most_common(20):
        print(f"  ({w1!r}, {w2!r}): {cnt:,}")

    return global_pair_counts


def iter_diff_tuples(output_jsonl_path: str):
    """Helper generator to iterate over saved diffs as native Python tuples."""
    with open(output_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json_loads(line)
            yield rec["audio_filepath"], [
                (d[0], d[1], d[2], d[3]) for d in rec["diffs"]
            ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract timestamp-aligned ASR word diffs from JSONL.")
    parser.add_argument("--input", required=True, help="Path to input JSONL file (e.g., 2M lines)")
    parser.add_argument("--output", required=True, help="Path to output JSONL file")
    parser.add_argument("--error-ms", type=float, default=80.0, help="Timestamp tolerance in ms (default: 80.0)")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU worker processes")
    parser.add_argument("--batch-size", type=int, default=2000, help="Lines per worker batch")
    args = parser.parse_args()

    process_jsonl_file(
        input_path=args.input,
        output_path=args.output,
        error_ms=args.error_ms,
        workers=args.workers,
        batch_size=args.batch_size,
    )
import argparse
import re
import time
from collections import Counter, defaultdict
from itertools import zip_longest
from typing import Any, Dict, List, Optional, Set, Tuple

# Use orjson if installed (~5x faster on 2M+ JSONL lines with nested word lists)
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


WordSpan = Tuple[str, float, float]  # (raw_word, start_sec, end_sec)


def normalize_word(word: str) -> str:
    """Lowercases and strips punctuation while preserving Romanian diacritics."""
    return re.sub(r"[^\w\s-]", "", word.lower()).strip()


def extract_target_words_from_record(
    line: str,
    remaining_words: Set[str],
) -> Optional[Tuple[str, Dict[str, List[WordSpan]]]]:
    """
    Parses one JSONL line from a full model manifest.
    Returns None if the record or any word/timestamp entry is null/malformed.
    Otherwise returns (audio_filepath, {norm_word: [(raw_word, start, end), ...]})
    filtered strictly to words in `remaining_words`.
    """
    line = line.strip()
    if not line:
        return None

    record = json_loads(line)
    audio_path = record.get("audio_filepath")
    if not audio_path:
        return None

    # Support "word" (standard in your canary manifest) or "words"
    word_entries = record.get("word") if "word" in record else record.get("words")
    if not isinstance(word_entries, list):
        return None

    filtered: Dict[str, List[WordSpan]] = defaultdict(list)

    for entry in word_entries:
        if not isinstance(entry, dict):
            return None
        raw_w = entry.get("word")
        start = entry.get("start")
        end = entry.get("end")
        if raw_w is None or start is None or end is None:
            return None

        nw = normalize_word(raw_w)
        if nw and nw in remaining_words:
            filtered[nw].append((raw_w, float(start), float(end)))

    return audio_path, filtered


def load_disputed_pairs(
    tuples_jsonl_path: str,
    empty_token: str = "<empty>",
    top_n_pairs: Optional[int] = None,
) -> Tuple[List[Tuple[str, str]], Set[str]]:
    """
    Reads (word_1, word_2, ts_1, ts_2) tuples from tuples-result.jsonl.
    Returns the unique (word_1, word_2) pairs and the set of normalized non-empty words.
    """
    pair_counts: Counter = Counter()
    ordered_pairs: List[Tuple[str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()

    with open(tuples_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json_loads(line)
            for diff in rec.get("diffs", []):
                w1, w2 = diff[0], diff[1]
                pair = (w1, w2)
                pair_counts[pair] += 1
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    ordered_pairs.append(pair)

    if top_n_pairs is not None:
        ordered_pairs = [pair for pair, _ in pair_counts.most_common(top_n_pairs)]

    target_words: Set[str] = set()
    for w1, w2 in ordered_pairs:
        if w1 != empty_token:
            target_words.add(normalize_word(w1))
        if w2 != empty_token:
            target_words.add(normalize_word(w2))
    target_words.discard("")

    return ordered_pairs, target_words


def _match_utterance_agreements(
    audio_path: str,
    words_m1: Dict[str, List[WordSpan]],
    words_m2: Dict[str, List[WordSpan]],
    agreements: Dict[str, List[Dict[str, Any]]],
    remaining_words: Set[str],
    max_per_word: int,
    error_sec: float,
    min_containment: float,
    one_per_file: bool,
) -> None:
    """
    Finds words present in both models' word lists for the same audio_filepath whose
    timestamps align within `min_containment` or `error_sec` midpoint tolerance.
    """
    common_words = set(words_m1.keys()) & set(words_m2.keys()) & remaining_words
    if not common_words:
        return

    for nw in common_words:
        if len(agreements[nw]) >= max_per_word:
            remaining_words.discard(nw)
            continue

        spans_1 = words_m1[nw]
        spans_2 = words_m2[nw]
        used_j: Set[int] = set()

        for raw_w1, s1, e1 in spans_1:
            if len(agreements[nw]) >= max_per_word:
                break

            mid1 = (s1 + e1) * 0.5
            best_j = -1
            best_score = -1.0

            for j, (raw_w2, s2, e2) in enumerate(spans_2):
                if j in used_j:
                    continue

                overlap = max(0.0, min(e1, e2) - max(s1, s2))
                min_dur = max(min(e1 - s1, e2 - s2), 1e-6)
                containment = overlap / min_dur

                mid2 = (s2 + e2) * 0.5
                mid_diff = abs(mid1 - mid2)

                if containment >= min_containment or mid_diff <= error_sec:
                    # Prefer highest containment and closest midpoint
                    score = containment - (mid_diff / (error_sec + 1e-9)) * 0.1
                    if score > best_score:
                        best_score = score
                        best_j = j

            if best_j != -1:
                used_j.add(best_j)
                raw_w2, s2, e2 = spans_2[best_j]
                agreements[nw].append(
                    {
                        "audio_filepath": audio_path,
                        "word_1": raw_w1,
                        "word_2": raw_w2,
                        "timestamp_1": [s1, e1],
                        "timestamp_2": [s2, e2],
                    }
                )
                if len(agreements[nw]) >= max_per_word:
                    remaining_words.discard(nw)
                    break
                if one_per_file:
                    break


def mine_agreements_from_two_manifests(
    manifest1_path: str,
    manifest2_path: str,
    target_words: Set[str],
    max_per_word: int = 50,
    error_ms: float = 150.0,
    min_containment: float = 0.30,
    one_per_file: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Streams both big model manifests simultaneously, joins utterances by audio_filepath,
    and collects the first `max_per_word` timestamp-aligned agreements per target word.
    """
    error_sec = (error_ms / 1000.0) + 1e-9
    agreements: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    remaining_words: Set[str] = set(target_words)

    pending_m1: Dict[str, Dict[str, List[WordSpan]]] = {}
    pending_m2: Dict[str, Dict[str, List[WordSpan]]] = {}

    lines_read = 0
    matched_utterances = 0
    start_time = time.time()

    with open(manifest1_path, "r", encoding="utf-8") as f1, open(
        manifest2_path, "r", encoding="utf-8"
    ) as f2:
        for line1, line2 in zip_longest(f1, f2):
            if not remaining_words:
                print(f"All words reached {max_per_word} agreements after {lines_read:,} lines!")
                break

            lines_read += 1

            if line1 is not None:
                parsed1 = extract_target_words_from_record(line1, remaining_words)
                if parsed1 is not None:
                    fp1, words1 = parsed1
                    if fp1 in pending_m2:
                        words2 = pending_m2.pop(fp1)
                        matched_utterances += 1
                        _match_utterance_agreements(
                            audio_path=fp1,
                            words_m1=words1,
                            words_m2=words2,
                            agreements=agreements,
                            remaining_words=remaining_words,
                            max_per_word=max_per_word,
                            error_sec=error_sec,
                            min_containment=min_containment,
                            one_per_file=one_per_file,
                        )
                    elif words1:
                        pending_m1[fp1] = words1

            if line2 is not None and remaining_words:
                parsed2 = extract_target_words_from_record(line2, remaining_words)
                if parsed2 is not None:
                    fp2, words2 = parsed2
                    if fp2 in pending_m1:
                        words1 = pending_m1.pop(fp2)
                        matched_utterances += 1
                        _match_utterance_agreements(
                            audio_path=fp2,
                            words_m1=words1,
                            words_m2=words2,
                            agreements=agreements,
                            remaining_words=remaining_words,
                            max_per_word=max_per_word,
                            error_sec=error_sec,
                            min_containment=min_containment,
                            one_per_file=one_per_file,
                        )
                    elif words2:
                        pending_m2[fp2] = words2

            if lines_read % 200_000 == 0:
                elapsed = time.time() - start_time
                print(
                    f"Scanned {lines_read:,} lines | "
                    f"Joined utterances: {matched_utterances:,} | "
                    f"Words remaining (<{max_per_word}): {len(remaining_words):,} | "
                    f"Pending buffer: {len(pending_m1) + len(pending_m2):,} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

    elapsed = time.time() - start_time
    print(
        f"Finished scanning {lines_read:,} lines in {elapsed:.1f}s "
        f"(Joined utterances: {matched_utterances:,}, Words still <{max_per_word}: {len(remaining_words):,})."
    )
    return agreements


def build_agreement_pairs_file(
    tuples_path: str,
    manifest1_path: str,
    manifest2_path: str,
    output_path: str,
    max_per_word: int = 50,
    error_ms: float = 150.0,
    min_containment: float = 0.30,
    top_n_pairs: Optional[int] = None,
    one_per_file: bool = True,
    empty_token: str = "<empty>",
) -> None:
    print("Step 1: Loading disputed tuples...")
    ordered_pairs, target_words = load_disputed_pairs(
        tuples_jsonl_path=tuples_path,
        empty_token=empty_token,
        top_n_pairs=top_n_pairs,
    )
    print(f"Loaded {len(ordered_pairs):,} unique pairs ({len(target_words):,} unique words to mine).")

    print("\nStep 2: Mining timestamp-aligned agreements across both manifests...")
    agreements = mine_agreements_from_two_manifests(
        manifest1_path=manifest1_path,
        manifest2_path=manifest2_path,
        target_words=target_words,
        max_per_word=max_per_word,
        error_ms=error_ms,
        min_containment=min_containment,
        one_per_file=one_per_file,
    )

    print(f"\nStep 3: Writing paired agreement timestamps to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as out_f:
        for w1, w2 in ordered_pairs:
            nw1 = normalize_word(w1) if w1 != empty_token else ""
            nw2 = normalize_word(w2) if w2 != empty_token else ""

            agreements_1 = agreements.get(nw1, [])[:max_per_word] if nw1 else []
            agreements_2 = agreements.get(nw2, [])[:max_per_word] if nw2 else []

            out_record = {
                "word_1": w1,
                "word_2": w2,
                "word_1_count": len(agreements_1),
                "word_2_count": len(agreements_2),
                "word_1_agreements": agreements_1,
                "word_2_agreements": agreements_2,
            }
            out_f.write(json_dumps(out_record) + "\n")

    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find the first 50 timestamp-aligned agreement occurrences for each word in disputed tuples."
    )
    parser.add_argument(
        "--tuples",
        required=True,
        help="Path to tuples-result.jsonl (e.g., smith-waterman/misaligned-with-timestamps/tuples-result.jsonl)",
    )
    parser.add_argument(
        "--manifest1",
        required=True,
        help="Path to Model 1's full JSONL manifest containing word-level timestamps",
    )
    parser.add_argument(
        "--manifest2",
        required=True,
        help="Path to Model 2's full JSONL manifest containing word-level timestamps",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL path for the 50 timestamped agreement pairs per disputed word",
    )
    parser.add_argument(
        "--max-agreements",
        type=int,
        default=50,
        help="Max agreed occurrences to collect per word (default: 50)",
    )
    parser.add_argument(
        "--error-ms",
        type=float,
        default=150.0,
        help="Max midpoint difference in ms for agreement timestamp matching (default: 150.0)",
    )
    parser.add_argument(
        "--min-containment",
        type=float,
        default=0.30,
        help="Min interval overlap / min_duration ratio for agreement matching (default: 0.30)",
    )
    parser.add_argument(
        "--top-n-pairs",
        type=int,
        default=None,
        help="Optional: only collect agreements for the top N most frequent disputed pairs",
    )
    parser.add_argument(
        "--allow-multiple-per-file",
        action="store_true",
        help="Allow taking more than 1 agreement example of the same word from the same audio file",
    )
    args = parser.parse_args()

    build_agreement_pairs_file(
        tuples_path=args.tuples,
        manifest1_path=args.manifest1,
        manifest2_path=args.manifest2,
        output_path=args.output,
        max_per_word=args.max_agreements,
        error_ms=args.error_ms,
        min_containment=args.min_containment,
        top_n_pairs=args.top_n_pairs,
        one_per_file=not args.allow_multiple_per_file,
    )
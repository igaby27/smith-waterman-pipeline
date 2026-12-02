# smith_waterman.py

Word-level local alignment (Smith-Waterman) between the transcripts of two ASR models for the same audio files.

## What it does

For every utterance present in both manifests, it aligns the words of manifest 1 with the words of manifest 2 and reports:

- how similar the two transcripts are (`sw_norm`, `coverage_*`);
- the aligned text of the whole utterance, with every disagreement tagged (`alignment`);
- optionally, the words that were not matched, with their timestamps (`--redirect-unaligned`);
- optionally, the utterances whose similarity falls in a given range (`--redirect`, `--create-manifests`).

Utterances are paired by `audio_filepath`. The input is expected to be **already normalized** (numbers spelled out, lowercase, diacritics unified, no punctuation); the script compares words exactly as they are.

## Why

Comparing two ASR systems with WER only gives one number. This script shows *where* the models disagree and *how*:

- a different word said at the same moment (`<don't match: alineatul | aliniatul>`);
- a word that only one model produced (`<only in 1: ...>`, `<only in 2: ...>`);
- how much of each transcript is shared at all.

That makes it possible to find systematic errors of one model, select utterances where the models agree (likely clean) or disagree (likely wrong), and feed the disagreements to a later step such as an LLM or a manual review.

It uses a **local** alignment so that a long section where one model failed (for example a truncated clip) does not ruin the comparison of the part where both models transcribed the same speech.

## How it works

1. **Read:** both manifests are read in step. If the files are not in the same order, manifest 2 is indexed by `audio_filepath` and looked up.
2. **Extract words** from `--field` (and `--field2` for manifest 2). With `--timestamps-field`, each text word also gets a time (see below).
3. **Score every word pair:**
   - identical words (and at the same time, when times are available): `--match`;
   - anything else: `--mismatch`;
   - a word with no partner: `--gap`.
4. **Smith-Waterman** finds the best-scoring local region. With `--max-segments` greater than 1 it repeats the search on the words not yet used.
5. **Build the full-utterance `alignment`** from the segments: matched words are kept as plain text and everything else is tagged.

### Operations in a segment

| Code | Meaning |
|---|---|
| `M` | identical words (match) |
| `X` | different words (mismatch) |
| `D` | word only in manifest 1 |
| `I` | word only in manifest 2 |

### The "same time" rule

Used only when both sides have timestamps. Two words are at the same time if **either**:

- their overlap is at least `--min-containment` of the duration of the shorter word, **or**
- their midpoints are at most `--error-ms` apart.

Identical words that are not at the same time count as a mismatch. This is the same rule as in `get-tuples-from-smith-waterman.py`; use the same `--error-ms` in both scripts.

Both models report times in steps of 80 ms and draw word boundaries differently (one has words running into each other, the other has tight words), so start times alone are not a reliable test. Midpoints and overlap are.

### Timestamps for text fields (`--timestamps-field`)

`pred_text` has no times, but the `word` list does. The script maps each `pred_text` word to the `word` entry it was spoken as, so the literal words are aligned but the times come from the audio alignment. Words that share one timed entry (for example "două sute treizeci și unu" from `231`) all get that entry's time span. Text words with no timed counterpart take the previous word's time.

### The `alignment` tags

| Tag | Meaning |
|---|---|
| plain word | both manifests have it (a match) |
| `<don't match: a \| b>` | different words at the same time (with no timestamps, any mismatch) |
| `<only in 1: x y>` | words only in manifest 1; also one side of a mismatch that is **not** at the same time |
| `<only in 2: x y>` | words only in manifest 2 |

Inside a gap, words only in 1 are listed first, then words only in 2, then the next matched word.

## Input

JSONL manifests with at least `audio_filepath` and the field(s) you align:

- a **string** (for example `pred_text`): words are split on whitespace;
- a **list of `{"word", "start", "end"}`** (for example `word`): words come with their own times.

## Output

### Main output (`-o`), one line per utterance

| Field | Meaning |
|---|---|
| `audio_filepath` | key of the utterance |
| `n_words_1`, `n_words_2` | number of words on each side |
| `both_empty` | true if neither side has words |
| `full_text_1`, `full_text_2` | the aligned text of each side |
| `sw_score` | score of the best segment |
| `sw_norm` | `sw_score / (match × min(n_words_1, n_words_2))`; 1.0 means one side is fully contained in the other |
| `coverage_1`, `coverage_2` | share of each side's words inside the segments |
| `segments` | per segment: `start_1/end_1`, `start_2/end_2`, `score`, `ops`, `text_1`, `text_2`, `matches`, `mismatches`, `only_1`, `only_2`, `time_1`, `time_2` (times only with timestamps) |
| `alignment` | whole utterance as one tagged string (see above) |
| `alignment_items` | the same as a list of `{op, word_1, word_2, time_1, time_2}` with `op` in `match`, `don't match`, `only in 1`, `only in 2` |

### Unaligned file (`--redirect-unaligned`), one line per utterance that has unmatched words

| Field | Meaning |
|---|---|
| `audio_filepath` | key of the utterance |
| `text_1`, `text_2` | full word sequence of each side |
| `alignment`, `alignment_items` | as above |
| `manifest1`, `manifest2` | every word that is not an exact match in any segment: `{"word", "index", "timestamp": [start, end] or null}`; `index` is the word's position in `text_1` / `text_2` |

Note that `manifest1` / `manifest2` also contain the words of a mismatch, so they are a superset of what `alignment` tags as `only in`.

## Arguments

### Positional

| Argument | Description |
|---|---|
| `manifest1` | First manifest (JSONL). |
| `manifest2` | Second manifest (JSONL). |

### Fields

| Option | Default | Description |
|---|---|---|
| `--field` | `pred_text` | Field to align. A string, or a `{word,start,end}` list such as `word`. |
| `--field2` | same as `--field` | Field in manifest 2, if it has a different name. |
| `--timestamps-field` | none | Timed list (for example `word`) used to give times to the words of a plain-text `--field`. |

### Scoring

| Option | Default | Description |
|---|---|---|
| `--match` | `2.0` | Score for identical words (at the same time, if times are available). |
| `--mismatch` | `-1.0` | Score for different words. |
| `--gap` | `-1.0` | Penalty for a word with no partner. |

`sw_norm` is divided by `--match`, so a perfect alignment gives 1.0 for any value. Changing the ratio between match and the two penalties changes which alignment wins; the paper "Spoken-Term Discovery using Discrete Speech Units" uses +1 / -1 / -1.

### Same-time rule

| Option | Default | Description |
|---|---|---|
| `--error-ms` | `200` | Words are at the same time if their midpoints are at most this many ms apart. |
| `--min-containment` | `0.3` | Words are at the same time if they overlap by at least this fraction of the shorter word. |

### Segments

| Option | Default | Description |
|---|---|---|
| `--max-segments` | `1` | Number of local alignments per utterance (repeated search). On SpeD vs canary, 3 segments recovered only about 30 words in 47,000, so `1` is enough. If you raise it, also raise `--min-words`. |
| `--min-words` | `1` | Minimum matched words for a segment to be accepted. The search stops at the first segment that is smaller or overlaps one already found. Use `3` or more with `--max-segments` above 1. |

### Output files

| Option | Default | Description |
|---|---|---|
| `-o`, `--output` | `sw_<manifest1>__<manifest2>__<field>.jsonl` next to the script | Main output. |
| `--redirect-unaligned` | off | Also write the unaligned-words file. |
| `--unaligned-output` | `<output>_unaligned.jsonl` | Path of the unaligned-words file. |
| `--redirect` (alias `--reddirect`) | off | Also write the full result lines whose `sw_norm` is inside `--interval` to a separate file. Requires `--interval`. |
| `--interval LOW-HIGH` | none | Inclusive `sw_norm` range, for example `0.4-0.6`. Required by `--redirect` and `--create-manifests`. |
| `--redirect-output` | `<output>_sw_norm_LOW-HIGH.jsonl` | Path of the redirected file. |
| `--create-manifests` | off | Write two new manifests `{audio_filepath, duration, text}`, one per input, with the utterances whose `sw_norm` is inside `--interval`. `text` is the aligned field. Requires `--interval`. |
| `--manifests-dir` | folder of `--output` | Folder for the two new manifests (named `<input>_sw_norm_LOW-HIGH.jsonl`). Refuses to overwrite an input. |

### Performance and testing

| Option | Default | Description |
|---|---|---|
| `--workers` | CPU count minus 2 | Worker processes. |
| `--max-lines` | all | Stop after N lines of manifest 1 (for quick tests). |

## Examples

Compare the `pred_text` of two models, using the `word` field for times, and keep the unaligned words:

```bash
python smith-waterman/smith_waterman.py \
  Transcript_normalized/SpeD-GabiP/FULL_SPED-RO-parakeet-GabiP.jsonl \
  Transcript_normalized/canary-1b-v2/normalized_canary-v2.jsonl \
  --field pred_text --timestamps-field word \
  --error-ms 200 --min-containment 0.3 \
  -o smith-waterman/sw_SpeD_canary.jsonl \
  --redirect-unaligned \
  --unaligned-output smith-waterman/misaligned-with-timestamps/SpeD-GabiP-canary.jsonl
```

Align the timed `word` lists directly:

```bash
python smith-waterman/smith_waterman.py A.jsonl B.jsonl --field word
```

Plain text only, no timing:

```bash
python smith-waterman/smith_waterman.py A.jsonl B.jsonl --field pred_text
```

Select utterances where the models mostly agree and write them as new manifests:

```bash
python smith-waterman/smith_waterman.py A.jsonl B.jsonl --interval 0.8-1 --create-manifests --manifests-dir out/
```

Quick test on the first 1,000 lines:

```bash
python smith-waterman/smith_waterman.py A.jsonl B.jsonl --field pred_text --timestamps-field word --max-lines 1000 -o /tmp/test.jsonl
```

At the end the script prints the number of utterances written, the unaligned and redirected counts, the number of utterances missing in manifest 2, the mean `sw_norm` and `coverage_1`, and a histogram of `sw_norm` in five buckets.

## Requirements

- Python with `numpy` (required).
- `numba` (optional): speeds up the alignment a lot.
- `tqdm` (optional): progress bar.

The `nemo` conda environment has everything needed. `num2words` and `normalize_text.py` are not needed any more.

## Limitations

- **Normalization is not done here.** `Kosovo,` and `kosovo` are different words. Normalize the input first.
- **Local alignment keeps one region by default.** Identical, same-time words outside the best region are tagged `only in 1` / `only in 2`. On 1,000 SpeD vs canary utterances this affected about 3.7% of the tagged words (384 of 10,255). `--max-segments` does not fix it; a global pass over the leftover words would.
- **`sw_norm`, `coverage_*` and `segments` describe the Smith-Waterman region only,** while `alignment` covers the whole utterance.
- **Timestamps of text words are borrowed.** If the `word` list and `pred_text` disagree a lot, the borrowed times can be off for the disputed words.
- **Segments in a different order in the two texts** are not prevented. They were not seen on the tested data, but downstream scripts that pair words by position should use `--max-segments 1`.

## Related scripts

| Script | Use |
|---|---|
| `unaligned_app.py` | Streamlit timeline of the unaligned words. |
| `count_unaligned_words.py` | Per-model counts of words the other model did not say. |
| `get-tuples-from-smith-waterman.py` | `(word_1, word_2, time_1, time_2)` tuples from the unaligned file; use the same `--error-ms`. |

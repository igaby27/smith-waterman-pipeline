"""Timeline of the words that `smith_waterman.py --redirect-unaligned` left unmatched in each manifest.

Run:
    streamlit run unaligned_app.py -- sw_unaligned.jsonl [--name-1 EEK] [--name-2 canary]
"""
import argparse
import html
import json
import re
import sys
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

YEAR_RE = re.compile(r"[/_]((?:19|20)\d{2})[/_]")
FP_RE = re.compile(rb'"audio_filepath"\s*:\s*"([^"]+)"')
COLORS = {"only_1": "#a50f15", "only_2": "#54278f", "overlap": "#b35900", "untimed": "#7f7f7f"}
MIN_DRAW = 0.02


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("unaligned", help="JSONL written by smith_waterman.py --redirect-unaligned")
    p.add_argument("--name-1", default="manifest 1")
    p.add_argument("--name-2", default="manifest 2")
    return p.parse_args(sys.argv[1:])


def year_of(fp):
    m = YEAR_RE.search(fp)
    return int(m.group(1)) if m else None


@st.cache_data(show_spinner=False, max_entries=20)
def load(path, year, query, both_sides, limit, skip):
    """Stream the file and return the first `limit` matching records after skipping `skip`."""
    out, seen = [], 0
    with open(path, "rb", buffering=16 * 1024 * 1024) as f:
        for line in f:
            m = FP_RE.search(line, 0, 2000)
            if not m:
                continue
            fp = m.group(1).decode("utf-8", "replace")
            if (year is not None and year_of(fp) != year) or (query and query not in fp):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if both_sides and not (rec.get("manifest1") and rec.get("manifest2")):
                continue
            seen += 1
            if seen <= skip:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
    return out


def to_boxes(words):
    """Merge consecutive words sharing one timestamp (e.g. a spelled-out number) into one box."""
    boxes, untimed = [], []
    for w in words or []:
        ts = w.get("timestamp")
        if not ts:
            untimed.append((w.get("index"), w.get("word", "")))
            continue
        s, e = float(ts[0]), float(ts[1])
        if boxes and boxes[-1]["start"] == s and boxes[-1]["end"] == e:
            boxes[-1]["word"] += " " + w["word"]
            boxes[-1]["idx"].append(w.get("index"))
        else:
            boxes.append({"word": w["word"], "start": s, "end": e, "draw_end": max(e, s + MIN_DRAW),
                          "idx": [w.get("index")]})
    return boxes, untimed


def overlapping_pairs(b1, b2):
    return [(i, j) for i, a in enumerate(b1) for j, b in enumerate(b2)
            if min(a["draw_end"], b["draw_end"]) > max(a["start"], b["start"])]


def shift_color(d):
    a = abs(d)
    return "#2ca02c" if a < 0.08 else ("#ffbf00" if a < 0.25 else "#d62728")


def timeline_figure(b1, b2, pairs, name1, name2, total, x_range):
    """Two lanes of word boxes; boxes overlapping a word of the other lane are linked by Δstart-colored lines."""
    Y1, Y2, H = 3.0, 0.0, 0.45
    kinds = ({i for i, _ in pairs}, {j for _, j in pairs})
    legend = {"overlap": "different word at the same time",
              "only_1": f"only in {name1}", "only_2": f"only in {name2}"}
    fig = go.Figure()

    for i, j in pairs:
        a, b = b1[i], b2[j]
        ds, de = b["start"] - a["start"], b["end"] - a["end"]
        fig.add_trace(go.Scatter(
            x=[a["start"], b["start"]], y=[Y1 - H, Y2 + H], mode="lines",
            line=dict(color=shift_color(ds), width=2 if abs(ds) >= 0.08 else 1),
            hoverinfo="text", showlegend=False,
            hovertext=f"{html.escape(a['word'])} → {html.escape(b['word'])}<br>Δstart={ds:+.3f}s Δend={de:+.3f}s",
        ))

    shown = set()
    for lane, (boxes, y, name, only) in enumerate(((b1, Y1, name1, "only_1"), (b2, Y2, name2, "only_2"))):
        lx, lt, lc = [], [], []
        for k, bx in enumerate(boxes):
            kind = "overlap" if k in kinds[lane] else only
            s, e, de = bx["start"], bx["end"], bx["draw_end"]
            fig.add_trace(go.Scatter(
                x=[s, de, de, s, s], y=[y - H, y - H, y + H, y + H, y - H],
                fill="toself", mode="lines", line=dict(color="black", width=0.6),
                fillcolor=COLORS[kind], opacity=0.85, hoveron="fills+points", hoverinfo="text",
                hovertext=f"<b>{html.escape(bx['word'])}</b> [{html.escape(name)}]<br>"
                          f"start={s:.3f}s  end={e:.3f}s  dur={e - s:.3f}s",
                name=legend[kind], legendgroup=kind, showlegend=kind not in shown,
            ))
            shown.add(kind)
            lx.append((s + de) / 2)
            lt.append(f"<b>{html.escape(bx['word'])}</b>")
            lc.append(COLORS[kind])
        fig.add_trace(go.Scatter(
            x=lx, y=[y + (H + 0.35 if lane == 0 else -H - 0.35)] * len(lx), mode="text", text=lt,
            textfont=dict(size=13, color=lc), hoverinfo="skip", showlegend=False, cliponaxis=True,
        ))

    for c, t in (("#2ca02c", "|Δ|<80ms"), ("#ffbf00", "80–250ms"), ("#d62728", "|Δ|≥250ms")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=c, width=2),
                                 name=f"shift {t}", legendgroup="shift"))

    span = x_range[1] - x_range[0]
    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
        hoverlabel=dict(font_size=13), dragmode="zoom",
        xaxis=dict(title="time (s)", range=list(x_range), showgrid=True, gridcolor="#eee",
                   dtick=0.25 if span <= 4 else (0.5 if span <= 10 else 1),
                   rangeslider=dict(visible=True, thickness=0.08, range=[0, total])),
        yaxis=dict(tickvals=[Y1, Y2], ticktext=[f"<b>1</b>: {html.escape(name1)}", f"<b>2</b>: {html.escape(name2)}"],
                   range=[Y2 - 1.4, Y1 + 1.4], showgrid=False, zeroline=False, fixedrange=True),
        legend=dict(orientation="h", y=1.1),
    )
    return fig


def words_html(boxes, overlapped, only):
    if not boxes:
        return '<span style="color:#888">—</span>'
    return " ".join(
        f'<span title="{b["start"]:.2f}–{b["end"]:.2f}s" style="background:'
        f'{COLORS["overlap" if k in overlapped else only]};color:#fff;padding:2px 5px;border-radius:4px">'
        f'{html.escape(b["word"])}</span>'
        for k, b in enumerate(boxes))


def lane_kinds(boxes, overlapped, only, untimed):
    """Map word position in the sentence -> highlight kind."""
    kinds = {i: "untimed" for i, _ in untimed if i is not None}
    for k, b in enumerate(boxes):
        for i in b["idx"]:
            if i is not None:
                kinds[i] = "overlap" if k in overlapped else only
    return kinds


def sentence_html(text, kinds):
    return " ".join(
        f'<span style="background:{COLORS[kinds[i]]};color:#fff;padding:2px 5px;border-radius:4px">'
        f'{html.escape(w)}</span>' if i in kinds else html.escape(w)
        for i, w in enumerate(text.split())) or '<span style="color:#888">—</span>'


def table_rows(b1, b2, pairs):
    rows = []
    for i, j in pairs:
        a, b = b1[i], b2[j]
        rows.append({"kind": "overlap", "word_1": a["word"], "start_1": a["start"], "end_1": a["end"],
                     "word_2": b["word"], "start_2": b["start"], "end_2": b["end"],
                     "d_start": round(b["start"] - a["start"], 3), "d_end": round(b["end"] - a["end"], 3)})
    p1, p2 = {i for i, _ in pairs}, {j for _, j in pairs}
    rows += [{"kind": "only_1", "word_1": a["word"], "start_1": a["start"], "end_1": a["end"]}
             for i, a in enumerate(b1) if i not in p1]
    rows += [{"kind": "only_2", "word_2": b["word"], "start_2": b["start"], "end_2": b["end"]}
             for j, b in enumerate(b2) if j not in p2]
    rows.sort(key=lambda r: min(r.get("start_1", 1e9), r.get("start_2", 1e9)))
    return rows


def main():
    st.set_page_config(page_title="Unaligned words timeline", layout="wide")
    args = parse_args()
    name1, name2 = args.name_1, args.name_2

    st.title("Unaligned words: timestamp comparison")
    st.caption(f"`{args.unaligned}`")

    with st.sidebar:
        with st.form("load"):
            year = st.selectbox("Year", ["All"] + list(range(2009, 2021)))
            query = st.text_input("audio_filepath contains", "")
            both_sides = st.checkbox("Only recordings with unaligned words in both manifests", True)
            n = st.number_input("Number of recordings", 1, 500, 10)
            skip = st.number_input("Skip first K matching recordings", 0, 10_000_000, 0)
            st.form_submit_button("Load", type="primary")
        show_tables = st.checkbox("Show word tables", True)
        default_win = st.slider("Default timeline window (s)", 2.0, 60.0, 15.0, 1.0)

    t0 = time.time()
    with st.spinner("Streaming the unaligned file..."):
        recs = load(args.unaligned, None if year == "All" else year, query.strip(), both_sides, int(n), int(skip))
    st.sidebar.caption(f"Loaded {len(recs)} recordings in {time.time() - t0:.1f}s")
    if not recs:
        st.warning("No recordings match the filters.")
        st.stop()

    parsed = []
    for rec in recs:
        b1, u1 = to_boxes(rec.get("manifest1"))
        b2, u2 = to_boxes(rec.get("manifest2"))
        parsed.append((rec, b1, b2, u1, u2, overlapping_pairs(b1, b2)))

    all_pairs = [(p[1][i], p[2][j]) for p in parsed for i, j in p[5]]
    c = st.columns(5)
    c[0].metric("Recordings", len(parsed))
    c[1].metric(f"Unaligned words: {name1}", sum(len(r.get("manifest1") or []) for r in recs))
    c[2].metric(f"Unaligned words: {name2}", sum(len(r.get("manifest2") or []) for r in recs))
    c[3].metric("Overlapping pairs", len(all_pairs))
    c[4].metric("Mean |Δstart| (pairs)",
                f"{sum(abs(b['start'] - a['start']) for a, b in all_pairs) / len(all_pairs):.3f}s"
                if all_pairs else "—")
    st.divider()

    for k, (rec, b1, b2, u1, u2, pairs) in enumerate(parsed, 1):
        fp = rec.get("audio_filepath", "")
        title = (f"{k}. {fp.rsplit('/', 1)[-1]}  —  {name1}: {len(b1)} · {name2}: {len(b2)} · "
                 f"overlaps: {len(pairs)}")
        with st.expander(title, expanded=k <= 3):
            st.caption(fp)
            p1, p2 = {i for i, _ in pairs}, {j for _, j in pairs}
            if "text_1" in rec:
                line1 = sentence_html(rec["text_1"], lane_kinds(b1, p1, "only_1", u1))
                line2 = sentence_html(rec.get("text_2", ""), lane_kinds(b2, p2, "only_2", u2))
            else:
                line1, line2 = words_html(b1, p1, "only_1"), words_html(b2, p2, "only_2")
            st.markdown(
                f'<div style="font-size:15px;line-height:2">'
                f'<b>1</b> ({html.escape(name1)}): {line1}<br>'
                f'<b>2</b> ({html.escape(name2)}): {line2}<br>'
                f'<span style="font-size:12px;color:#888">'
                f'<span style="background:{COLORS["overlap"]};color:#fff;padding:1px 4px;border-radius:3px">'
                f'different word at the same time</span> · '
                f'<span style="background:{COLORS["only_1"]};color:#fff;padding:1px 4px;border-radius:3px">'
                f'only in {html.escape(name1)}</span> · '
                f'<span style="background:{COLORS["only_2"]};color:#fff;padding:1px 4px;border-radius:3px">'
                f'only in {html.escape(name2)}</span></span></div>',
                unsafe_allow_html=True,
            )
            if u1 or u2:
                st.caption(f"Without timestamp — {name1}: {' '.join(w for _, w in u1) or '—'} | "
                           f"{name2}: {' '.join(w for _, w in u2) or '—'}")
            if not (b1 or b2):
                continue
            total = max(bx["draw_end"] for bx in b1 + b2) + 0.5
            first = max(0.0, min(bx["start"] for bx in b1 + b2) - 0.5)
            win = st.slider("View window (s)", 0.0, total, (first, min(total, first + default_win)),
                            step=0.5, key=f"win_{k}_{fp}")
            st.plotly_chart(timeline_figure(b1, b2, pairs, name1, name2, total, win),
                            width="stretch", key=f"tl_{k}_{fp}")
            if show_tables:
                df = pd.DataFrame(table_rows(b1, b2, pairs))
                st.dataframe(df.style.apply(
                    lambda r: [f"background-color: {COLORS[r['kind']]}33"] * len(r), axis=1),
                    width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

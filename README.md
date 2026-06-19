# Noisy Memo

Local, ephemeral real-time meeting assistant. See `noisy-memo-v1-build-plan.md`
for the full spec. Nothing is recorded or written to disk.

## Status

- **M0 — Audio + ASR core** ✅ — capture the output monitor, transcribe with
  faster-whisper `small.en`, print the live transcript to the console.
- **M1 — Knowledge-base pipeline** ✅ — ingest a folder of mixed files → chunk →
  embed → query top-k snippets from a CLI.
- **M2 — Wire transcript → retrieval** ✅ — rolling transcript window drives
  continuous KB retrieval; matching snippets print to the console as people talk.
- **M3 — Live memo UI** ✅ — FastAPI + WebSocket serve an auto-scrolling browser
  page of snippet cards beside your call, with disclosure header and Clear button.
- **M4 — Polish** ✅ — VAD end-of-speech segmentation (default), readable source
  labels, similarity floor + recency dedup + window tuning knobs. **v1 complete.**
- **v2 — LLM assist** ✅ — Kimi K2.6 reads the live transcript + retrieved notes
  and surfaces a short *answer/explanation* (not just the raw note), self-gating
  with SKIP. Optional: `--no-assist` (or no key) = pure-local v1.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

## Run M0

```bash
.venv/bin/python m0.py            # capture the active output sink's monitor
.venv/bin/python m0.py --list     # list capture sources
.venv/bin/python m0.py --target <source-name>
```

### Online vs in-person meetings

- **Online (Zoom/Teams/Meet):** capture the output `.monitor` (default) — that's
  the remote participants' voices.
- **In-person:** capture the **mic source** instead, e.g.
  `--target alsa_input.<…>.HiFi__Mic__source` — transcribes the room.

### Tuning latency

`small.en` already runs ~11× realtime on this laptop, so the felt latency is the
window-fill time, not compute. Lower it for snappier updates:

```bash
.venv/bin/python m0.py --seconds 3              # ~3s updates instead of 5
.venv/bin/python m0.py --model base.en --seconds 2   # snappiest
```

Models: `tiny.en` (fastest) · `base.en` · `small.en` (best, default).

Play meeting audio (or any speech) through your speakers/headphones; the
transcript prints to the terminal. Mute notifications during real meetings —
the generic monitor captures all system audio. Ctrl-C to stop.

### Gotcha: capture the right source (not the mic)

We use `parec --device <name>`, which attaches reliably to a source by name —
including `.monitor` sources and the `@DEFAULT_MONITOR@` / `@DEFAULT_SOURCE@`
aliases. Do **not** use `pw-record --target <name>`: when the name doesn't
resolve it silently falls back to the default source (the microphone), so you
end up transcribing yourself instead of the meeting. `m0.py` prints the target
it's capturing — make sure it's the `.monitor` for online calls (or the mic for
`--mic`). Capture works even when the output sink is muted; what matters is that
the meeting app's audio is actually routed to the sink you're monitoring.

## Knowledge base (M1)

Before a meeting, drop your prep documents into `kb_files/` (or any folder), then
query them. For a large prep set or web sources, see the build step below.

```bash
.venv/bin/python m1.py                  # ingest ./kb_files, then ask questions
.venv/bin/python m1.py --kb path/to/dir # a different folder
.venv/bin/python m1.py --k 5            # snippets per query (default 3)
```

Type a question; you get the top-k matching snippets with their source file and a
similarity score. Empty line / Ctrl-D quits.

- **Supported formats:** `.txt` `.md` `.csv` `.html` `.docx` `.pdf` (text-based;
  scanned/image PDFs are detected and skipped — OCR is out of scope for v1).
- **Embeddings:** `bge-small-en-v1.5` via **fastembed** (onnxruntime, no PyTorch —
  reuses the runtime faster-whisper already pulls in). Retrieval is brute-force
  cosine over a normalized matrix; no FAISS needed for a per-meeting KB.
- Everything is in-memory and rebuilt each run; nothing is persisted.

### Pre-session build for a large KB (optional)

For a big or web-based prep set, compile a `sources/` folder into clean KB notes
before the session:

```bash
# drop documents into sources/  and/or list links in sources/urls.txt
.venv/bin/python build_kb.py        # sources/ -> kb_files/
.venv/bin/python m3.py              # then run the session
```

- **Files** (pdf/docx/txt/md/csv/html) → parsed losslessly.
- **URLs** (one per line in `sources/urls.txt`) → fetched and reduced to the main
  article text — ads / nav / boilerplate stripped, the actual content kept — via
  `trafilatura`. Cloudflare-protected pages may be skipped.
- **Fully local & lossless:** nothing is sent to any LLM during the build. It
  writes clean `.md` notes into `kb_files/` and never deletes your other files.
  Skip this entirely if you just have a few files — drop them straight in `kb_files/`.

## Live memo to console (M2)

Ties M0 + M1 together: capture audio → transcribe → keep a rolling transcript
window → continuously retrieve matching KB snippets and print them as the
conversation moves.

```bash
.venv/bin/python m2.py                  # monitor capture + ./kb_files
.venv/bin/python m2.py --show-transcript    # also echo the transcript (stderr)
.venv/bin/python m2.py --mic            # in-person mode
```

Output line per surfaced snippet: `[score] source_file: snippet`.

- **Segmentation (M4):** by default audio is split on **end-of-speech (VAD)** so
  each query is a complete utterance — short remarks surface right after the pause
  and chunks never cut mid-sentence. `--max-segment N` caps a long monologue chunk
  (default 15 s). `--no-vad` reverts to fixed windows, sized by `--seconds`.
- `--seconds N` — fixed-window size, only used with `--no-vad` (default 12).
- `--min-score F` — similarity floor (default **0.55**). Filler/noise speech tops
  out around ~0.5 while real topic matches score ~0.6+, so 0.55 sits in the gap.
  Raise it if you still see random docs; lower it if real notes are missed.
- `--window N` — rolling transcript seconds fed to retrieval (default 25)
- `--k N` — snippets per query (default 3)
- `--model` / `--threads` — same ASR knobs as M0

A snippet won't re-post within ~30 s (recency dedup), so the memo stays readable.
The memo prints to stdout and status/transcript to stderr, so you can pipe just
the memo: `m2.py 2>/dev/null`.

## Live memo in the browser (M3)

The real product surface: the same pipeline, streamed to an auto-scrolling web
page you put next to your meeting window.

```bash
.venv/bin/python m3.py                 # then open http://127.0.0.1:8000
.venv/bin/python m3.py --mic           # in-person mode
.venv/bin/python m3.py --port 8001     # if 8000 is taken
```

Open the printed URL in a normal browser window. The page shows:

- a persistent **disclosure reminder** (tell participants an AI is transcribing);
- a green/red **connection dot** and a status / "heard:" line;
- **snippet cards** (text + source file + score) that appear as topics come up;
- a **Clear** button.

Same knobs as M2 (`--seconds` `--min-score` `--window` `--k` `--model` `--threads`),
plus `--host` / `--port`. No always-on-top and no global hotkeys, so Wayland
screen/input restrictions never apply. Pipeline runs in a background thread;
nothing is persisted.

## v2 — LLM assist (Kimi K2.6)

On top of retrieval, an LLM reads the rolling transcript + the top notes and
surfaces a short **answer or explanation** in a gold "💡 Assist" card — the thing
v1 couldn't do (turn `CRM → Zoho (admin…)` into "Zoho", or explain a concept in a
lecture). It self-gates: if nothing is genuinely useful it stays quiet (SKIP).

- **Both modes:** in a meeting it answers questions asked of you; in a lecture it
  explains/clarifies what's being discussed. A line that looks like a question
  (ends in `?` or starts with what/how/why/…) jumps the rate-limit for a fast answer.
- **Runs off the ASR thread** so transcription never stalls; rate-limited
  (`--assist-every`, default 12 s) and deduped.
- **Two windows, decoupled:** the KB lookup uses a short, focused window
  (`--window`, 25 s) for precise note selection, while the LLM gets a much longer
  slice of the conversation (`--assist-window`, default 60 s) so it actually
  understands the thread of discussion. Raise `--assist-window` for lectures.
- **Model:** Kimi K2.6 (Moonshot), key from Paperclip `MOONSHOT_API_KEY`
  (non-thinking, temp 0.6).

When the assist is on, the **💡 answer is the output and the raw retrieval cards
are hidden** (they were just note dumps). `--show-notes` brings them back for
provenance. The terminal logs each assist (`[assist] ✓ …` / `· skip`) so you can
see it working.

```bash
.venv/bin/python m3.py                  # assist on (needs MOONSHOT_API_KEY); 💡 answers only
.venv/bin/python m3.py --show-notes     # also show the raw retrieval cards
.venv/bin/python m3.py --no-assist      # pure-local v1 (raw notes only, nothing leaves device)
.venv/bin/python m3.py --assist-every 8 # more frequent assists
```

**Privacy:** this is the one part that leaves the device — the transcript (which
includes other people's speech) is sent to Moonshot for the assist call. KB files,
audio, and the transcript buffer otherwise stay local and ephemeral. Use
`--no-assist` (or unset the key) to keep everything on-device. The disclosure
header still applies; tell participants.

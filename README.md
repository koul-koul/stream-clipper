# Stream Clipper

**Turn long streams into watchable Instagram Reels — automatically.**

Paste a Twitch or YouTube VOD link. Stream Clipper reads the chat replay,
transcribes the promising moments, and retention-scores every candidate
on what is actually said — then cuts vertical 9:16 clips with
topic-aware boundaries (never mid-sentence, never trailing off-topic)
and word-by-word yellow karaoke captions. Layout is **auto** by
default: split-screen (gameplay on the top half, streamer's face on
the bottom half, panels meeting directly at the centre seam, no brand
bar) only when a corner facecam sits over gameplay; with no facecam
or an IRL / Just Chatting / no-game source it cuts a single
full-screen frame instead (see Layout below).

- **Candidates:** chat spikes (tier 1) plus transcript/semantic
  moments (tier 2), with a retention quality bar that can veto every
  tier. **Volume/loudness is never used** to find, boost or rank
  clips (2026-12-24).
- **Proven live:** clips produced by this pipeline are published on
  Instagram at [@streamclips183](https://www.instagram.com/streamclips183).
- **Automated tests**, dark/minimal local web UI, no build step.

> Only clip streams you own or have explicit creator permission to
> repost (e.g. official creator clipping programs).

## How it works

```
VOD link (Twitch / YouTube / yt-dlp sites)
  -> chat replay fetch (Twitch GraphQL / YouTube live-chat)
  -> candidate pool: chat spikes + transcript story moments
     (no chat replay -> transcript moments only; neither -> no clips)
  -> transcription of candidate windows only (platform captions or local Whisper)
  -> retention scoring 0-100 (semantic, speech, story, chat) + quality bar
  -> topic-context window refinement (setup -> payoff, off-topic trimmed)
  -> FFmpeg cut to 1080x1920 (auto layout: split game/face, or
     full-screen for IRL/no-facecam), karaoke captions + hook title
  -> review queue with scores, reasons, hooks and ready-to-post captions
```


Detects hype moments in timestamped stream chat logs, retention-scores candidate moments, cuts variable-length (roughly 15-45s) vertical **9:16** (`1080×1920`) Instagram Reels with FFmpeg, builds a review queue (`clips/queue.json`), and publishes approved clips through the **official Instagram Graph API** (never raw passwords).

> **Permissions note:** Only clip streams you own or have explicit creator permission to repost (e.g., official creator clipping programs).

## Quick Start

1. **Paste a YouTube or Twitch VOD link directly** (downloads video + chat replay, detects chat spikes — without chat replay only transcript moments from captions can be clipped, loudness is never a fallback — and cuts **-10s to +10s** vertical `1080×1920` Reels):
   ```powershell
   pip install -r requirements.txt
   python -m src.main url "https://www.youtube.com/watch?v=YOUR_VOD_ID"
   ```
   *(Twitch VOD chat replay is fetched automatically; no extra install.)*

2. Run the built-in end-to-end demo (uses Python stdlib + FFmpeg—no extra installs needed):
   ```powershell
   python -m src.main demo
   ```
3. Clip your own VOD + chat log (JSON, TwitchDownloader chat export, or CSV `time,user,message`):
   ```powershell
   python -m src.main clip --video path\to\vod.mp4 --chat path\to\chat.json
   ```
   - `--mode auto` (default, alias `--layout auto`): split **only**
     when a corner facecam over gameplay actually exists. With
     `--facecam none`, or an IRL / Just Chatting / no-game category
     (from the download metadata, `--category`, `--source-kind`, or
     an IRL/Just Chatting title hint), auto cuts a single
     full-screen `1080×1920` frame (scale-to-fill + centre crop, no
     partition, no blur bands). The resolved layout and reason are
     recorded per clip in `queue.json` (`resolved_layout`,
     `layout_requested`, `layout_reason`).
   - `--mode fullscreen`: manual override — single full-screen frame.
   - `--mode split`: manual override — reference style, gameplay
     panel on top (half the height), facecam panel directly below
     it (half), no brand bar or black strips. The facecam is cropped
     from its corner overlay (`--facecam bottom-left` default; other
     corners, an explicit fractional `x:y:w:h` crop, or `none` for a
     blurred-fill bottom panel).
   - `--mode blur`: blurred vertical background + sharp centered 16:9 stream frame.
   - `--mode crop`: center-cropped 9:16 vertical frame.
4. Install optional API publishing dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Test publishing safely (dry-run by default):
   ```powershell
   python -m src.main publish --queue demo_output\clips\queue.json --clip <clip-id>
   ```

## Web UI (local frontend)

Prefer a browser over the CLI? Start the local web app and paste a stream link:

```powershell
pip install -r requirements.txt
python -m src.webapp
```

Then open <http://127.0.0.1:8765> in your browser. Paste a YouTube, Twitch, or
other-platform VOD link and it returns vertical clips ranked by retention score:

1. **Chat spike** (tier 1)
2. **Transcript moment** (tier 2 — semantic/story moments from captions;
   the only candidates when there is no chat replay)

Volume/loudness plays no part. The UI shows platform detection, honest
job stages, a chat spike timeline chart, and a review queue with 9:16
previews, tier/signal labels and
scores. It binds to `127.0.0.1` only — a local tool with no login, so don't
expose it to your network. You still need **FFmpeg** (with `ffprobe`, ideally
built with libass for subtitle burn-in) on your PATH.

<!-- Screenshot: add a Web UI screenshot here (docs/screenshot.png). -->

### Layout: auto / full-screen / split

Vertical framing defaults to **Auto** in the web UI and CLI
(`--mode auto`): the split (gameplay over facecam) is used only when
a corner facecam over gameplay actually exists. Set **Facecam** to
*None* (or `--facecam none`), or clip an IRL / Just Chatting / no-game
source (detected from the download's category metadata, or
`--category` / `--source-kind`), and auto cuts one full-screen
1080×1920 frame — subject centred, no partition, no blur bands.
**Full-screen**, **Split**, **Blur fill** and **Centre crop** remain
manual overrides. Every clip/job records the resolved layout and why
(`resolved_layout`, `layout_reason`).

### Retention-first selection (v2)

Loud is not the same as watchable. The first live test cut the five
loudest moments of a two-hour stream and they were mostly contextless
shouting and production talk ("full cam", "full screen") — nothing to
hold an Instagram viewer's attention. Selection now works differently:

- **Candidate pool is wider than spikes**: chat spikes and
  transcript-proposed story moments enter the pool (transcript slots
  are reserved so busy chat cannot starve them). Without chat replay
  the pool is transcript moments only; with neither chat nor a
  transcript, no clips are cut — the loudest moments are never used.
- **Every candidate is retention-scored 0-100** from what is actually
  said: semantic hook/interestingness (hook phrases, questions,
  surprise/conflict, laughter, money/numbers, named entities), speech
  density, story completeness (setup -> payoff, sentence boundaries),
  plus chat as a smaller signal (weights: semantic 35, speech 20,
  story 20, chat 25). Tier (1 chat spike > 2 transcript moment) feeds
  the score, but the **quality bar vetoes every tier**.
- **Music-only / low-speech moments are rejected** however big the
  chat spike was,
  as are repetition loops and production/meta talk.
- **Hook-first, topic-context editing**: the transcript is segmented
  into sentence/topic units (discourse markers, pauses, keyword shift,
  sentence completion). Clips start where the topic/setup begins — a
  complete sentence start, never mid-sentence — include enough context
  for a cold viewer to follow, and end when that topic/sentence
  completes or pays off, trimming trailing off-topic drift even if chat
  is still spiking. Context completeness/coherence is scored, and each
  clip carries a topic label plus a context reason. Sentence
  completion is enforced at both edges (`refine_window`): a clip must
  not cut while the speaker is still talking, so the end extends to
  sentence/topic completion — terminal punctuation, a pause, or no
  continuation — past the soft max up to a hard 2-minute cap, and
  otherwise trims back to the last complete sentence; the start is
  treated the same way, and incomplete edges are heavily penalised in
  scoring. Roughly 15-45s, dead air trimmed. The first ~2 seconds show a truthful on-screen
  hook quote from the transcript; captions are large, word-by-word,
  and inside the Instagram safe zone.
- **Explainability**: each clip shows its retention score, breakdown
  (chat / speech / hook / story) and why it was picked.
  Rejected moments are listed with why they fell short and are not cut.
  If nothing passes the bar (default 45/100, adjustable in settings or
  `--retention-threshold`), the job says so honestly and cuts nothing
  rather than outputting weak clips.
- Scoring needs a transcript: platform captions when available, or
  optional local Whisper transcribing only candidate windows (so a
  multi-hour Twitch VOD is not transcribed end to end). With no transcript, clips are labelled
  "retention not verified" and ranked by chat score only — never
  presented as quality-checked.


### Subtitles and motion graphics

- **Subtitles** are burned into each clip, timed to speech, with   **word-by-word karaoke highlighting**: the currently-spoken word is   highlighted (yellow `#FFD700` by default) via ASS `\k` timing, built   into the pipeline. Captions are **single-line** short chunks (max 5 words / 24 characters, no wrapping) advancing as he speaks; cues without word timings (platform SRT/VTT) are re-timed from the audio with faster-whisper word timestamps before cutting (`ensure_word_timings`), so the highlight stays in sync; proportional estimation is only an explicit last resort and is flagged in `queue.json` (`caption_timing_warning`) and the web UI, never silent. In the web UI settings you can turn the karaoke   highlight off or change its colour (presets or any hex colour);   settings fields are `caption_highlight` (default `true`) and   `caption_highlight_colour` (default `"#FFD700"`). 
  Plus `.srt`/`.vtt`
  sidecars per clip. `Auto` uses platform
  caption tracks downloaded with the VOD when available. `Whisper` transcribes
  locally with the optional [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  (`pip install faster-whisper`; first use downloads a model — tiny ≈75 MB,
  base ≈145 MB, small ≈465 MB). If neither is available the clip is labelled
  "No captions available" instead of faking subtitles. Transcription accuracy
  varies with language, slang, shouting and game audio — treat captions as a
  reviewable draft. English works best.
- **Hook title**: the clip's topic/context line in vivid yellow bold
  display type (heavy black outline) for the first ~4 seconds —
  horizontally centred just above the seam between the two panels in
  split layout (on the gameplay, never over the creator's face), and
  in the upper third of the frame in full-screen layout.
  **Motion graphics** (off by default / subtle / bold): spike-score
  badge, progress bar and punch-in zoom remain available in settings.

### What it can and can't clip

| Source | Video | Chat replay | Detection |
|---|---|---|---|
| YouTube stream VOD | ✅ via yt-dlp | ✅ when the VOD has live-chat replay | Chat spikes + transcript moments; no chat -> transcript only |
| Twitch VOD | ✅ via yt-dlp | ✅ built-in GraphQL chat fetch | Chat spikes + transcript moments; no chat -> transcript only |
| Other sites yt-dlp supports (e.g. Kick, Vimeo, X, TikTok) | ⚠️ best-effort | ❌ | Transcript moments only (captions needed), else no clips |

- **VODs/replays only** — a stream that is still live won't work; wait for the VOD.
- Private, members-only, sub-only, or login-walled videos can't be downloaded
  (no cookies or passwords are used).
- The full VOD is downloaded first (720p by default), so long VODs take time
  and disk space.

> **Permissions note:** Only clip streams you own or have explicit creator
> permission to repost (e.g., official creator clipping programs).

### Instagram captions and hooks per clip

Each clip card also gets a ready-to-post Instagram caption, generated
locally (no API keys, no third-party service) from the clip's
transcript. Format: first line is only the clip's context/hook line,
then a blank line, then one long paragraph about the clip (setup, what
happens, payoff, streamer credited naturally), then a few hashtags.
No stream title, peak time, or chat-spike stats in the caption. A humanizer pass strips
stock AI phrasing and generic hype. Edit the caption in place, tap another
hook to swap it in, and copy it into Instagram. Hooks/caption/hashtags are
stored in `queue.json` (`hooks`, `caption`, `hashtags`, `post_caption`).
Inspired by the ig-reel/ig-caption/ig-human principles in
[postzen-dev/instagram-agent-skill](https://github.com/postzen-dev/instagram-agent-skill)
(MIT); templates here are original and nothing is posted automatically.

### Publishing from the UI is dry-run only

The web UI never posts to Instagram. Its publish button is a **dry run** that
shows the exact caption and file that would be posted. To actually publish,
review the clip, set up the Instagram Graph API as described below, and use
the CLI with `--live`.

## Tests

Tests covering platform detection, chat-only ranking, auto layout, retention
scoring, topic-context boundaries, karaoke caption timing, selection
fairness, and the web API lifecycle:

```powershell
python -m unittest discover -s tests
```

## Honest limits

- Local tool: binds to `127.0.0.1`, no login, jobs are in-memory.
  Not a hosted multi-user service.
- Retention scoring is heuristic (transcript/chat signals; loudness is not used),
  not an LLM judge; Whisper captions can mis-hear names and slang.
- Full VOD download first, so multi-hour streams take time and disk.
- Publishing from the UI is dry-run only (see below).

## Connecting the Official Instagram Graph API (Manual Account Setup)

1. Switch your Instagram account to **Business** or **Creator** and link it to a **Facebook Page**.
2. Create an app at [developers.facebook.com](https://developers.facebook.com/) and enable the **Instagram Graph API** (`instagram_basic`, `instagram_content_publish`, `pages_show_list`).
3. Generate a long-lived access token and copy your Instagram Business User ID.
4. Copy `.env.example` to `.env` and fill in:
   - `IG_USER_ID`
   - `IG_ACCESS_TOKEN`
   - `PUBLIC_BASE_URL` *(Meta's Reels API requires videos to be fetched from a publicly reachable HTTPS URL—e.g. Cloudflare R2 or S3.)*
5. Run with `--live` only after reviewing the clip in `clips/queue.json`.

> **Never commit `.env` or share your Instagram password or token in chat.**

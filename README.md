# Stream Clipper

**Turn long streams into watchable Instagram Reels — automatically.**

Paste a Twitch or YouTube VOD link. Stream Clipper reads the chat replay,
listens for volume spikes, transcribes the promising moments, and
retention-scores every candidate on what is actually said — then cuts
vertical 9:16 clips with topic-aware boundaries (never mid-sentence,
never trailing off-topic) in the reference split-screen style:
gameplay on the top half, streamer's face on the bottom half, panels
meeting directly at the centre seam (no brand bar), with word-by-word
yellow karaoke captions.

- **Signal priority:** 1) chat + volume spike together, 2) chat spike
  only, 3) volume spike only — with a retention quality bar that can
  veto every tier, so loud-but-empty moments never become clips.
- **Proven live:** clips produced by this pipeline are published on
  Instagram at [@streamclips183](https://www.instagram.com/streamclips183).
- **189 automated tests**, dark/minimal local web UI, no build step.

> Only clip streams you own or have explicit creator permission to
> repost (e.g. official creator clipping programs).

## How it works

```
VOD link (Twitch / YouTube / yt-dlp sites)
  -> chat replay fetch (Twitch GraphQL / YouTube live-chat) + audio analysis
  -> candidate pool: chat spikes, volume peaks, transcript story moments
  -> transcription of candidate windows only (platform captions or local Whisper)
  -> retention scoring 0-100 (hook, speech, story, chat, volume) + quality bar
  -> topic-context window refinement (setup -> payoff, off-topic trimmed)
  -> FFmpeg cut to 1080x1920 split-screen (gameplay over facecam),
     karaoke captions + coloured hook title burned in
  -> review queue with scores, reasons, hooks and ready-to-post captions
```


Detects hype moments in timestamped stream chat logs, retention-scores candidate moments, cuts variable-length (roughly 15-45s) vertical **9:16** (`1080×1920`) Instagram Reels with FFmpeg, builds a review queue (`clips/queue.json`), and publishes approved clips through the **official Instagram Graph API** (never raw passwords).

> **Permissions note:** Only clip streams you own or have explicit creator permission to repost (e.g., official creator clipping programs).

## Quick Start

1. **Paste a YouTube or Twitch VOD link directly** (downloads video + YouTube live chat replay, detects chat spikes — or falls back to audio-energy peaks when chat isn't available — and cuts **-10s to +10s** vertical `1080×1920` Reels):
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
   - `--mode split` (default): reference style -- gameplay panel on
     top (half the height), facecam panel directly below it (half),
     no brand bar or black strips. The facecam is cropped from
     its corner overlay in the source (bottom-left by default;
     `facecam` setting accepts other corners, an explicit fractional
     `x:y:w:h` crop, or `none` for a blurred-fill bottom panel when
     the source has no facecam).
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
other-platform VOD link and it returns vertical clips ranked by retention score, with signal
priority feeding that score:

1. **Chat + volume spike together** (chat explodes while someone shouts)
2. **Chat spike only**
3. **Volume spike only** (fills remaining clip slots; toggle "Volume must
   match chat" in settings to exclude these)

The UI shows platform detection, honest job stages, a chat + volume spike
timeline chart, and a review queue with 9:16 previews, tier/signal labels and
scores. It binds to `127.0.0.1` only — a local tool with no login, so don't
expose it to your network. You still need **FFmpeg** (with `ffprobe`, ideally
built with libass for subtitle burn-in) on your PATH.

<!-- Screenshot: add a Web UI screenshot here (docs/screenshot.png). -->

### Retention-first selection (v2)

Loud is not the same as watchable. The first live test cut the five
loudest moments of a two-hour stream and they were mostly contextless
shouting and production talk ("full cam", "full screen") — nothing to
hold an Instagram viewer's attention. Selection now works differently:

- **Candidate pool is wider than spikes**: chat spikes, volume peaks
  (top 4x the clip cap) and transcript-proposed story moments all enter
  the pool.
- **Every candidate is retention-scored 0-100** from what is actually
  said: semantic hook/interestingness (hook phrases, questions,
  surprise/conflict, laughter, money/numbers, named entities), speech
  density, story completeness (setup -> payoff, sentence boundaries),
  plus chat and volume as smaller signals. Tier priority
  (1 chat+volume > 2 chat > 3 volume) feeds the score, but the
  **quality bar vetoes every tier**.
- **Music-only / low-speech peaks are rejected** however loud they are,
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
  (chat / volume / speech / hook / story) and why it was picked.
  Rejected moments are listed with why they fell short and are not cut.
  If nothing passes the bar (default 45/100, adjustable in settings or
  `--retention-threshold`), the job says so honestly and cuts nothing
  rather than outputting weak clips.
- Scoring needs a transcript: platform captions when available, or
  optional local Whisper transcribing only candidate windows (so a
  multi-hour Twitch VOD is not transcribed end to end). With no transcript, clips are labelled
  "retention not verified" and ranked by chat/volume only — never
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
  display type (heavy black outline), horizontally centred just
  above the seam between the two panels -- on the gameplay, never
  over the creator's face -- for the first ~4 seconds.
  **Motion graphics** (off by default / subtle / bold): spike-score
  badge, progress bar and punch-in zoom remain available in settings.

### What it can and can't clip

| Source | Video | Chat replay | Detection |
|---|---|---|---|
| YouTube stream VOD | ✅ via yt-dlp | ✅ when the VOD has live-chat replay | Chat + volume tiers, else volume |
| Twitch VOD | ✅ via yt-dlp | ✅ built-in GraphQL chat fetch | Chat + volume tiers, else volume |
| Other sites yt-dlp supports (e.g. Kick, Vimeo, X, TikTok) | ⚠️ best-effort | ❌ | Volume peaks only, labelled as such |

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

189 tests covering platform detection, chat/volume fusion, retention
scoring, topic-context boundaries, karaoke caption timing, selection
fairness, and the web API lifecycle:

```powershell
python -m unittest discover -s tests
```

## Honest limits

- Local tool: binds to `127.0.0.1`, no login, jobs are in-memory.
  Not a hosted multi-user service.
- Retention scoring is heuristic (transcript/chat/volume signals),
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

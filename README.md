# Stream Clipper — Chat-Spike Reel Cutter & Instagram Graph API Publisher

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
   python -m src.main clip --video path\to\vod.mp4 --chat path\to\chat.json --mode blur
   ```
   - `--mode blur` (default): blurred vertical background + sharp centered 16:9 stream frame.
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

<!-- Screenshot: run the demo in the Web UI and add a screenshot here. -->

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
- **Hook-first editing**: clips start at the setup sentence before the
  peak and end at the payoff/sentence end, roughly 15-45s, with leading
  and trailing dead air trimmed. The first ~2 seconds show a truthful
  on-screen hook quote from the transcript; captions are large,
  word-by-word, and inside the Instagram safe zone.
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

- **Subtitles** are burned into each clip, timed to speech, with word-by-word
  highlighting, plus `.srt`/`.vtt` sidecars per clip. `Auto` uses platform
  caption tracks downloaded with the VOD when available. `Whisper` transcribes
  locally with the optional [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  (`pip install faster-whisper`; first use downloads a model — tiny ≈75 MB,
  base ≈145 MB, small ≈465 MB). If neither is available the clip is labelled
  "No captions available" instead of faking subtitles. Transcription accuracy
  varies with language, slang, shouting and game audio — treat captions as a
  reviewable draft. English works best.
- **Motion graphics** (off / subtle / bold): hook card at clip start,
  spike-score badge at the peak, progress bar, and a gentle punch-in zoom on
  the spike moment. Implemented with FFmpeg/ASS filters, no extra assets.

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

Each clip card also gets a ready-to-post Instagram caption with 2-3 ranked
hook options, generated locally (no API keys, no third-party service) from
the clip's transcript/chat, tier/signals, spike size, timestamp and source
title/streamer when yt-dlp metadata is available. A humanizer pass strips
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

```powershell
python -m unittest discover -s tests
```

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

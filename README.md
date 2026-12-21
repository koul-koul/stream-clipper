# Stream Clipper — Chat-Spike Reel Cutter & Instagram Graph API Publisher

Detects hype moments in timestamped stream chat logs, cuts **-10s to +10s** vertical **9:16** (`1080×1920`) Instagram Reels with FFmpeg, builds a review queue (`clips/queue.json`), and publishes approved clips through the **official Instagram Graph API** (never raw passwords).

> **Permissions note:** Only clip streams you own or have explicit creator permission to repost (e.g., official creator clipping programs).

## Quick Start

1. **Paste a YouTube or Twitch VOD link directly** (downloads video + YouTube live chat replay, detects chat spikes — or falls back to audio-energy peaks when chat isn't available — and cuts **-10s to +10s** vertical `1080×1920` Reels):
   ```powershell
   pip install -r requirements.txt
   python -m src.main url "https://www.youtube.com/watch?v=YOUR_VOD_ID"
   ```
   *(For Twitch VOD chat replay, optionally install `pip install chat-downloader`.)*

2. Run the built-in end-to-end demo (uses Python stdlib + FFmpeg—no extra installs needed):
   ```powershell
   python -m src.main demo
   ```
2. Clip your own VOD + chat log (JSON, TwitchDownloader chat export, or CSV `time,user,message`):
   ```powershell
   python -m src.main clip --video path\to\vod.mp4 --chat path\to\chat.json --mode blur
   ```
   - `--mode blur` (default): blurred vertical background + sharp centered 16:9 stream frame.
   - `--mode crop`: center-cropped 9:16 vertical frame.
3. Install optional API publishing dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Test publishing safely (dry-run by default):
   ```powershell
   python -m src.main publish --queue demo_output\clips\queue.json --clip <clip-id>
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

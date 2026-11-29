# 🦆 Duck Bleeper

Upload hunting videos, get a transcript with likely swear words flagged, review and
adjust them, then download a copy with those words bleeped or muted. The video
itself isn't re-encoded, so the clean copy has no quality loss.

Speech-to-text is [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
running inside the app (no outside API). Audio editing is ffmpeg.

## Deploy on Railway

1. **New Project → Deploy from GitHub repo** and pick this repo. Railway builds the `Dockerfile`.
2. In the service, add a **Volume** with mount path **`/data`**. Videos, transcripts, clean
   copies and the downloaded speech model live there and survive redeploys.
3. Under **Variables**, add `APP_PASSWORD` = the password you want to use to log in.
4. Under **Settings → Networking**, click **Generate Domain**.
5. Open the URL, log in, upload videos.

Optional variables:

| Variable | What it does |
|---|---|
| `SECRET_KEY` | Signs the login cookie. Defaults to a value derived from the password; changing the password logs everyone out. |
| `WHISPER_THREADS` | CPU threads for transcription (default: library default). |
| `YT_PROXY` | Proxy for YouTube requests, e.g. `http://user:pass@host:port`. Only needed if YouTube blocks the server. |
| `YT_COOKIES` | Contents of a YouTube `cookies.txt` export, for audio downloads YouTube won't allow anonymously. |

The first transcription downloads the speech model (~250 MB for "small", ~750 MB for "medium")
to the volume, so it takes an extra minute or two once.

## Run on your Mac instead

```bash
bash start.command
```

It opens http://127.0.0.1:5055 with no password, using the `videos/` and `output/` folders
next to the app.

## Using it

- **Upload**: on an iPhone, pick the video from **Files** for full quality. Choosing from
  Photos may upload a compressed copy.
- **Review**: red words get censored. Click a word to mark or unmark it, double-click to hear it.
  Dotted-underlined words are ones the model wasn't sure about. Press **M** to mark a spot by hand.
- **Preview censoring** bleeps or mutes live during playback so you can check the timing.
- **Render clean copy**, then **Download**.
- Edit `words.txt` to change what's auto-flagged. On Railway you can also put a `words.txt`
  at `/data/words.txt` to override the one in the repo.

## YouTube transcripts

Open **YouTube transcripts** from the top of the home page (or go to `/youtube`).

- Paste one or more links (one per line). Playlist links add every video in the playlist.
- Each video uses YouTube's own captions when there are any (seconds). If there are none, the
  app downloads the audio and transcribes it with Whisper (slower, roughly a third of the video's
  length with the small model).
- Download a transcript as **.md** (title, channel, link, timestamped paragraphs) or **.txt**, or
  select several and download them as **one combined Markdown file**, handy for giving to Claude.
- YouTube sometimes blocks requests from cloud servers. If a video fails with a "blocking requests"
  message, set `YT_PROXY` to a residential proxy and click **Retry**.

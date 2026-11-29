DUCK BLEEPER
============
Transcribes your hunting videos, flags likely swear words, lets you review them,
and saves a copy with those words bleeped or muted. Everything runs on your Mac;
nothing is uploaded.

FIRST TIME
1. Put this duck-bleeper folder somewhere permanent (e.g. Documents).
2. Copy your .mov files into  duck-bleeper/videos
3. Open Terminal and run:   bash ~/Documents/duck-bleeper/start.command
   (use wherever you put the folder; you can also drag start.command onto the
   Terminal window to fill in the path).
   The first run installs its parts and downloads the speech model (a few hundred
   MB), so it takes a few minutes. After that it starts in seconds.
4. Your browser opens to http://127.0.0.1:5055  (Safari plays iPhone video best).

USING IT
- Click "Transcribe" (or "Transcribe all new"). A 5-minute clip takes about
  2-5 minutes with the "small" model on a MacBook Air.
- Click "Review". Words in red will be censored. Click any word to mark or unmark
  it; double-click to hear it. Dotted-underlined words are ones Whisper wasn't
  sure about, so check those.
- Missed one? Pause near it and press M, then nudge the start and end times in
  the list on the right.
- With "Preview censoring" on, playback mutes or bleeps live so you can check
  the timing before saving.
- Choose Bleep or Mute, then click "Render clean copy". It's saved to
  duck-bleeper/output/<name>_clean.mov. The video isn't re-encoded, so there's
  no quality loss. Your originals are never changed.

TIPS
- Edit words.txt to change what gets auto-flagged (instructions inside).
- If wind or gunshots make the transcript rough, re-transcribe with "medium".
- To quit, close the Terminal window (or press Ctrl+C in it).

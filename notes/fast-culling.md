# Fast culling: what the fork's old feature did, and what is rebuilt

The fork's "Fast culling" commit (32d4e0c7, on branch `local-pre-2026-11-27`) was
dropped in the 2026-11-27 rebase: it rewrote upstream's `CullingView.tsx`, which
upstream keeps changing, and depended on the dropped face-aware Auto (YuNet face
detector). This is its spec.

**Rebuilt (2026-11-29):** the Cull view, as its own library view beside upstream's
compare view (`library/cull_view.rs`, `FastCullView.tsx`, display mode `fastCull`).
**Not rebuilt:** scenes and bursts, the face window, Reject closed eyes.

**Goal:** cull a 1,000-photo RAW+JPEG shoot in passes, using upstream's stars,
pick/reject flags and rating filter, at about 0.1 s per photo step.

## Features

### Cull view
- Shows each photo's **camera JPEG** at full size (the JPEG with the RAW's name next
  to it). A RAW without a JPEG shows its embedded preview; that is smaller than the
  sensor, so 100% shows the preview's pixels. Non-RAW files show themselves.
- Pictures go straight to the GPU display (the direct display), not through the
  edit pipeline. The previous and next photo (1 behind, 1 ahead) are decoded and
  uploaded ahead, so stepping only switches which texture is drawn: ~0.1 s.
  Everything else is freed; closing the view gives the display back to the editor.
- RGBA conversion runs on all cores (`to_rgba8` takes ~50 ms per 24 MP on one).
- Keys: 1-5 rate, Shift+P picks, X rejects; each moves on to the next photo.
  Z or a click zooms to 100% (1 image pixel per device pixel); drag pans.
- The folder's photos run down a strip on the right, the shown one kept in the
  middle. Fullscreen (F) leaves only the photo and the strip: no library header,
  hints or bottom bar. Esc leaves fullscreen, then the view.

### Scenes and bursts (library grid and filmstrip, date order)
- A pause longer than **5 minutes** between capture times starts a new scene; the
  scene header shows its number, start and count, plus the date when the day changes.
- Shots at most **1 s** apart form a burst, underlined (many cameras record whole
  seconds only).
- A RAW and its JPEG count as one shot. Capture time is DateTimeOriginal in camera
  time, read as `YYYY-MM-DD HH:MM:SS` (backend's RAW format) or `YYYY:MM:DD HH:MM:SS`
  (EXIF in JPEGs). Photos without one belong to neither.

### Face window
- A second window that follows the Cull view: a close-up of the shown photo's
  **biggest face** (crop 1.7 face heights tall, top of the hair to the neck, longest
  side at most 1600 px, sent as a JPEG data URL), the photo's rating, and "Eyes closed".

### Reject closed eyes
- One button rejects the photos that are neither flagged nor rated, whose eyes are
  closed, when another shot within **10 s** has the eyes open and isn't rejected.
  Closed eyes with nothing better around are left alone (they may be the pose).
  Undo unflags what is still rejected.
- Eye state: face box from the face detector, squared and grown 1.5x, turned so the
  eyes are level, area-filtered to 256 px, then MediaPipe Face Mesh V2 (478 points;
  Apache-2.0; ONNX conversion from huggingface.co/fernandotonon/QtMeshEditor-facemesh-onnx,
  4.9 MB). Face presence below 0.5 means no face. Each eye's openness is its eye
  aspect ratio (lid-to-lid over corner-to-corner; Soukupová and Čech 2016).
  Both eyes ≤ 0.10: closed; both ≥ 0.20: open; otherwise unclear.
- Measured on 814 faces of one shoot: blinks and downcast eyes 0.02-0.10, open eyes
  mostly above 0.2. A still photo can't tell closed eyes from eyes looking down, so a
  downcast pose next to open-eyed frames gets rejected too.
- The check decodes 4 photos at a time (~70 MB each, ~0.6 GB peak), ~70 ms per photo,
  reporting progress; it fails loudly if the face mesh can't run rather than finding
  no eyes anywhere.

## For the rebuild
- Upstream now ships its own face landmark model (`mediapipe_face_landmarks.onnx`,
  downloaded by its model manager, used by face masks in `masks/face.rs`) and face
  detection; check whether they give boxes and the eyelid points cheaply before
  embedding a model again.
- Upstream's culling (`library/culling.rs`, the auto-cull modal) is analysis-based:
  blur threshold, similar-photo groups by perceptual hash, a quality score. It has no
  scenes, bursts, eye check, face window or fast stepping.

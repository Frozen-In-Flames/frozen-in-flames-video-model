# Design: Frozen In Flames Offline Video Model App

Date: December 6, 2026. Phase one design of record.

## Purpose

A video generation app that runs fully offline, fine-tuned on the owner's
own video data, in which the owner is the scanned-in character. No external
API is called at runtime, no data leaves the machine, and the resulting
model is owned outright by the person whose data trained it.

Phase one proves the pipeline end to end at small scale on the video
already in hand (the in-workspace corpus: 37 unique clips, about 0.52 GB).
The full training corpus, the owner's Sora export from OpenAI and his
Google Takeout of YouTube Create videos, arrives in phase two and drops
into the same data prep with no rework: prep consumes a manifest, and a
phase two manifest for the exports is the only new input.

## The hardware reality that decides the model question

The build environment is CPU-only: 4 shared vCPUs, about 8 GB of RAM with
under 1 GB free while other work runs, no GPU. Any candidate approach has
to train and generate inside that envelope, because a claim that cannot be
exercised here cannot be proven here.

## Options compared

### Option 1: LoRA fine-tune of CogVideoX-2B (open weights text-to-video)

Published figures from the model's own documentation: LoRA fine-tuning
needs 47 GB of VRAM at batch size 1 (61 GB at batch size 2); inference
floors at about 3.6 GB of VRAM with INT8 quantization and CPU offload on a
GPU, a path its documentation says is tested only on NVIDIA A100 and H100
hardware. The fp16 weights alone are about 6 GB and the T5 text encoder
adds several GB more, which exceeds the free RAM on this machine before a
single activation is stored. CPU-only inference is not a supported or
tested configuration. Verdict: infeasible in this environment. It remains
a phase two candidate on Azure GPU capacity.

### Option 2: LoRA fine-tune of Wan2.1-T2V-1.3B (open weights text-to-video)

The smallest current open text-to-video model. Its own README puts
inference at 8.19 GB of VRAM minimum on a GPU; a full resident load is
about 11 to 12 GB because the UMT5-XXL text encoder is roughly 11 GB at
fp16 by itself. Fine-tuning is a GPU task in every published guide.
Verdict: infeasible in this environment for the same reasons as Option 1,
and also a phase two candidate on Azure GPU capacity.

### Option 3: LTX-Video (open weights text-to-video)

Published local guidance puts LTX-Video at 32 GB or more of GPU memory.
Verdict: infeasible here by a wide margin.

### Option 4 (chosen): frame-level generative model plus latent temporal assembly

Train a small convolutional variational autoencoder (about 1.6 million
parameters, written for this project, no pretrained weights) on frames
extracted from the owner's clips. Generation traverses the learned latent
space over time: interpolation between two encoded real frames, or a
smoothed random walk from one encoded seed frame. Each latent step decodes
to a frame, and ffmpeg assembles the frames into an MP4.

Why this is the right phase one choice:

- It trains on CPU in minutes and generates in seconds, inside the actual
  hardware envelope, so every claim made for phase one can be exercised
  and measured here.
- It has the cleanest ownership story possible: the architecture is
  project code and every weight is learned from the owner's data only.
  There is no third-party pretrained model inside the artifact at all.
- The pipeline around it (manifest ingest, dedupe, normalization, dataset
  index, training entry point, offline generation, per-character layout)
  is identical to what a phase two diffusion backbone needs, so phase two
  swaps the backbone, not the app.
- Its limits are honest and stated in the README: frames are 64 by 64,
  motion comes from latent traversal rather than learned temporal
  dynamics, and text input is keyword seeded retrieval, not text
  conditioned generation.

## Multi-character architecture (design amendment, December 6, 2026)

Claim, as stated by Aries: the app is not limited to his character. Other
people will be able to enroll their own characters, built from their own
scans and videos, authenticated by their own passkey, which also keys
their character data, and generate with their own characters.

Method, as implemented in phase one architecture:

- Per-character isolation. Each enrolled character owns a separate tree:
  characters/<character-id>/data, checkpoints, and outputs. Data prep,
  training sets, and trained models are per character. No code path reads
  across characters.
- Per-character keying. Enrollment generates a key unique to the
  character. The registry stores only a SHA-256 fingerprint of the key;
  the key itself lives in a permission-restricted key file (mode 0600).
  In production the owner's passkey is the authenticator that unwraps
  this key; see the UNPROVEN label below.
- Consent. Each character record carries consent flags. Training on the
  character's own data defaults on at enrollment; shared training across
  characters defaults off and no shared training happens without the
  character owner's consent.
- Revocable enrollment with removable data. Revoking a character seals
  it: training and generation refuse to run for it. Purging a character
  deletes its data, checkpoints, outputs, and key entirely.
- Tenant one. Aries's character, Frozen In Flames, is the first enrolled
  character and the phase one demonstration. Phase one trains and
  generates for tenant one only.

Status of this claim: the isolation, keying, consent, revocation, and
purge mechanics are built and covered by tests (tests/test_characters.py).
The enrollment layer itself, passkey authentication (WebAuthn) at
enrollment and at generation time, plus key unwrap from the passkey, is
UNPROVEN: it is designed here and not built in phase one. Phase one
stands in a local key file with the same registry interface. Any future
user-facing enrollment flow is phase two work.

## Data flow

1. Ingest: corpus manifest (Markdown) to per-character dataset. Group A
   personal clips are parsed, deduplicated (MD5 for exact copies,
   perceptual frame hashing for re-encoded copies), normalized with
   ffmpeg to 8 fps square clips at 128 by 128, and frames are extracted
   at 64 by 64 with a per-clip cap.
2. Train: frames from the character's kept clips train the frame VAE.
   The validation split is by clip, so reported reconstruction quality is
   measured on footage the model never trained on, against an untrained
   baseline with the same seed.
3. Generate: offline CLI. Interpolate or walk in latent space, decode,
   upscale to 256 by 256, assemble MP4 with ffmpeg. Keyword prompts pick
   a seed frame from the dataset index by tag and name match.

## Phase two, when the exports land

- New manifests for the Sora export and the Google Takeout; same prep.
- Full-corpus training run at larger frame size and latent dimension.
- Backbone evaluation on Azure GPU capacity: Wan2.1-T2V-1.3B LoRA is the
  leading candidate for true text conditioned generation, behind the same
  app shell and the same per-character isolation.
- Passkey enrollment layer (WebAuthn) replacing the local key file
  stand-in.

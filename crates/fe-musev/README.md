# fe-musev: Muse Glimmer 1.5 vision on Ferrite

The image path of Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`): the perception encoder (ViT-G/14,
50 layers, width 1536, 16 heads of 96), the vision adapter and the vision projection, all on one GPU (sm_120a), with
the image preprocessing in Rust. Kernels: `kernels/k-musev`.

## API

```rust
let vm = fe_musev::VisionModel::load(model_dir)?;       // after the CUDA context exists; weights go to that device
let p = vm.prepare(&image_bytes)?;                      // CPU: decode, resize, layouts
let run: Vec<u32> = p.prompt_tokens();                  // <|image_start|>, n x <|patch|>, <|image_end|>
vm.encode(&stream, &p, out)?;                           // GPU: p.n_tokens() rows x 6656 bf16 at `out` (stride 6656)
vm.vram_bytes();                                        // weights + scratch
let pre = vm.preprocessor();                            // CPU only (Send + Copy): prepare / prepare_animation on any thread
```

- The chat template writes one `<|patch|>` (200092) per image part; the HF processor replaces it with
  `<|image_start|>` (200080), `n_tokens` x `<|patch|>`, `<|image_end|>` (200081). `prompt_tokens()` is that run.
  The embedding rows replace the `<|patch|>` rows in order; `<|image_start|>` / `<|image_end|>` are ordinary text
  embeddings. Position ids are plain 1-D (no M-RoPE): image rows take consecutive positions like text.
- The rows are already the text model's input embeddings: projection, then the weightless RMSNorm
  (`perception_emb_norm`, eps = text rms_norm_eps). They are not scaled again.
- `encode` is stream-ordered and holds an internal scratch lock for the call; scratch is sized at load for
  `MUSEV_MAX_PATCHES` patches (default 16384 = the processor's 4096-token cap). A smaller value caps the image size
  (the resize uses `MUSEV_MAX_PATCHES / 4` as its token cap).
- `encode_dump` is `encode` with a hook at ln_pre, layers 0, 3, 49 and the tower output (for the oracle check).

## Video

```rust
let (frames, times) = fe_musev::pre::decode_animation(&bytes)?;   // animated GIF / WebP (a still image: one frame)
let idx = fe_musev::pre::sample_video(frames.len(), avg_fps, fe_musev::VIDEO_FPS, fe_musev::VIDEO_MAX_FRAMES);
let p = vm.prepare_video(&sampled_frames, &sampled_times)?;      // or frames from any other decoder
for part in p.prompt_parts() { /* Tokens(ids) as they are, Text(s) through the tokenizer, no special tokens */ }
vm.encode(&stream, &p, out)?;                                    // p.n_tokens() rows, they replace the <|video|> rows
```

As vLLM PR 75696 does it (the HF video processor alone has no compression ratio):
- frames sampled at 2 fps (`_sample_video_indices`: at most 600, an even count, `linspace(0, total - 1, n).long()`),
  an odd count repeats the last frame;
- every frame resized with Pillow LANCZOS (`pre::resize_pil`, bit-identical to Pillow) to
  `smart_resize(h, w, 56, 256)`: 56 = patch 14 x merge 2 x pool 2, at most 256 tokens a group;
- frames 2g and 2g + 1 form temporal group g (patch vector `t*588 + c*196 + y*14 + x`); each group is encoded on its
  own (its own position taps, RoPE rows / columns, windows and full attention); after ln_post the 2 x 2 patch blocks
  are averaged (`video_compression_ratio` 4), then the pixel shuffle;
- the prompt run that replaces the template's one `<|video|>`: `<|vid_start|>` (200082), then per group
  `Time: {t:.1f}s` (t = the group's first frame index / source fps), tokens_per_group x `<|video|>` (200091),
  `<|vid_frame_separator|>` (200087) between groups and `<|vid_end|>` (200083) after the last.
  `prompt_parts()` returns it; the timestamp text is left to the caller's tokenizer.
- Long videos run in chunks of whole groups that fit `MUSEV_MAX_PATCHES` (vLLM chunks at 16384 patches too).

MP4 / WebM need a video decoder this crate does not carry; a server can decode them elsewhere and pass the frames to
`prepare_video`.

## Preprocessing (matches the HF `MuseGlimmerImageProcessor`)

1. Decode PNG / JPEG / WebP / GIF (first frame); transparency is composited onto white (`convert_to_rgb`).
2. `smart_resize(h, w, 28, 4096)`: the integer grid of 28-pixel units closest in aspect ratio under 4096 units,
   candidates visited in CPython's set order (square images tie between floor and ceil; the reference keeps the
   first in that order).
3. LANCZOS resize with antialias as torchvision does it on a CPU uint8 tensor: torch's uint8 antialias kernel
   (Pillow's taps, int16 weights with the largest precision that fits, horizontal pass first, 8-bit intermediate).
   Bit-identical to the reference on PNG inputs.
4. `(x - 127.5) / 127.5`, 14 x 14 patches, each repeated over the temporal patch of 2 (vector `t*588 + c*196 + y*14 + x`).

JPEG: the decoder (zune-jpeg) differs from Pillow's libjpeg-turbo by up to 3 levels in about 0.6% of values (IDCT
rounding); everything after decoding is identical.

## Encoder (vLLM PR 75696 head 6194ca62, `MuseGlimmerVisionEncoder`)

patch embedding (bf16, the pixels split exactly into a bf16 hi and lo half so the product is f32-accurate) + the
bilinear position-table taps (`use_ij_pos_encoding`, zero padding) -> ln_pre -> 50 layers (pre-LN attention + GELU
MLP; `layer_types`: window layers attend inside 32 x 32 patch windows, full layers over the whole image) -> ln_post
-> 2 x 2 pixel shuffle (channel `d * 4 + k`) -> adapter `gelu(fc2(gelu(fc1 x)))` -> projection -> RMSNorm.
2-D RoPE: neox halves over the whole head, dims 0..24 of each half rotate by column + 1, 24..48 by row + 1,
theta 10000.

Numerics: weights exactly as shipped (MXFP8 and NVFP4 tiles are dequantized exactly to bf16 in shared memory; the
NVFP4 global scale multiplies the f32 accumulator), bf16 tensor-core products with f32 accumulation, f32 residual
stream and norms, bf16 activations between kernels, the projection output in f32 before the final norm.

## Check

`musev-check MODEL_DIR IMAGE OUT [--dump]` writes the embeddings, pixel values and stage dumps; the oracle
(`ref_vision.py` beside the model's reference implementation, not part of this repository; CPU f32 with dequantized weights) and `compare.py` give per-token cosine and
relative error per stage.

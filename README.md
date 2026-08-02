# Pixel Peppa

`pixel_peppa` rearranges a processed face photograph into a procedural,
right-facing Peppa-style side profile. The strict path uses an exact
one-to-one source-index permutation: after crop and resize, no strict-output
RGB value is recolored, generated, duplicated, or removed.

The target is constructed from semantic masks rather than a front-facing oval:
sky, ground, head, protruding snout, two ears, triangular dress, arm, legs,
shoes, eyes/pupils, nostrils, smile, cheek, outlines, thick rectangular
glasses, and dark fringe/hair.

## Setup

Python 3.11+ is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python -m pixel_peppa \
  --input assets/source_face.webp \
  --output outputs/final_strict.png \
  --size 512 \
  --mode strict \
  --seed 42 \
  --device auto \
  --save-debug outputs/debug
```

`auto` currently resolves to the documented CPU/NumPy implementation; it does
not pretend to select a GPU. `--crop auto` deterministically uses a centered
square fallback, so it works with no landmark model or runtime network access.
Use `--crop x1,y1,x2,y2` for a normalized manual crop.

## What the algorithm actually does

1. It EXIF-orients, crops, and Lanczos-resizes the input. That resulting RGB
   array is the *processed source* under the strict contract.
2. It measures Lab, luminance, saturation, gradient, and source-relative
   warmth. These produce soft suitability rankings, not irreversible labels.
3. It creates a complete procedural semantic target partition. Its per-role
   pixel counts are the exact capacities for allocation.
4. It greedily reserves exact source pools in feature-priority order: dark
   pixels first for glasses/pupils/nostrils/mouth/outlines/hair/shoes, bright
   neutral pixels for eyes, warm midtones for face/limbs, then remaining colors
   for dress and background. This is an exact-capacity heuristic, not a global
   Hungarian or min-cost-flow optimum.
5. It orders each source role pool and its target positions by Morton/Z-order,
   pairs small equal-capacity coherence chunks, and lightness-sorts inside each
   chunk against a source-palette-derived target guide. That keeps coarse source
   neighborhoods together and avoids independent-pixel speckling.
6. It makes deterministic, energy-reducing swaps only within a semantic role.
   The implemented objective combines guide-Lab fit, within-role neighborhood
   continuity, and contrast at semantic boundaries. Same-role swaps are a hard
   constraint that preserves capacities and feature allocation.

A full 512² Hungarian assignment is intentionally not attempted. The code does
not use a KD-tree or claim global optimality.

## Strict verification

Every strict run calls `verify_permutation_details`, which packs each RGB
triple into a 24-bit integer and compares the sorted frequency multisets. The
saved `metrics.json` records validity, unique-color counts, missing occurrences,
and unexpected occurrences. The run aborts if strict verification fails.

The strict final-image path is only:

```python
output = processed_source.reshape(-1, 3)[target_to_source]
```

`target_to_source` is validated as a complete integer permutation before and
after refinement.

## Diagnostics and checkpoints

`--save-debug DIR` writes:

- `processed_source.png`
- `target_semantic_guide.png` (generated guide; never a strict output)
- `target_masks.png`
- `initial_assignment.png`
- `final_strict_candidate.png`, `final_output.png`, and `edge_comparison.png`
- `metrics.json` and `manifest.json`

Use `--checkpoint-every 5000` to persist valid assignment-only `.npz`
checkpoints. `--resume PATH` verifies both processed-source and target-mask
SHA-256 values before continuing swaps.

## Relaxed mode

`--mode relaxed` is deliberately separate: it writes the source-derived
semantic guide, which can contain generated shading colors and therefore is not
an RGB permutation. Its manifest and verification report identify it as
non-strict. It is useful only for inspecting target palette adaptation; use
`--mode strict` for the required deliverable.

## Tests

```bash
pytest -q
```

The integration test runs the supplied `assets/source_face.webp` at 128 pixels
when that handoff fixture exists. In this checkout the supplied asset was not
present, so the test clearly skips rather than substituting a different face.

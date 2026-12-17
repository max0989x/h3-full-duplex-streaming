# MiniMax H3 Causal Streaming Experiment

[简体中文](README.zh-CN.md)

A research prototype for changing the future of an in-progress audio-video generation using live text instructions. The experiment uses the [MiniMax H3 FL2VA backbone](https://github.com/MiniMax-AI/MiniMax-H3) and builds on [RAVEN's causal H3 implementation](https://github.com/mvp-ai-lab/RAVEN) and the [ComfyUI RAVEN streaming wrapper](https://github.com/YanzuoLu/ComfyUI-MiniMax-H3-RAVEN-Streaming). The original contribution is the online control and commit protocol around the causal generator.

## Result at a glance

Recorded R2 used 1344×768 output, four denoising steps and 17-frame causal blocks.

| Probe | Committed blocks | Applied text versions | Published history check |
|---|---:|---|---|
| Three preset action updates | 12 | 1 to 3 | Pass |
| Online text outside the action bank | 12 | 0 to 1 | Pass |

The [historical runner](research/h3_duplex_v1.py) is an auditable source snapshot adapted to take its runtime root from the environment. It expects the separately installed model stack and the original lab's cache adapter and prepared conditioning fixtures. The archived GPU result cannot be reproduced end to end from this checkout alone. The public release includes a portable prompt writer, the exact upstream RAVEN revision, and a runnable audit over a sanitized trace from the recorded experiments.

## What changed from upstream

- Accept versioned text events while generation is running. New instructions can replace the text condition of a block that has yet to be committed, with latest-version selection and a bounded restart count.
- Separate the currently generated block from committed media. Track hashes of the published prefix and audit that a later instruction leaves it unchanged.
- Retain a bounded history and identity/scene anchor while decoding committed audio-video blocks into incremental fMP4 output.
- Compare preset action transitions with text received outside the action bank. The action-bank probe also tested switching from a transition prompt to a completed-state prompt after the first affected block.

## Quick start

```bash
python tools/audit_trace.py evidence/r2-summary.json
python research/h3_duplex_v1.py --help
python tools/send_prompt.py --help
```

With a compatible runner already waiting on its JSONL input, send one versioned event (use one writer per run).

```bash
python tools/send_prompt.py /path/to/run/raw-events.jsonl --version 1 --event-id lower-hand "Lower your right hand."
```

See [runtime and evidence details](docs/experiment.md) for upstreams, fixture requirements, and the validation boundary.

## Known boundaries

The R2 clips showed identity and illumination drift, duplicated objects, and failures on compound instructions. The next proposed quality baseline uses a rolling full-window FL2VA candidate and commits a prefix before advancing the window.

## License

Project-authored code and documentation are released under [Apache-2.0](LICENSE). RAVEN, the streaming wrapper, MiniMax H3, and LoRA checkpoints have their own terms. Obtain them from their upstream publishers. This repository includes no model weights or copies of the external runtime.

# Generate a video with the original HunyuanVideo 13B sampler

The `zcache-hunyuanvideo` 0.2.0 CLI generated a 65-frame H.264 video at 640 × 480 and 24 fps on one NVIDIA A100-SXM4 80 GB. The run used the linear fusion policy, CPU offload, 8 host CPU cores and 96 GiB of host memory. The package's original README and dry-run status predate this GPU test. Run the commands below from the **HunyuanVideo project directory** containing `pyproject.toml`.

## Install from source

Use Linux x86_64, CPython 3.10.20, an NVIDIA driver supporting CUDA 12.4, and a C compiler with Python development headers for Triton. Install uv, GNU coreutils and FFmpeg with ffprobe. The command below builds and installs the project from the current directory. The [runtime requirements](requirements.txt) pin PyTorch 2.4.0+cu124, Triton 3.0.0, and the FlashAttention 2.6.3 binary for CPython 3.10 and PyTorch 2.4.

```bash
uv venv --python 3.10.20 .venv
uv pip install --python .venv/bin/python -r experiments/gpu-smoke/requirements.txt .
uv pip check --python .venv/bin/python
```

In the initial GPU attempt, Triton failed to import `setuptools` when TorchInductor selected its backend. The pinned environment includes `setuptools==75.8.2`. Check compilation on the GPU before loading the model.

```bash
.venv/bin/python - <<'PY'
import torch
import triton

x = torch.arange(16, device="cuda", dtype=torch.float32)
compiled = torch.compile(lambda t: t + 1, backend="inductor", fullgraph=True)
assert torch.equal(compiled(x), x + 1)
print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
PY
```

## Prepare the checkpoints

Download the native transformer and VAE, the LLaVA input to the packaged Llama encoder conversion, and the CLIP-L/14 text encoder. The selected upstream files occupy about 45 GB, with additional space needed for the converted encoder. See the [checkpoint layout](../../README.md#native-checkpoint-layout) and [third-party notices](../../THIRD_PARTY_NOTICES.md).

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

root = "models/prepared-checkpoints"
snapshot_download(
    "tencent/HunyuanVideo", revision="6204ad6aea1a77ff5aba337c88278bb9500eb37d",
    local_dir=root, allow_patterns=[
        "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt",
        "hunyuan-video-t2v-720p/vae/config.json", "hunyuan-video-t2v-720p/vae/pytorch_model.pt",
    ],
)
snapshot_download(
    "xtuner/llava-llama-3-8b-v1_1-transformers", revision="b20fb3040caaf5d0b3751c0d86a94efdf5bb007d",
    local_dir="models/xtuner", allow_patterns=[
        "model-*-of-00004.safetensors", "model.safetensors.index.json", "config.json",
        "generation_config.json", "preprocessor_config.json", "tokenizer.json",
        "special_tokens_map.json", "tokenizer_config.json",
    ],
)
snapshot_download(
    "openai/clip-vit-large-patch14", revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
    local_dir=f"{root}/text_encoder_2", allow_patterns=[
        "model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
    ],
)
PY
.venv/bin/python -m hyvideo.utils.preprocess_text_encoder_tokenizer_utils \
  --input_dir models/xtuner --output_dir models/prepared-checkpoints/text_encoder
```

The conversion loads LLaVA on CUDA device 0 and saves the language model and tokenizer. The sample command then reads all four model components from the local checkpoint tree.

## Generate and verify

Use a new output directory for each run. At this resolution the fully GPU-resident attempt exhausted 80 GB on the third full transformer call. The successful run used the public `--cpu-offload` option with the following settings.

```bash
.venv/bin/zcache-hunyuanvideo sample \
  --method legacy-zcache --fusion-weight linear --cpu-offload \
  --model-root models/prepared-checkpoints \
  --prompt 'A cat walks on the grass, realistic style.' \
  --seed 0 --steps 50 --warmup 3 --forecast-steps 6 --max-order 1 \
  --height 480 --width 640 --frames 65 --fps 24 \
  --output experiments/runs/linear-001
```

The reference run completed 86 transformer calls (10 full and 76 Taylor) and 86 scheduler calls. Its prediction trace contained 36 feature merges. Check the run receipts, checksums and decoded stream.

```bash
cd experiments/runs/linear-001
sha256sum -c SHA256SUMS
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json video.mp4
python3 - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("summary.json").read_text())
assert (summary["status"], summary["seed"], summary["fusion_weight"]) == ("complete", 0, "linear")
execution = json.loads(Path("execution.json").read_text())
counts = execution["counts"]
assert counts["transformer_completed"] == counts["scheduler_completed"] == counts["prediction_completed"] == 86
assert counts["transformer_full_completed"] == 10 and counts["transformer_taylor_completed"] == 76
assert sum(event["merge_features"] for event in execution["prediction_events"]) == 36
PY
```

The validated stream contained 65 distinct frames. Two FFmpeg builds independently decoded the same native YUV420p frame bytes. The reference MP4 SHA-256 was `d501e89ad6135c0930f3a7d30af6dfdca51aa131161901b27ccec66b067d3d35`.

# Clairvoyance-e4b: project, repository, and LoRA guide

## 1. The project 

Clairvoyance-e4b is a frozen fork of NVIDIA's `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`. The base model accepts text, images, and audio and produces text. Clairvoyance adds small, detachable task adapters for calibrated decisions and structured OCR, then packages the same base and adapters for PyTorch, GGUF, ONNX Runtime, and Apple MLX. ([Root README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/README.md), [root config](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/config.json))

The goal is to load one shared base model and attach only the task behavior needed for a request. With no adapter, the model should behave like the stock base. With `typed-decisions`, it can score structured options. With `ocr-bbox`, it can generate layout-aware OCR. The cards report that detaching an adapter, or setting its scale to `0.0`, restores bit-exact stock behavior in their tests. ([Typed-decisions overview](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/README.md), [OCR overview](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/ocr-bbox/README.md))

Attribution matters: NVIDIA and Google supplied the upstream base-model lineage, Naveen authored the Clairvoyance adapters and evaluation cards, and the DFlash drafter was trained upstream by NVIDIA and quantized/repackaged by Unsloth. DFlash is not another Naveen LoRA. 

## 2. The 30-second mental model

- **Base model:** the frozen, general-purpose model. It contains the language decoder, vision tower, audio tower, and embeddings.
- **LoRA adapter:** a small, removable update that teaches the base one specific behavior without changing the base weights.
- **Runtime folder:** the same base and adapter converted for a particular serving engine. These are not separately trained models.
- **Quantization:** a way to store weights with fewer bits, reducing file size and often memory use. It is independent of LoRA.
- **DFlash drafter:** a separate small model that proposes token blocks to accelerate decoding. It is not a task adapter.
- **Manifests and hashes:** documentation of where data and weights came from, how they were checked, and whether files changed.

## 3. How the pieces fit together

```mermaid
flowchart TD
  B["Frozen omnimodal base<br/>root BF16 weights"] --> R{"Attach a task LoRA?"}
  R -->|"No"| S["Stock model behavior"]
  R -->|"typed-decisions"| T["Calibrated option scores<br/>single-pass readout"]
  R -->|"ocr-bbox"| O["Structured OCR<br/>generated text + boxes"]
  B --> X["Runtime packaging"]
  S --> X
  T --> X
  O --> X
  X --> P["PyTorch + PEFT<br/>root + loras/"]
  X --> G["GGUF<br/>gguf/"]
  X --> N["ONNX<br/>onnx/"]
  X --> M["Apple MLX<br/>mlx/"]
  D["DFlash drafter<br/>separate, not a LoRA"] --> G
  MM["Multimodal projector<br/>vision + audio"] --> G
```

The canonical base and canonical adapters are converted into each runtime format. `mmproj` and DFlash are companions for GGUF serving, not additional task LoRAs. 

## 4. Simplified repository map

This is a conceptual map of the inspected repository, not every documentation asset or weight shard. Braces such as `{v2,v3}` are shorthand for alternative paths, not literal filenames.

```text
Clairvoyance-e4b/
├── README.md                       # Project overview plus upstream model card
├── MODEL-SOURCE.json               # Upstream repository and revision provenance
├── config.json                     # Language, vision, and audio architecture
├── generation_config.json          # Default generation settings
├── handler.py                      # Custom Transformers loading code
├── chat_template.jinja             # Converts messages into model input text
├── tokenizer.json
├── tokenizer_config.json
├── processor_config.json           # Text + image + audio preprocessing
├── model-00001-of-00001.safetensors
├── model-frozen-shared-kv.safetensors
├── model.safetensors.index.json
├── NOTICE
├── CITATION.cff
├── bias.md                         # Upstream model documentation
├── explainability.md
├── privacy.md
├── safety.md
│
├── loras/                          # Canonical PyTorch PEFT adapters
│   ├── typed-decisions/
│   │   ├── README.md
│   │   ├── v2/
│   │   │   ├── adapter_config.json
│   │   │   ├── adapter_model.safetensors
│   │   │   ├── clairvoyance_config.json
│   │   │   ├── datasources.json
│   │   │   ├── SHA256SUMS
│   │   │   └── README.md
│   │   └── v3/                     # Same file pattern as v2
│   └── ocr-bbox/
│       ├── README.md
│       └── v1/
│           ├── adapter_config.json
│           ├── adapter_model.safetensors
│           ├── datasources.json
│           ├── SHA256SUMS
│           └── README.md
│
├── gguf/                           # llama.cpp / alpaca.cpp packages
│   ├── README.md
│   ├── Clairvoyance-e4b-F16.gguf
│   ├── Clairvoyance-e4b-Q8_0.gguf
│   ├── Clairvoyance-e4b-UD-Q4_K_XL.gguf
│   ├── mmproj-Clairvoyance-e4b-{BF16,F16,Q8_0}.gguf
│   ├── dflash-Clairvoyance-e4b-Q8_0.gguf
│   └── loras/
│       ├── typed-decisions/{v2,v3}/
│       └── ocr-bbox/v1/
│
├── onnx/                           # ONNX Runtime packages
│   ├── embed_tokens_{fp16,q8}.onnx
│   ├── decoder_{fp16,fp16_lora,q8f16,q8f16_q8lora}.onnx
│   ├── vision_encoder_{fp16,q8}.onnx
│   ├── audio_encoder_{fp16,q8}.onnx
│   ├── *.onnx_data                 # External weight data for large graphs
│   └── loras/
│       ├── typed-decisions/{v2,v3}/
│       └── ocr-bbox/v1/
│
└── mlx/                            # Apple Silicon packages
    ├── f16/                        # Base weights, config, and tokenizer
    ├── 8bit/                       # Alternative quantized base package
    └── loras/
        ├── typed-decisions/{v2,v3}/
        └── ocr-bbox/v1/
```

**Important layout clarification:** when the root README says `root/`, it means the repository root `/`. There is no separate subdirectory literally named `root`. 


## 5. What each top-level part is for

| Part | What it contains | Why it exists | Canonical or derived |
|---|---|---|---|
| Repository root | BF16 base weights, tokenizer, processor, configs, custom handler | Defines and loads the frozen base model in PyTorch | **Canonical base** |
| `loras/` | FP32 PEFT adapters, adapter configs, data manifests, hashes, release cards | Stores the actual trainable task updates and their provenance | **Canonical adapters** |
| `gguf/` | Quantized base models, multimodal projectors, GGUF adapters, DFlash | Serves the model through `llama.cpp` or `alpaca.cpp` | Derived runtime package |
| `onnx/` | Embedding, decoder, vision, and audio graphs plus ONNX adapters | Serves through ONNX Runtime | Derived runtime package |
| `mlx/` | F16 and 8-bit base packages plus MLX adapters | Serves on Apple Silicon through MLX | Derived runtime package |
| `README.md`, `NOTICE`, `datasources.json`, `SHA256SUMS` | Documentation, attribution, data lineage, integrity hashes | Makes the release understandable, traceable, and checkable | Metadata, not model weights |

The runtime copies matter because different engines expect different file formats and tensor layouts. They do **not** represent additional training runs. ([Typed-decisions overview](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/README.md), [OCR overview](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/ocr-bbox/README.md))

## 6. LoRA

LoRA trains a small fraction of the parameters instead of retraining the whole model. The fraction depends on the rank, the modules selected, and the size of the base model.

For a weight matrix $W_0$, ordinary full fine-tuning could update every entry of $W_0$. LoRA instead freezes $W_0$ and learns a low-rank update:

$$
\Delta W = \frac{\alpha}{r} B A
$$

$$
h = W_0 x + \frac{\alpha}{r} B A x
$$

Here:

- $W_0$ is the frozen pretrained weight matrix.
- $A$ and $B$ are the small trainable matrices.
- $r$ is the **rank**, the bottleneck size of the low-rank update.
- $\alpha$ controls the scaling of the update. In these adapters, `alpha = r`, so `alpha / r = 1.0`.
- $x$ is the layer input and $h$ is the layer output.

For an illustrative $4096 \times 4096$ matrix, the full matrix has $16{,}777{,}216$ weights. A rank-8 LoRA update has $2 \times 4096 \times 8 = 65{,}536$ trainable weights, which is **0.390625% of that one matrix**. This example explains the mechanism; it is not a measurement of the whole E4B model.

In this project, the OCR card reports **34,881,536 trainable parameters, or 0.437% of the model**. Typed-decisions has exactly half as many trainable parameters, corresponding to approximately **0.2185%** against the same base. The typed percentage is derived from the OCR card's rounded percentage, not an independent parameter count. So your “about 1%” intuition is the right order of magnitude, but these adapters are smaller than that. ([OCR v1 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/ocr-bbox/v1/README.md), [typed v3 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/v3/README.md))

LoRA mainly reduces **training cost, adapter storage, and task-switching overhead**. The full base model still has to be loaded for inference. Quantization is the separate technique used here to reduce the base model's serving size.

## 7. Adjusted LoRA table

Each public release gets its own row. `v2` and `v3` are alternatives, not adapters whose parameter counts should be added together.

| Release | Main job | Rank `r` | `alpha` | Trainable parameters | Canonical FP32 adapter | Release-specific note |
|---|---|---:|---:|---:|---:|---|
| [typed-decisions v2](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/v2/README.md) | Calibrated choice, yes/no, and ordinal-score decisions | 8 | 8 | 17,440,768, about 0.219% derived | 66.60 MiB | Previous release. 85,506 verified pass rows; zero audio training rows |
| [typed-decisions v3](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/v3/README.md) | Adds hard traps, message triage, and difficulty/trust meta-triage | 8 | 8 | 17,440,768, about 0.219% derived | 66.60 MiB | Latest. 30,243 train and 2,886 validation rows; 40.5% new and 59.5% replay |
| [ocr-bbox v1](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/ocr-bbox/v1/README.md) | Layout-grounded OCR in Markdown, tables, HTML, or plaintext | 16 | 16 | 34,881,536, 0.437% reported | 133.14 MiB | Latest. 20,000 train and 400 validation rows; trained at 280 vision tokens, serving guidance recommends 1,120 |

Shared architecture across these releases:

- **258 module pairs, or 516 LoRA tensors**, across the 42-layer language decoder.
- Attention `q`, `k`, `v`, and `o` projections plus MLP `gate`, `up`, and `down` projections are targeted.
- The 18 KV-shared layers omit `k_proj` and `v_proj` from adapter targeting.
- Embeddings, per-layer embeddings, the vision tower, and the audio tower remain frozen.
- `lora_dropout = 0.05`, `bias = "none"`, and `use_rslora = false`.
- The exact canonical FP32 file sizes are **69,838,856 bytes** for typed v2/v3 and **139,602,808 bytes** for OCR v1. ([Typed v2 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/v2/README.md), [typed v3 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/v3/README.md), [OCR v1 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/ocr-bbox/v1/README.md))

OCR has twice the rank and exactly twice the trainable-parameter count of typed-decisions because both target the same 258 module pairs. Higher rank gives the update more capacity, but it does not automatically guarantee better quality.

Treat the task adapters as **alternatives** unless a runtime explicitly documents safe composition. Attaching typed-decisions and OCR simultaneously could make their updates interfere; the inspected cards do not establish that combination as supported.

## 8. Why the two adapters behave so differently

### Typed-decisions: classify by reading logits

A normal generative response produces tokens one after another. Typed-decisions instead uses a **single prefill pass** and reads the logits associated with 52 single-token option IDs, `A-Z` and `a-z`, with 32 options advised. The runtime can therefore score or select an option without generating a natural-language explanation. ([Typed-decisions overview](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed-decisions/README.md))

Its `clairvoyance_config.json` stores the option token IDs, prompt template, softcap value `30.0`, and calibrated temperatures. The v3 card reports text temperature `1.28`, vision `1.325`, and audio `0.475`. These files are part of the decision method, not random extra configuration. ([Typed v3 README](https://huggingface.co/sumergoconicio/Clairvoyance-e4b/blob/main/loras/typed
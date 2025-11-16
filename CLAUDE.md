# AI Edge Torch - Developer Overview

**Last Updated**: November 2024
**Current Version**: 0.6.0
**Status**: PyTorch Converter (Beta), Generative API (Alpha)

## Project Summary

**AI Edge Torch** is a Google open-source Python library that converts PyTorch models to TensorFlow Lite (.tflite) format for on-device inference on mobile and edge devices (Android, iOS, IoT). The project is built on top of PyTorch's native `torch.export()` mechanism and provides modern MLIR/StableHLO compilation infrastructure with specialized support for Large Language Models (LLMs) and transformer-based architectures.

### Core Mission
Enable developers to deploy PyTorch models—particularly LLMs—on edge devices with:
- Broad CPU support with initial GPU and NPU support
- Good ATen operator coverage via StableHLO lowering
- Mobile-optimized transformer abstractions
- Quantization strategies for efficient on-device inference

---

## Architecture & Codebase Organization

### Directory Structure Overview

```
ai-edge-torch/
├── ai_edge_torch/                    # Main package (3.5 MB, ~5,553 LOC)
│   ├── _convert/                     # PyTorch → TFLite conversion core (entry point)
│   ├── generative/                   # LLM-specific APIs and 15+ model examples
│   ├── odml_torch/                   # MLIR lowering & StableHLO compilation
│   ├── lowertools/                   # MLIR → TensorFlow → TFLite conversion
│   ├── quantize/                     # PT2E and dynamic quantization
│   ├── fx_infra/                     # PyTorch FX graph optimization passes
│   ├── debug/                        # Debugging tools (find culprits)
│   ├── examples/                     # Vision model examples
│   ├── model.py                      # TfLiteModel runtime wrapper
│   └── __init__.py                   # Public API exports
├── docs/                             # Documentation and notebooks
├── test/                             # End-to-end integration tests
└── ci/                               # GitHub Actions workflows
```

### Key Modules

#### 1. **Core Conversion Pipeline** (`_convert/`)
**Entry Point**: `ai_edge_torch.convert()` and `Converter` class

Handles the complete conversion pipeline:
1. **torch.export.export()** → ExportedProgram with FX graph
2. **FX Passes** → Graph optimization (dead code elimination, transpose optimization, canonicalization)
3. **Operation Decomposition** → Break complex ops into simpler ATen ops
4. **MLIR Lowering** → StableHLO dialect conversion
5. **TensorFlow Conversion** → SavedModel wrapper
6. **TFLite Compilation** → Final .tflite flatbuffer

**Key Classes**:
- `Converter`: Fluent API for multi-signature conversion
- `Signature`: Named input/output specification
- `TfLiteModel`: Runtime wrapper for inference

#### 2. **Generative API** (`generative/`)
**Status**: Alpha (early preview), CPU-only currently

Provides mobile-optimized transformer building blocks:

**Layers** (`generative/layers/`):
- `attention.py` - Multi-head attention with KV cache
- `feed_forward.py` - Gated and sequential FFN variants
- `rotary_position_embedding.py` - RoPE (rotary embeddings)
- `kv_cache.py` - Efficient KV cache management
- `normalization.py` - RMS Norm, Layer Norm, Group Norm
- `einsum.py` - Einsum operations for custom architectures

**Model Examples** (`generative/examples/`):
- Gemma (v2, 3, 3N)
- TinyLlama, LLaMA, LLaMA 2/3.2
- Phi (1, 1.5, 2, 3, 3.5)
- Qwen (0.6B/1.7B/4B/7B variants, Qwen-VL)
- SmoLLM, DeepSeek, OpenELM, Hammer
- PaliGemma, Moonshine, Stable Diffusion

Each example includes:
- `model_config.py` - Architecture configuration
- `convert_to_tflite.py` - Conversion script with quantization
- `verify.py` - Numerical accuracy validation

**Utilities** (`generative/utilities/`):
- `model_builder.py` - DecoderOnlyModel, EncoderDecoderModel base classes
- `loader.py` - HuggingFace checkpoint loading
- `verifier.py` - Output validation helpers
- `export_config.py` - Export configuration

#### 3. **MLIR Lowering** (`odml_torch/`)
**Purpose**: Converts PyTorch FX graphs to MLIR/StableHLO

**Key Components**:
- `export.py` - Main LoweringInterpreter that walks FX graphs
- `lowerings/` - 40+ ATen operator lowerings to StableHLO:
  - Basic arithmetic, convolutions, batch norm, layer norm
  - JAX-based lowerings for complex operations
  - Composite operation builders
- `jax_bridge/` - Integration with torch-xla2 for MLIR operations

#### 4. **Quantization** (`quantize/`)
Supports multiple quantization strategies:

- **PT2E (PyTorch 2.0 Export Quantization)**:
  - Symmetric INT8, INT4 quantization
  - Per-channel and per-tensor quantization
  - Dynamic and static modes
  - Observer-based calibration

- **TFLite Quantization**:
  - Post-training quantization via TensorFlow Lite Converter

**Key Files**:
- `pt2e_quantizer.py` - Main quantizer implementation
- `quant_config.py` - Configuration specification
- `quant_recipes.py` - Pre-tested quantization recipes

#### 5. **Graph Optimization** (`fx_infra/`)
Modular pass system for PyTorch FX graph transformation:

- `pass_base.py` - ExportedProgramPassBase interface
- `decomp.py` - Operation decomposition
- `graph_utils.py` - FX graph analysis and manipulation

**Applied Passes**:
1. EliminateDeadCodePass
2. OptimizeLayoutTransposesPass
3. CanonicalizePass
4. BuildAtenCompositePass
5. CastInputsBf16ToF32Pass
6. RemoveDeadRandOpsPass

#### 6. **Debugging Tools** (`debug/`)
- `culprit.py` - Minimal reproduction finder
- `find_culprits()` - Generates isolated code samples that reproduce failures

---

## Conversion Flow Diagram

```
┌─────────────────────────────────────────────────────┐
│        User Code: ai_edge_torch.convert()           │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 1: torch.export.export()                     │
│  Converts PyTorch model → ExportedProgram (FX)      │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 2: FX Pass Optimization (run_passes)         │
│  - Dead code elimination                            │
│  - Transpose optimization                           │
│  - Canonicalization                                 │
│  - Composite operation building                     │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 3: MLIR Lowering (odml_torch.export)         │
│  - Lower to StableHLO dialect                       │
│  - ATen operations → StableHLO via registry         │
│  - MLIR module construction                         │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 4: TensorFlow Conversion (lowertools)        │
│  - Wrap MLIR ops in TensorFlow SavedModel           │
│  - Handle quantization if specified                 │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 5: TFLite Compilation                        │
│  - TensorFlow Lite Converter                        │
│  - Generate .tflite flatbuffer                      │
└────────────────┬────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────┐
│  Stage 6: Model Runtime Wrapping                    │
│  - TfLiteModel with inference interface             │
│  - export() to save .tflite file                    │
└─────────────────────────────────────────────────────┘
```

---

## What's Been Done (Recent Work)

### Recent Commits (Last 30)
1. **KV Cache Initialization** (aabc50e) - Helper function for all-zeroed KV cache
2. **Gemma3N Attention** (0f48501) - Implementation of Gemma3N model's attention layer
3. **GatedFeedforward Enhancement** (02d534a) - Support for single gating einsum parameter
4. **Qwen3 Models** (d76075b) - Qwen 0.6B, 1.7B, 4B implementations
5. **Bitwise Operations** (479696b) - aten.bitwise_and implementation and lowering
6. **Math Operations** (34063df) - aten.pow and other power operations
7. **Einsum Layer** (b8e03f7) - New Einsum layer for custom architectures
8. **Dynamic Shape Support** (0c9d1c1) - Gemma3 decoder with dynamic shapes
9. **HLFB Default** (6a0361e) - Enable High-Level Fused Builder by default
10. **Model Examples** - Continuous expansion of supported model architectures

### Major Features Implemented
- ✅ Multi-signature conversion for composite models
- ✅ PT2E quantization (INT8, INT4, symmetric, per-channel)
- ✅ MLIR/StableHLO-based lowering backend (modern approach)
- ✅ 15+ LLM model examples with pre-trained weight loading
- ✅ KV cache optimization for autoregressive generation
- ✅ Model debugging tools (culprit finder)
- ✅ NHWC layout support for mobile-friendly formats
- ✅ High-Level Fused Builder (HLFB) for custom operations
- ✅ Experimental AOT (Ahead-of-Time) compilation API

---

## What's Worked Well

1. **Core Conversion Infrastructure**
   - Solid foundation using torch.export() and FX graphs
   - Modern MLIR/StableHLO approach better than legacy Torch XLA
   - Clean separation of conversion stages

2. **LLM Support**
   - 15+ production model implementations
   - Pre-tested conversion recipes
   - HuggingFace integration for checkpoint loading
   - KV cache management for efficient inference

3. **Quantization**
   - PT2E approach aligns with PyTorch 2.0+ direction
   - Multiple tested recipes for different accuracy/performance tradeoffs
   - Dynamic quantization for on-device adaptation

4. **Developer Experience**
   - Intuitive fluent API: `.signature().signature().convert()`
   - Clear error messages with culprit finding tool
   - Extensive model examples covering major architectures

5. **Testing & CI**
   - Comprehensive test suite with nightly runs
   - Model coverage verification
   - Pre-merge validation workflows

---

## What Hasn't Worked / Known Issues

### Critical Issues (As Per README)

1. **Memory Requirements for LLM Conversion**
   - Converting large models requires 32GB+ RAM
   - Multiple weight copies held during transformation
   - Serialization/deserialization inefficient
   - **Impact**: Limits conversion to Colab Pro or powerful workstations
   - **Status**: Known issue, no fix timeline

2. **XNNPack Runtime Inefficiency**
   - Runtime memory unpacking on XNNPack is suboptimal
   - Missing memory optimizations in TFLite execution
   - **Impact**: Larger model sizes and slower inference than potential
   - **Status**: Active investigation

3. **Limited Hardware Support**
   - Generative API is CPU-only currently
   - GPU and NPU support planned but not implemented
   - **Impact**: Cannot leverage mobile accelerators yet

4. **Tokenizer Limitations**
   - SentencePiece tool can't perfectly convert BPE tokenizers
   - ~1-3.5% token ID mismatch observed on some models
   - **Impact**: Affects MediaPipe LLM Inference API deployment
   - **Workaround**: Custom loader implementation

### API Stability Issues

1. **Generative API Volatility**
   - "Expected to change over next several months" (as of v0.1)
   - Breaking changes possible between releases
   - Not recommended for production as-is

2. **Operator Coverage Gaps**
   - Not all ATen operations have StableHLO lowerings
   - Custom models may fail with "unsupported operation" errors
   - Culprit finder helps narrow down but doesn't auto-fix

### Performance Gaps

1. **Model Size**
   - Quantization required for practical on-device deployment
   - Even INT4 models can be large for lower-end devices

2. **Inference Speed**
   - Single-threaded by default (can be tuned)
   - No built-in dynamic batching for mobile

---

## What's Next to Do (Roadmap)

Based on README and recent development patterns:

### Short-term (1-2 quarters)
1. **Improve LLM Conversion Efficiency**
   - Reduce memory footprint during conversion
   - Optimize serialization/deserialization pipeline
   - Target: <16GB RAM requirement for typical models

2. **Expand Hardware Support**
   - GPU support for Generative API (in progress based on commits)
   - NPU support for mobile accelerators
   - Better XNNPack optimization

3. **Additional Model Implementations**
   - More Gemma, Llama, Qwen variants
   - State-of-the-art models as they emerge
   - Community contributions support

### Medium-term (2-3 quarters)
1. **Stabilize Generative API**
   - Finalize layer interfaces
   - Comprehensive documentation
   - Migration guides for future versions

2. **Advanced Quantization**
   - INT2 support for extreme size reduction
   - Mixed-precision quantization
   - Per-layer quantization strategies

3. **LoRA Support**
   - Fine-tuned model deployment
   - Adapter composition for multiple LoRA variants

### Long-term (6+ months)
1. **Diffusion Model Support**
   - Stable Diffusion variants
   - Text-to-image on edge devices

2. **Multimodal Model Support**
   - Vision-language models (PaliGemma, Qwen-VL)
   - Audio-language models (Moonshine)

3. **Web & Edge Runtime Integration**
   - WebGL support for browser inference
   - Enhanced cloud ↔ device continuum

---

## Development Workflow

### Setting Up Development Environment

```bash
cd ai-edge-torch
python -m venv venv
source venv/bin/activate

pip install -r dev-requirements.txt
pip install -e .
```

### Running Tests

```bash
bash ./run_tests.sh
```

### Code Formatting

```bash
bash ./format.sh
```

### Contributing
- Fork the repository
- Develop on feature branches
- Submit PRs with clear commit messages
- Must sign Google CLA
- Follow Google Open Source Community Guidelines

---

## Key Dependencies

### Core Dependencies
- **PyTorch** >=2.4.0 - Core ML framework with torch.export
- **TensorFlow Nightly** >=2.19.0.dev20250101 - TFLite converter backend
- **JAX** (with jax[cpu]) - MLIR and StableHLO operations
- **torch-xla2** >=0.0.1.dev20241201 - PyTorch to XLA/MLIR bridge
- **ai-edge-litert-nightly** - TensorFlow Lite runtime
- **ai-edge-quantizer-nightly** - Quantization backend

### Optional Dependencies
- **torch_xla** >=2.4.0 - For legacy Torch XLA backend
- **transformers** - For HuggingFace model loading
- **safetensors** - Efficient model serialization
- **kagglehub** - Kaggle dataset access

---

## API Quick Reference

### Basic Conversion
```python
import ai_edge_torch
import torch

# Convert model to TFLite
edge_model = ai_edge_torch.convert(
    pytorch_model.eval(),
    (torch.randn(1, 3, 224, 224),)
)
edge_model.export("model.tflite")

# Load and infer
loaded_model = ai_edge_torch.load("model.tflite")
output = loaded_model(input_tensor)
```

### Multi-Signature Conversion
```python
edge_model = (ai_edge_torch
    .signature("sig1", model, args1)
    .signature("sig2", model, args2)
    .convert())
edge_model(*args1, signature_name="sig1")
```

### Quantization
```python
from ai_edge_torch.generative.quantize import quant_recipes

quant_config = quant_recipes.full_int8_dynamic_recipe()
edge_model = ai_edge_torch.convert(
    model, sample_inputs, quant_config=quant_config
)
```

### LLM Model Building
```python
from ai_edge_torch.generative.examples.gemma import build_model

model = build_model(checkpoint_path)
edge_model = ai_edge_torch.convert(model, sample_inputs)
```

### Debugging Failed Conversions
```python
from ai_edge_torch.debug import find_culprits

culprits = find_culprits(model, args)
culprit = next(culprits)
culprit.print_code()  # Shows minimal repro code
```

---

## Project Health Metrics

| Aspect | Status |
|--------|--------|
| **Release Frequency** | Regular (nightly builds) |
| **Test Coverage** | Comprehensive (nightly + pre-merge) |
| **Documentation** | Good (READMEs, examples, notebooks) |
| **Community Activity** | Active (Google-maintained) |
| **License** | Apache 2.0 |
| **Python Versions** | 3.10, 3.11 |
| **Platforms** | Linux (primary), Windows/macOS partial |

---

## Recommended Next Steps for Contributors

1. **For Operator Support**: Review `odml_torch/lowerings/` and add missing ATen operation lowerings
2. **For New Models**: Follow the pattern in `generative/examples/` for adding model implementations
3. **For Performance**: Investigate XNNPack optimization opportunities
4. **For Quantization**: Extend quant_recipes with INT2 and mixed-precision approaches
5. **For Documentation**: Expand guides for MediaPipe LLM Inference API integration

---

## Useful Links

- **GitHub Repository**: https://github.com/google-ai-edge/ai-edge-torch
- **PyPI Package**: https://pypi.org/project/ai-edge-torch/
- **Model Explorer**: https://github.com/google-ai-edge/model-explorer
- **MediaPipe LLM Inference**: http://ai.google.dev/edge/mediapipe/solutions/genai/llm_inference
- **Issue Tracker**: https://github.com/google-ai-edge/ai-edge-torch/issues

---

## Document Changelog

- **2024-11-16**: Initial comprehensive overview (Version 0.6.0)

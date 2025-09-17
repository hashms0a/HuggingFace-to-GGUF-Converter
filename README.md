# HuggingFace to GGUF Converter

A comprehensive Python script that automates the process of downloading HuggingFace models and converting them to GGUF format with quantization for use with llama.cpp, Ollama, and other GGUF-compatible inference engines.

## 🚀 Features

- **Automated Download**: Downloads models directly from HuggingFace Hub with resume capability
- **Smart Conversion**: Converts HF models to GGUF format using llama.cpp's conversion tools
- **Flexible Quantization**: Supports multiple quantization formats (Q4_K_M, Q5_K_M, Q8_0, etc.)
- **Resume Support**: Automatically resumes interrupted downloads without re-downloading
- **Cleanup**: Removes intermediate files to save disk space
- **Error Handling**: Provides detailed error messages and dependency guidance
- **Progress Tracking**: Shows detailed progress for all operations

## 📋 Requirements

### System Requirements
- **RAM**: 16GB minimum (32GB+ recommended for large models)
- **Storage**: Sufficient space for model files (can be 50GB+ for large models)
- **OS**: Linux/macOS preferred, Windows with WSL
- **Python**: 3.8 or newer

### Dependencies

```bash
# Core dependencies
pip install huggingface_hub transformers torch

# Conversion dependencies
pip install mistral_common protobuf tiktoken gguf sentencepiece

# Optional but recommended
pip install numpy accelerate safetensors
```

## 🛠️ Setup

### 1. Create Working Directory

```bash
mkdir ~/model-conversion
cd ~/model-conversion
```

### 2. Set Up llama.cpp

**Option A: Automatic setup (recommended)**
```bash
python hf_to_gguf.py --setup --model microsoft/DialoGPT-medium
```

**Option B: Manual setup**
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build --config Release -j 88
cd ..
```

### 3. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows

# Install all dependencies
pip install huggingface_hub transformers torch mistral_common protobuf tiktoken gguf sentencepiece
```

## 📁 Directory Structure

After setup, your directory will look like this:

```
model-conversion/
├── hf_to_gguf.py              # The main script
├── llama.cpp/                 # llama.cpp repository
│   ├── convert_hf_to_gguf.py  # HF to GGUF converter
│   └── build/bin/             # Built binaries
│       └── llama-quantize     # Quantization tool
├── downloads/                 # Temporary model downloads
│   └── [model-name]/          # Downloaded HF models
├── models/                    # Final GGUF output
│   └── [model-name]_Q4_K_M.gguf
└── venv/                      # Python virtual environment
```

## 🎯 Usage

### Basic Usage

```bash
# Convert a model with default Q4_K_M quantization
python hf_to_gguf.py --model microsoft/DialoGPT-medium --output ./models/

# Convert a larger model
python hf_to_gguf.py --model meta-llama/Llama-2-7b-chat-hf --output ./models/
```

### Advanced Usage

```bash
# Specify quantization format
python hf_to_gguf.py --model microsoft/DialoGPT-medium --quantization Q5_K_M --output ./models/

# Custom paths
python hf_to_gguf.py \
  --model microsoft/DialoGPT-medium \
  --llama-cpp-path ./llama.cpp \
  --download-dir ./temp-downloads \
  --output ./final-models/

# Auto-setup llama.cpp if needed
python hf_to_gguf.py --model microsoft/DialoGPT-medium --setup
```

## ⚙️ Command Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model` | `-m` | *required* | HuggingFace model name (e.g., `microsoft/DialoGPT-medium`) |
| `--output` | `-o` | `./models` | Output directory for converted models |
| `--quantization` | `-q` | `Q4_K_M` | Quantization format |
| `--download-dir` | `-d` | `./downloads` | Temporary download directory |
| `--llama-cpp-path` |  | `./llama.cpp` | Path to llama.cpp directory |
| `--setup` |  | *flag* | Automatically set up llama.cpp |

## 🎛️ Quantization Formats

| Format | Size | Quality | Use Case |
|--------|------|---------|----------|
| **Q2_K** | Smallest | Lowest | Extreme resource constraints |
| **Q3_K_S** | Very Small | Low | Memory-limited devices |
| **Q3_K_M** | Small | Low-Medium | Basic mobile/edge deployment |
| **Q3_K_L** | Small+ | Medium- | Improved Q3 quality |
| **IQ4_XS** | Compact | Medium | Optimized 4-bit format |
| **Q4_K_S** | Medium- | Good- | Smaller Q4 variant |
| **Q4_K_M** | Medium | Good | **Recommended balance** |
| **Q5_K_S** | Medium+ | Good+ | Smaller Q5 variant |
| **Q5_K_M** | Large | Better | Higher quality needs |
| **Q6_K** | Large+ | High | Near-original quality |
| **Q8_0** | Largest | Highest | Maximum quality |

### Format Selection Guide

**For Resource-Constrained Systems:**
- `Q2_K` - Absolute minimum size, significant quality loss
- `Q3_K_S` - Better than Q2_K, still very small

**For Balanced Performance:**
- `Q4_K_M` - **Best overall choice** for most use cases
- `Q4_K_S` - Slightly smaller than Q4_K_M
- `IQ4_XS` - Optimized 4-bit with good compression

**For Higher Quality:**
- `Q5_K_M` - Better quality, larger size
- `Q5_K_S` - Compromise between Q4_K_M and Q5_K_M
- `Q6_K` - Near float16 quality

**For Maximum Quality:**
- `Q8_0` - Minimal quality loss, largest size

## 🔄 Resume Capability

The script automatically resumes interrupted operations:

- **Downloads**: Continues from where it left off using HuggingFace Hub's built-in resume
- **Conversions**: Skips completed steps and continues from failure point
- **Smart Detection**: Checks for existing files before starting operations

## 🚨 Common Issues & Solutions

### Missing Dependencies Error
```bash
ModuleNotFoundError: No module named 'mistral_common'
```
**Solution:**
```bash
pip install mistral_common protobuf tiktoken gguf sentencepiece
```

### Binary Not Found Error
```bash
Error: llama-quantize not found
```
**Solution:**
- Ensure llama.cpp is built: `cd llama.cpp && cmake -B build -DBUILD_SHARED_LIBS=OFF && cmake --build build --config Release -j 88`
- Or use auto-setup: `python hf_to_gguf.py --setup --model [model-name]`

### Out of Memory Error
**Solutions:**
- Use a smaller model for testing
- Ensure sufficient RAM (16GB minimum)
- Close other memory-intensive applications
- Use swap file if necessary

### Disk Space Error
**Solutions:**
- Check available disk space: `df -h`
- Clean up temporary downloads after conversion
- Use external storage for large models

## 💡 Tips & Best Practices

### Performance Optimization
- **Use SSD**: Significantly faster than HDD for large file operations
- **Stable connection**: Ensure reliable internet for large downloads
- **Monitor resources**: Keep an eye on RAM and disk usage during conversion

### Storage Management
```bash
# Check model sizes before conversion
du -sh downloads/[model-name]/

# Clean up downloads after successful conversion
rm -rf downloads/[model-name]/

# Monitor total disk usage
du -sh downloads/ models/
```

## 🔧 Troubleshooting

### Debug Mode
Add verbose output to debug issues:
```bash
# Enable Python traceback
export PYTHONPATH=/path/to/llama.cpp:$PYTHONPATH
python -v hf_to_gguf.py --model [model-name]
```

### Manual Conversion Steps
If the script fails, you can run steps manually:

```bash
# 1. Download manually
huggingface-cli download microsoft/DialoGPT-medium --local-dir ./downloads/DialoGPT-medium

# 2. Convert manually
python llama.cpp/convert_hf_to_gguf.py ./downloads/DialoGPT-medium --outfile ./models/DialoGPT-medium.gguf

# 3. Quantize manually
./llama.cpp/build/bin/llama-quantize ./models/DialoGPT-medium.gguf ./models/DialoGPT-medium_Q4_K_M.gguf Q4_K_M
```

### Log Files
The script outputs detailed logs. To save them:
```bash
python hf_to_gguf.py --model [model-name] 2>&1 | tee conversion.log
```

## 📊 Example Outputs

### Successful Conversion
```
✅ Conversion complete!
Final model: ./models/Llama-2-7b-chat-hf_Q4_K_M.gguf
File size: 3.79 GB
```

## 📚 Additional Resources

- [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp)
- [HuggingFace Model Hub](https://huggingface.co/models)
- [GGUF Format Documentation](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [Quantization Guide](https://github.com/ggerganov/llama.cpp/blob/master/examples/quantize/README.md)

#!/usr/bin/env python3
"""
HuggingFace Model to GGUF Q4_K_M Converter

This script downloads a HuggingFace model and converts it to GGUF format
with Q4_K_M quantization for use with llama.cpp.

Requirements:
- huggingface_hub
- transformers
- torch
- llama.cpp (cloned and built)

Usage:
    python hf_to_gguf.py --model microsoft/DialoGPT-medium --output ./models/
"""

import os
import sys
import argparse
import subprocess
import shutil
from pathlib import Path
from typing import Optional

try:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
except ImportError as e:
    print(f"Error: Missing required packages. Please install with:")
    print("pip install huggingface_hub transformers torch")
    print("pip install mistral_common protobuf tiktoken")
    sys.exit(1)


class HFToGGUFConverter:
    def __init__(self, llama_cpp_path: str = "./llama.cpp"):
        self.llama_cpp_path = Path(llama_cpp_path)
        self.convert_script = self.llama_cpp_path / "convert_hf_to_gguf.py"
        # Check for binaries in build/bin directory first
        build_bin_path = self.llama_cpp_path / "build" / "bin" / "llama-quantize"
        if build_bin_path.exists():
            self.quantize_bin = build_bin_path
        else:
            self.quantize_bin = self.llama_cpp_path / "llama-quantize"
        
    def check_requirements(self) -> bool:
        """Check if llama.cpp is available and built."""
        if not self.llama_cpp_path.exists():
            print(f"Error: llama.cpp not found at {self.llama_cpp_path}")
            print("Please clone llama.cpp:")
            print("git clone https://github.com/ggml-org/llama.cpp.git")
            return False
            
        if not self.convert_script.exists():
            print(f"Error: convert_hf_to_gguf.py not found at {self.convert_script}")
            return False
            
        if not self.quantize_bin.exists():
            print(f"Error: llama-quantize not found at {self.quantize_bin}")
            print("Expected locations:")
            print(f"  - {self.llama_cpp_path}/build/bin/llama-quantize")
            print(f"  - {self.llama_cpp_path}/llama-quantize")
            print("Please build llama.cpp:")
            print("cd llama.cpp")
            print("cmake -B build -DBUILD_SHARED_LIBS=OFF")
            print("cmake --build build --config Release -j 88")
            return False
            
        return True
    
    def download_model(self, model_name: str, download_path: str) -> str:
        """Download HuggingFace model locally."""
        print(f"Downloading model: {model_name}")
        
        try:
            # Create download directory
            download_dir = Path(download_path) / model_name.replace("/", "_")
            download_dir.mkdir(parents=True, exist_ok=True)
            
            # Download model files
            local_path = snapshot_download(
                repo_id=model_name,
                local_dir=str(download_dir),
                local_dir_use_symlinks=False,
                resume_download=True
            )
            
            print(f"Model downloaded to: {local_path}")
            return str(local_path)
            
        except Exception as e:
            print(f"Error downloading model: {e}")
            sys.exit(1)
    
    def convert_to_gguf(self, model_path: str, output_dir: str) -> str:
        """Convert HuggingFace model to GGUF format."""
        model_path = Path(model_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Output file name
        model_name = model_path.name
        gguf_file = output_dir / f"{model_name}.gguf"
        
        print(f"Converting {model_path} to GGUF format...")
        
        try:
            # Run the conversion script with common dependencies in PYTHONPATH
            env = os.environ.copy()
            env['PYTHONPATH'] = str(self.llama_cpp_path) + ':' + env.get('PYTHONPATH', '')
            
            cmd = [
                sys.executable,
                str(self.convert_script),
                str(model_path),
                "--outfile", str(gguf_file),
                "--outtype", "f16"  # Use f16 for better quality before quantization
            ]
            
            print(f"Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
            print("Conversion to GGUF completed successfully")
            if result.stdout:
                print(result.stdout)
            
            return str(gguf_file)
            
        except subprocess.CalledProcessError as e:
            print(f"Error converting to GGUF: {e}")
            print(f"Command: {' '.join(cmd)}")
            print(f"Error output: {e.stderr}")
            
            # Check for missing dependencies and provide helpful error message
            if "mistral_common" in e.stderr:
                print("\n🔧 Missing dependency detected!")
                print("Please install the required packages:")
                print("pip install mistral_common protobuf tiktoken")
                print("pip install gguf")
            elif "ModuleNotFoundError" in e.stderr:
                print("\n🔧 Missing Python dependencies!")
                print("Try installing additional packages:")
                print("pip install gguf protobuf tiktoken mistral_common")
                print("pip install sentencepiece")
            
            sys.exit(1)
    
    def quantize_model(self, gguf_file: str, quantization: str = "Q4_K_M") -> str:
        """Quantize GGUF model to specified format."""
        gguf_path = Path(gguf_file)
        quantized_file = gguf_path.parent / f"{gguf_path.stem}_{quantization}.gguf"
        
        print(f"Quantizing model to {quantization}...")
        
        try:
            cmd = [
                str(self.quantize_bin),
                str(gguf_file),
                str(quantized_file),
                quantization
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"Quantization to {quantization} completed successfully")
            print(result.stdout)
            
            # Clean up the intermediate f16 file to save space
            if gguf_path.exists():
                gguf_path.unlink()
                print(f"Removed intermediate file: {gguf_file}")
            
            return str(quantized_file)
            
        except subprocess.CalledProcessError as e:
            print(f"Error quantizing model: {e}")
            print(f"Command: {' '.join(cmd)}")
            print(f"Error output: {e.stderr}")
            sys.exit(1)
    
    def convert_model(self, model_name: str, output_dir: str, 
                     quantization: str = "Q4_K_M", 
                     download_dir: str = "./downloads") -> str:
        """Complete conversion pipeline."""
        print(f"Starting conversion of {model_name} to GGUF {quantization}")
        
        # Check requirements
        if not self.check_requirements():
            sys.exit(1)
        
        # Download model
        model_path = self.download_model(model_name, download_dir)
        
        # Convert to GGUF
        gguf_file = self.convert_to_gguf(model_path, output_dir)
        
        # Quantize
        final_file = self.quantize_model(gguf_file, quantization)
        
        print(f"\n✅ Conversion complete!")
        print(f"Final model: {final_file}")
        print(f"File size: {Path(final_file).stat().st_size / (1024**3):.2f} GB")
        
        return final_file


def setup_llama_cpp():
    """Helper function to set up llama.cpp if not present."""
    llama_cpp_path = Path("./llama.cpp")
    
    if not llama_cpp_path.exists():
        print("llama.cpp not found. Setting it up...")
        try:
            # Clone repository from correct URL
            print("Cloning llama.cpp repository...")
            subprocess.run([
                "git", "clone", "https://github.com/ggml-org/llama.cpp.git"
            ], check=True)
            
            # Build with static libraries and parallel jobs
            print("Building llama.cpp (this may take a few minutes)...")
            print("Using 88 parallel jobs for faster compilation...")
            
            # Configure build with static libraries
            subprocess.run([
                "cmake", "-B", "build", "-DBUILD_SHARED_LIBS=OFF"
            ], cwd="llama.cpp", check=True)
            
            # Build with parallel jobs
            subprocess.run([
                "cmake", "--build", "build", "--config", "Release", "-j", "88"
            ], cwd="llama.cpp", check=True)
            
            print("llama.cpp setup complete!")
            
        except subprocess.CalledProcessError as e:
            print(f"Error setting up llama.cpp: {e}")
            print("Please manually clone and build llama.cpp:")
            print("git clone https://github.com/ggml-org/llama.cpp.git")
            print("cd llama.cpp")
            print("cmake -B build -DBUILD_SHARED_LIBS=OFF")
            print("cmake --build build --config Release -j 88")
            return False
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert HuggingFace model to GGUF format with quantization"
    )
    parser.add_argument(
        "--model", "-m",
        required=True,
        help="HuggingFace model name (e.g., microsoft/DialoGPT-medium)"
    )
    parser.add_argument(
        "--output", "-o",
        default="./models",
        help="Output directory for converted model (default: ./models)"
    )
    parser.add_argument(
        "--quantization", "-q",
        default="Q4_K_M",
        choices=["Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "IQ4_XS", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"],
        help="Quantization format (default: Q4_K_M)"
    )
    parser.add_argument(
        "--download-dir", "-d",
        default="./downloads",
        help="Temporary download directory (default: ./downloads)"
    )
    parser.add_argument(
        "--llama-cpp-path",
        default="./llama.cpp",
        help="Path to llama.cpp directory (default: ./llama.cpp)"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Automatically set up llama.cpp if not found"
    )
    
    args = parser.parse_args()
    
    # Setup llama.cpp if requested
    if args.setup:
        if not setup_llama_cpp():
            sys.exit(1)
    
    # Create converter and run
    converter = HFToGGUFConverter(args.llama_cpp_path)
    
    try:
        final_model = converter.convert_model(
            model_name=args.model,
            output_dir=args.output,
            quantization=args.quantization,
            download_dir=args.download_dir
        )
        
        print(f"\n🎉 Success! Your quantized model is ready at:")
        print(f"📁 {final_model}")
        
    except KeyboardInterrupt:
        print("\n⚠️  Conversion interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Conversion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

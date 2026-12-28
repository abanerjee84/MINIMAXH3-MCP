"""Merge a MiniMax-H3 ComfyUI Turbo adapter and write a Q2_K or Q3_K GGUF."""

import argparse
import ctypes
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import gguf
import numpy as np
import torch
from safetensors import safe_open

QTYPE = gguf.GGMLQuantizationType
FLOAT_TYPES = {"F32": QTYPE.F32, "F16": QTYPE.F16, "BF16": QTYPE.BF16}
QUANT_TYPES = {"Q2_K": QTYPE.Q2_K, "Q3_K": QTYPE.Q3_K}
BATCH_ROWS = 512
ROOT = Path(__file__).resolve().parents[1]


def adapter_layers(adapter):
    suffix = ".lora_A.weight"
    layers = {}
    expected = set()
    names = set(adapter.keys())
    for key in sorted(names):
        if not key.endswith(suffix):
            continue
        stem = key.removesuffix(suffix)
        target = stem.removeprefix("diffusion_model.") + ".weight"
        keys = (key, stem + ".lora_B.weight", stem + ".alpha")
        if target in layers:
            raise ValueError(f"Duplicate adapter target {target}")
        layers[target] = keys
        expected.update(keys)
    if not layers or names != expected:
        raise ValueError("Expected a ComfyUI MiniMax-H3 LoRA with A, B and alpha for each layer")
    return layers


def native_quantizer(path):
    lib = ctypes.CDLL(str(path.resolve()))
    chunk = lib.ggml_quantize_chunk
    chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    chunk.restype = ctypes.c_size_t
    return chunk


def quantize_rows(quantize, quant, values, packed):
    written = quantize(quant, values.ctypes.data, packed.ctypes.data, 0, len(values), values.shape[1], None)
    if written != packed.nbytes:
        raise RuntimeError(f"Quantizer returned {written} bytes; expected {packed.nbytes}")


def write_merged(base_path, adapter_path, output_path, quant, quantize, threads, mlp_fc1_quant=None):
    source = gguf.GGUFReader(base_path) if base_path.suffix.lower() == ".gguf" else None
    base = source or safe_open(base_path, framework="pt", device="cpu")
    adapter = safe_open(adapter_path, framework="pt", device="cpu")
    layers = adapter_layers(adapter)
    inputs = {}
    if source:
        if source.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError("Expected little-endian GGUF")
        inputs = {
            tensor.name: (tuple(map(int, reversed(tensor.shape))), tensor.tensor_type, tensor.data)
            for tensor in source.tensors
        }
    else:
        names = list(base.keys())
        for name in names:
            tensor = base.get_slice(name)
            inputs[name] = (tuple(tensor.get_shape()), FLOAT_TYPES[tensor.get_dtype()], tensor)

    missing = layers.keys() - inputs.keys()
    if missing:
        raise ValueError(f"Adapter targets absent from the transformer: {', '.join(sorted(missing)[:8])}")
    for name, (upstream, downstream, _) in layers.items():
        shape = inputs[name][0]
        a_shape = adapter.get_slice(upstream).get_shape()
        b_shape = adapter.get_slice(downstream).get_shape()
        if len(shape) != 2 or a_shape != [b_shape[1], shape[1]] or b_shape[0] != shape[0]:
            raise ValueError(f"Adapter dimensions do not match {name}")

    writer = gguf.GGUFWriter(output_path, "minimax_h3")
    if source:
        for key, field in source.fields.items():
            if key.startswith("GGUF.") or key in {
                "general.architecture", "general.file_type", "general.alignment", "general.quantization_version",
                "minimax_h3.turbo_adapter", "minimax_h3.turbo_base",
            }:
                continue
            writer.add_key_value(key, field.contents(), field.types[0],
                                 field.types[1] if len(field.types) > 1 else None)
    writer.add_string("minimax_h3.turbo_adapter", adapter_path.name)
    writer.add_string("minimax_h3.turbo_base", base_path.name)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    output_types = {name: input_type for name, (_, input_type, _) in inputs.items()}
    for name in layers:
        output_types[name] = quant
        if mlp_fc1_quant is not None and name.endswith(".mlp.fc1.weight"):
            output_types[name] = mlp_fc1_quant
    for name, (shape, _, _) in inputs.items():
        tensor_type = output_types[name]
        block, size = gguf.GGML_QUANT_SIZES[tensor_type]
        if shape[-1] % block:
            raise ValueError(f"{name} has an incompatible row width for {tensor_type.name}")
        writer.add_tensor_info(name, shape, np.dtype(np.float32), math.prod(shape) // block * size, tensor_type)

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for index, (name, (shape, input_type, tensor)) in enumerate(inputs.items(), 1):
                if name not in layers:
                    if source:
                        writer.write_tensor_data(tensor)
                    else:
                        unmodified = base.get_tensor(name)
                        if input_type == QTYPE.BF16:
                            unmodified = unmodified.view(torch.int16)
                        writer.write_tensor_data(unmodified.numpy())
                    continue

                a_key, b_key, alpha_key = layers[name]
                a = adapter.get_tensor(a_key).float()
                b = adapter.get_slice(b_key)
                scale = adapter.get_tensor(alpha_key).item() / a.shape[0]
                if not math.isfinite(scale):
                    raise ValueError(f"Invalid alpha for {name}")
                tensor_type = output_types[name]
                block, block_bytes = gguf.GGML_QUANT_SIZES[tensor_type]
                packed = np.empty((shape[0], shape[1] // block * block_bytes), dtype=np.uint8)
                for start in range(0, shape[0], BATCH_ROWS):
                    rows = slice(start, min(start + BATCH_ROWS, shape[0]))
                    if source:
                        original = gguf.dequantize(tensor[rows], input_type)
                        weight = torch.from_numpy(original.copy() if not original.flags.writeable else original)
                    else:
                        weight = tensor[rows].float()
                    merged = torch.addmm(weight, b[rows].float(), a, alpha=scale).contiguous().numpy()
                    workers = min(threads, len(merged))
                    jobs = [
                        pool.submit(quantize_rows, quantize, tensor_type, values, result)
                        for values, result in zip(np.array_split(merged, workers),
                                                  np.array_split(packed[rows], workers), strict=True)
                    ]
                    for job in jobs:
                        job.result()
                writer.write_tensor_data(packed)
                if index % 25 == 0:
                    print(f"{index}/{len(inputs)} tensors", flush=True)
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Pruned BF16 safetensors or GGUF checkpoint")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--quant", choices=QUANT_TYPES, required=True)
    parser.add_argument("--mlp-fc1-quant", choices=QUANT_TYPES,
                        help="Override quantization for the MLP gate/up projections")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ggml-base", type=Path, default=ROOT / "vendor" / "sd-cpp" / "ggml-base.dll")
    args = parser.parse_args()
    if args.threads < 1 or args.output.suffix.lower() != ".gguf":
        parser.error("Use a positive thread count and a .gguf output path")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
    try:
        write_merged(args.base, args.adapter, temp, QUANT_TYPES[args.quant], native_quantizer(args.ggml_base),
                     args.threads, QUANT_TYPES.get(args.mlp_fc1_quant))
        # An exclusive hard link publishes the completed file without replacing a concurrent output.
        os.link(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()

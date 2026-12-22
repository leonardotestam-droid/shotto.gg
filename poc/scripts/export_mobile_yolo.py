#!/usr/bin/env python3
"""
SHOTTO.GG — Mobile YOLO26n-seg Exporter (384x384 FP16 / INT8 Dynamic Quantized)

Generates `poc/public/models/yolo26n-seg-mobile.onnx` (~2.8x faster on iPhone Safari
and Android Chrome WASM SIMD compared to 640x640 FP32).

`YoloWebGpuEngine` and `yoloWasmWorker.ts` automatically detect and load
`/models/yolo26n-seg-mobile.onnx` when present, reading its dynamic input shape
from ONNX metadata and transparently falling back to `/models/yolo26n-seg.onnx`.

Usage:
    pip install ultralytics onnx onnxruntime
    python poc/scripts/export_mobile_yolo.py --imgsz 384 --quantize int8
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export mobile-optimized YOLO26n-seg ONNX model for SHOTTO.GG")
    parser.add_argument("--weights", type=str, default="yolo26n-seg.pt", help="Source Ultralytics .pt weights")
    parser.add_argument("--imgsz", type=int, default=384, choices=[320, 384, 416], help="Square input resolution")
    parser.add_argument(
        "--quantize",
        type=str,
        default="int8",
        choices=["none", "fp16", "int8"],
        help="Post-export quantization mode (int8 recommended for mobile WASM SIMD)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "public" / "models" / "yolo26n-seg-mobile.onnx"),
        help="Destination ONNX file path",
    )
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[SHOTTO.GG] Exporting {args.weights} at {args.imgsz}x{args.imgsz} (opset 17, NMS-free)...")
    model = YOLO(args.weights)
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            simplify=True,
            half=(args.quantize == "fp16"),
            dynamic=False,
        )
    )

    if args.quantize == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        print(f"[SHOTTO.GG] Running dynamic INT8 quantization -> {out_path}...")
        quantize_dynamic(
            model_input=str(exported),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
        )
    else:
        out_path.write_bytes(exported.read_bytes())

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[SHOTTO.GG] Ready! Saved {out_path} ({size_mb:.2f} MB, input={args.imgsz}x{args.imgsz})")


if __name__ == "__main__":
    main()

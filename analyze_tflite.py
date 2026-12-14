#!/usr/bin/env python3
"""
analyze_tflite.py - Deep static FlatBuffer inspector, C-portability auditor,
optional runtime tester, and Phase-2 weights/graph exporter for .tflite models.

Usage:
    python3 analyze_tflite.py burdock_valerian_model.tflite --run-test --export-dir ./out_burdock
    python3 analyze_tflite.py universal_carrier_pigeon_model.tflite --run-test --export-dir ./out_pigeon
"""

import argparse
import importlib
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


def load_tflite_schema():
    for mod_name in (
        "ai_edge_litert.schema_py_generated",
        "tensorflow.lite.python.schema_py_generated",
        "tflite",
    ):
        try:
            return importlib.import_module(mod_name), mod_name
        except ImportError:
            continue
    sys.exit(
        "No TFLite FlatBuffer schema found. Install one of:\n"
        "  pip install ai-edge-litert flatbuffers numpy\n"
        "  pip install tensorflow flatbuffers numpy\n"
        "  pip install tflite flatbuffers numpy"
    )


def resolve_sym(schema_mod, name: str):
    obj = getattr(schema_mod, name, None)
    if obj is None:
        try:
            obj = importlib.import_module(f"{schema_mod.__name__}.{name}")
        except ImportError:
            return None
    if hasattr(obj, name):
        return getattr(obj, name)
    return obj


def enum_map(enum_cls) -> dict[int, str]:
    if enum_cls is None:
        return {}
    return {v: k for k, v in vars(enum_cls).items() if isinstance(v, int)}


def get_root_model(model_cls, buf: bytes):
    if hasattr(model_cls, "GetRootAsModel"):
        return model_cls.GetRootAsModel(buf, 0)
    return model_cls.GetRootAs(buf, 0)


def read_buffer_bytes(buf_obj) -> bytes:
    if buf_obj is None:
        return b""
    n = buf_obj.DataLength()
    if n <= 0:
        return b""
    arr = buf_obj.DataAsNumpy()
    if arr is not None and not isinstance(arr, int) and hasattr(arr, "tobytes"):
        return arr.tobytes()
    return bytes(buf_obj.Data(i) for i in range(n))


def decode_builtin_options(schema_mod, opt_type_id: int, opt_table, opt_enum_names: dict[int, str]):
    if opt_table is None or opt_type_id == 0:
        return {}
    opt_name = opt_enum_names.get(opt_type_id, f"UNKNOWN_OPT_{opt_type_id}")
    if opt_name == "NONE":
        return {}
    opt_cls = resolve_sym(schema_mod, opt_name)
    if opt_cls is None:
        return {"_type": opt_name}
    obj = opt_cls()
    obj.Init(opt_table.Bytes, opt_table.Pos)
    res = {"_type": opt_name}
    for attr in dir(obj):
        if attr.startswith("_") or attr in ("Init", "Pack") or attr.startswith("GetRootAs"):
            continue
        if attr.endswith("Length") or attr.endswith("AsNumpy") or attr.endswith("IsNone"):
            continue
        fn = getattr(obj, attr)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
            if req:
                len_fn = getattr(obj, f"{attr}Length", None)
                if callable(len_fn):
                    res[attr] = [int(fn(i)) if isinstance(fn(i), int) else fn(i) for i in range(len_fn())]
                continue
            val = fn()
            if isinstance(val, (bytes, bytearray)):
                val = val.decode("utf-8", errors="replace")
            elif not isinstance(val, (int, float, bool, str, list, type(None))):
                val = type(val).__name__
            res[attr] = val
        except Exception:
            pass
    return res


DTYPE_BYTES = {
    "FLOAT32": 4, "FLOAT16": 2, "INT32": 4, "UINT8": 1, "INT64": 8,
    "BOOL": 1, "INT16": 2, "COMPLEX64": 8, "INT8": 1, "FLOAT64": 8,
    "COMPLEX128": 16, "UINT64": 8, "UINT32": 4, "UINT16": 2, "INT4": 0.5,
}


def inspect_tflite(model_path: Path, export_dir: Path | None = None, dump_ops: int = 80):
    schema_mod, schema_name = load_tflite_schema()
    ModelCls = resolve_sym(schema_mod, "Model")
    BuiltinOperatorCls = resolve_sym(schema_mod, "BuiltinOperator")
    TensorTypeCls = resolve_sym(schema_mod, "TensorType")
    BuiltinOptionsCls = resolve_sym(schema_mod, "BuiltinOptions")

    op_names = enum_map(BuiltinOperatorCls)
    dtype_names = enum_map(TensorTypeCls)
    opt_names = enum_map(BuiltinOptionsCls)

    raw = model_path.read_bytes()
    model = get_root_model(ModelCls, raw)

    desc = model.Description().decode("utf-8", errors="replace") if model.Description() else ""
    print(f"=== TFLite Static Analysis: {model_path} ({len(raw):,} bytes) ===")
    print(f"Schema module: {schema_name} | Model Version: {model.Version()} | Description: {desc!r}")

    # Metadata
    meta_len = model.MetadataLength() if hasattr(model, "MetadataLength") else 0
    if meta_len:
        print(f"\n[Metadata] ({meta_len} entries)")
        for i in range(meta_len):
            m = model.Metadata(i)
            mname = m.Name().decode("utf-8", errors="replace") if m.Name() else f"meta_{i}"
            mbuf = read_buffer_bytes(model.Buffers(m.Buffer()))
            preview = mbuf[:80].decode("utf-8", errors="replace") if all(32 <= b < 127 or b in (9, 10, 13) for b in mbuf[:80]) else mbuf[:24].hex()
            print(f"  - {mname}: {len(mbuf)} bytes | preview={preview!r}")

    # Operator codes
    opcodes = []
    custom_ops = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        bcode = oc.BuiltinCode() if hasattr(oc, "BuiltinCode") else 0
        dcode = oc.DeprecatedBuiltinCode() if hasattr(oc, "DeprecatedBuiltinCode") else 0
        code = max(bcode, dcode)
        oname = op_names.get(code, f"OP_{code}")
        ccode = oc.CustomCode().decode("utf-8", errors="replace") if oc.CustomCode() else ""
        ver = oc.Version() if hasattr(oc, "Version") else 1
        label = f"CUSTOM:{ccode}" if (oname == "CUSTOM" or ccode) else oname
        if oname == "CUSTOM" or ccode:
            custom_ops.append(ccode or "CUSTOM")
        opcodes.append({"index": i, "name": label, "builtin_code": code, "custom_code": ccode, "version": ver})

    print(f"\n[OperatorCodes] ({len(opcodes)} distinct opcodes)")
    for oc in opcodes:
        print(f"  [{oc['index']:2d}] {oc['name']} (v{oc['version']})")

    # SignatureDefs
    sig_defs = []
    if hasattr(model, "SignatureDefsLength") and model.SignatureDefsLength() > 0:
        print(f"\n[SignatureDefs] ({model.SignatureDefsLength()} signatures)")
        for i in range(model.SignatureDefsLength()):
            sd = model.SignatureDefs(i)
            key = sd.SignatureKey().decode("utf-8", errors="replace") if sd.SignatureKey() else f"sig_{i}"
            sg_idx = sd.SubgraphIndex()
            ins = [(sd.Inputs(j).Name().decode("utf-8", errors="replace"), sd.Inputs(j).TensorIndex()) for j in range(sd.InputsLength())]
            outs = [(sd.Outputs(j).Name().decode("utf-8", errors="replace"), sd.Outputs(j).TensorIndex()) for j in range(sd.OutputsLength())]
            sig_defs.append({"signature_key": key, "subgraph_index": sg_idx, "inputs": ins, "outputs": outs})
            print(f"  - {key!r} (subgraph {sg_idx}):")
            print(f"      inputs : {ins}")
            print(f"      outputs: {outs}")

    # Export prep
    weights_fh = None
    weight_cursor = 0
    exported_buffers = {}
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        weights_fh = (export_dir / "weights.bin").open("wb")

    # Subgraphs
    op_hist = Counter()
    dtypes_used = Counter()
    dynamic_tensors = []
    variable_tensors = []
    subgraphs_json = []
    total_const_bytes = 0

    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        sg_name = sg.Name().decode("utf-8", errors="replace") if sg.Name() else f"subgraph_{sg_idx}"
        sg_inputs = [sg.Inputs(i) for i in range(sg.InputsLength())]
        sg_outputs = [sg.Outputs(i) for i in range(sg.OutputsLength())]

        tensors_info = []
        activation_bytes_sum = 0
        for t_idx in range(sg.TensorsLength()):
            t = sg.Tensors(t_idx)
            tname = t.Name().decode("utf-8", errors="replace") if t.Name() else f"tensor_{t_idx}"
            dtype = dtype_names.get(t.Type(), f"TYPE_{t.Type()}")
            dtypes_used[dtype] += 1
            shape = [int(t.Shape(k)) for k in range(t.ShapeLength())]
            shape_sig = (
                [int(t.ShapeSignature(k)) for k in range(t.ShapeSignatureLength())]
                if hasattr(t, "ShapeSignatureLength") and t.ShapeSignatureLength() > 0
                else shape
            )
            is_var = bool(t.IsVariable()) if hasattr(t, "IsVariable") else False
            if is_var:
                variable_tensors.append((sg_idx, t_idx, tname))
            if any(d < 0 for d in shape_sig):
                dynamic_tensors.append((sg_idx, t_idx, tname, shape_sig))

            buf_idx = int(t.Buffer())
            buf_bytes = read_buffer_bytes(model.Buffers(buf_idx)) if buf_idx < model.BuffersLength() else b""
            is_const = len(buf_bytes) > 0
            if is_const:
                total_const_bytes += len(buf_bytes)
            else:
                elems = 1
                for d in shape:
                    elems *= max(1, d)
                activation_bytes_sum += int(elems * DTYPE_BYTES.get(dtype, 4))

            q = t.Quantization()
            quant = None
            if q is not None and (q.ScaleLength() > 0 or q.ZeroPointLength() > 0):
                scales = [float(q.Scale(k)) for k in range(q.ScaleLength())]
                zps = [int(q.ZeroPoint(k)) for k in range(q.ZeroPointLength())]
                qdim = int(q.QuantizedDimension()) if hasattr(q, "QuantizedDimension") else 0
                quant = {"scales": scales, "zero_points": zps, "quantized_dimension": qdim}

            t_rec = {
                "index": t_idx,
                "name": tname,
                "dtype": dtype,
                "shape": shape,
                "shape_signature": shape_sig,
                "is_variable": is_var,
                "buffer_index": buf_idx,
                "const_bytes": len(buf_bytes),
                "quantization": quant,
            }

            if export_dir is not None and is_const:
                if buf_idx not in exported_buffers:
                    pad = (-weight_cursor) & 63  # 64-byte alignment for SIMD/mmap
                    if pad:
                        weights_fh.write(b"\x00" * pad)
                        weight_cursor += pad
                    weights_fh.write(buf_bytes)
                    exported_buffers[buf_idx] = (weight_cursor, len(buf_bytes))
                    weight_cursor += len(buf_bytes)
                off, blen = exported_buffers[buf_idx]
                t_rec["weights_bin_offset"] = off
                t_rec["weights_bin_size"] = blen

            tensors_info.append(t_rec)

        print(f"\n=== Subgraph {sg_idx}: {sg_name!r} | tensors={len(tensors_info)}, ops={sg.OperatorsLength()} ===")
        print(f"  Inputs ({len(sg_inputs)}):")
        for tid in sg_inputs:
            ti = tensors_info[tid]
            print(f"    [{tid:3d}] {ti['name']} | {ti['dtype']} shape={ti['shape']} sig={ti['shape_signature']} quant={_fmt_quant(ti['quantization'])}")
        print(f"  Outputs ({len(sg_outputs)}):")
        for tid in sg_outputs:
            ti = tensors_info[tid]
            print(f"    [{tid:3d}] {ti['name']} | {ti['dtype']} shape={ti['shape']} sig={ti['shape_signature']} quant={_fmt_quant(ti['quantization'])}")
        print(f"  Naive activation sum (unplanned upper bound): {activation_bytes_sum:,} bytes")

        ops_info = []
        print(f"  Operators (showing first {dump_ops}):")
        for op_idx in range(sg.OperatorsLength()):
            op = sg.Operators(op_idx)
            oc = opcodes[op.OpcodeIndex()]
            op_hist[oc["name"]] += 1
            in_ids = [int(op.Inputs(k)) for k in range(op.InputsLength())]
            out_ids = [int(op.Outputs(k)) for k in range(op.OutputsLength())]
            bopts = decode_builtin_options(schema_mod, op.BuiltinOptionsType(), op.BuiltinOptions(), opt_names)
            c_opt_len = op.CustomOptionsLength() if hasattr(op, "CustomOptionsLength") else 0
            ops_info.append({
                "index": op_idx,
                "op": oc["name"],
                "inputs": in_ids,
                "outputs": out_ids,
                "builtin_options": bopts,
                "custom_options_bytes": c_opt_len,
            })
            if op_idx < dump_ops:
                in_shapes = [tensors_info[i]["shape"] if i >= 0 else None for i in in_ids]
                out_shapes = [tensors_info[o]["shape"] if o >= 0 else None for o in out_ids]
                print(f"    #{op_idx:3d} {oc['name']:28s} in={in_ids}{in_shapes} -> out={out_ids}{out_shapes} opts={bopts}")

        subgraphs_json.append({
            "index": sg_idx,
            "name": sg_name,
            "inputs": sg_inputs,
            "outputs": sg_outputs,
            "tensors": tensors_info,
            "operators": ops_info,
        })

    if weights_fh is not None:
        weights_fh.close()

    # Phase 2 C-Portability Audit
    control_flow = [op for op in op_hist if op in ("WHILE", "IF", "CALL_ONCE")]
    var_ops = [op for op in op_hist if "VARIABLE" in op or op == "VAR_HANDLE"]
    print("\n=== Phase 2 Pure-C Engine Audit ===")
    print(f"  Total constant weights: {total_const_bytes:,} bytes ({total_const_bytes / (1024*1024):.2f} MiB)")
    print(f"  Tensor dtypes used   : {dict(dtypes_used)}")
    print(f"  Unique op histogram  : {dict(op_hist.most_common())}")
    print(f"  CUSTOM / Flex ops    : {custom_ops if custom_ops else 'None (GREAT for Phase 2!)'}")
    print(f"  Control-flow ops     : {control_flow if control_flow else 'None'}")
    print(f"  Resource/State ops   : {var_ops if var_ops else 'None'} | Variable tensors: {len(variable_tensors)}")
    print(f"  Dynamic shape tensors: {len(dynamic_tensors)} {dynamic_tensors[:6]}")

    if export_dir is not None:
        graph_doc = {
            "model_file": str(model_path),
            "version": int(model.Version()),
            "description": desc,
            "signature_defs": sig_defs,
            "operator_codes": opcodes,
            "subgraphs": subgraphs_json,
            "c_audit": {
                "total_const_bytes": total_const_bytes,
                "weights_bin_bytes": weight_cursor,
                "op_histogram": dict(op_hist),
                "custom_ops": custom_ops,
                "control_flow_ops": control_flow,
                "variable_ops": var_ops,
                "has_dynamic_shapes": bool(dynamic_tensors),
            },
        }
        (export_dir / "graph.json").write_text(json.dumps(graph_doc, indent=2), encoding="utf-8")
        print(f"\nExported Phase-2 artifacts to {export_dir}/ (graph.json + weights.bin [{weight_cursor:,} bytes])")


def _fmt_quant(q):
    if not q:
        return "none"
    s = q["scales"]
    z = q["zero_points"]
    s_prev = s[:2] if len(s) > 2 else s
    z_prev = z[:2] if len(z) > 2 else z
    return f"scale={s_prev}(n={len(s)}), zp={z_prev}(n={len(z)}), axis={q['quantized_dimension']}"


def run_runtime_test(model_path: Path, resize_specs: list[str]):
    Interpreter = None
    backend_name = None
    for mod_path, cls_name in (
        ("ai_edge_litert.interpreter", "Interpreter"),
        ("tensorflow.lite", "Interpreter"),
        ("tflite_runtime.interpreter", "Interpreter"),
    ):
        try:
            Interpreter = getattr(importlib.import_module(mod_path), cls_name)
            backend_name = mod_path
            break
        except (ImportError, AttributeError):
            continue
    if Interpreter is None:
        print("\n[Runtime Test] Skipped: no TFLite interpreter package installed.")
        return
    if np is None:
        print("\n[Runtime Test] Skipped: numpy is required for dummy tensor test.")
        return

    print(f"\n=== TFLite Runtime Smoke Test ({backend_name}) ===")
    try:
        interp = Interpreter(model_path=str(model_path))
        for spec in resize_specs:
            idx_str, dims_str = spec.split(":", 1)
            dims = [int(x) for x in dims_str.split(",")]
            interp.resize_tensor_input(int(idx_str), dims)
        interp.allocate_tensors()
    except Exception as e:
        print(f"  [FAILED during load/allocate]: {type(e).__name__}: {e}")
        return

    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    for d in in_details:
        arr = np.zeros(d["shape"], dtype=d["dtype"])
        interp.set_tensor(d["index"], arr)
        print(f"  Fed zero input [{d['index']}] {d['name']}: shape={d['shape']} dtype={d['dtype']}")

    t0 = time.perf_counter()
    interp.invoke()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  Invoke OK in {dt_ms:.2f} ms")
    for d in out_details:
        out = interp.get_tensor(d["index"])
        print(f"  Output [{d['index']}] {d['name']}: shape={out.shape} dtype={out.dtype} min={out.min():.5g} max={out.max():.5g}")


def main():
    ap = argparse.ArgumentParser(description="Analyze a .tflite model and export Phase-2 C artifacts.")
    ap.add_argument("model", type=Path, help="Path to .tflite model")
    ap.add_argument("--dump-ops", type=int, default=80, help="Max operators per subgraph to print")
    ap.add_argument("--export-dir", type=Path, default=None, help="Export graph.json and 64B-aligned weights.bin")
    ap.add_argument("--run-test", action="store_true", help="Run TFLite Interpreter smoke test")
    ap.add_argument("--resize", action="append", default=[], help="Resize input tensor, e.g. --resize 0:1,80,100")
    args = ap.parse_args()

    inspect_tflite(args.model, export_dir=args.export_dir, dump_ops=args.dump_ops)
    if args.run_test:
        run_runtime_test(args.model, args.resize)


if __name__ == "__main__":
    main()

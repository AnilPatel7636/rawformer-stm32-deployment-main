#!/usr/bin/env python3
import json
import argparse
import sys
from param_specs import PARAMETERIZED_INPUT_OPS

def decode_int32_buffer(buf):
    vals = []
    for i in range(0, len(buf), 4):
        v = buf[i] | (buf[i+1] << 8) | (buf[i+2] << 16) | (buf[i+3] << 24)
        if v & 0x80000000:
            v -= 1 << 32
        vals.append(v)
    return vals

def try_parameterized_op(idx, op, tensors, buffers, code_map):
    name = code_map.get(op.get("opcode_index", 0), "UNKNOWN")
    spec = PARAMETERIZED_INPUT_OPS.get(name)
    if not spec:
        return None

    inputs = op.get("inputs", [])
    # need at least data + one constant
    if len(inputs) < 1 + len(spec["fields"]):
        return None

    data_idx = inputs[0]
    param_idxs = inputs[1:1+len(spec["fields"])]
    out_idx = op.get("outputs", [None])[0]

    parameters = {}
    for field_name, tidx in zip(spec["fields"], param_idxs):
        buf_idx = tensors[tidx]["buffer"]
        raw = buffers[buf_idx].get("data", [])
        parameters[field_name] = decode_int32_buffer(raw)

    return {
        "op_index":   idx,
        "op_name":    name,
        "parameters": parameters,
        "inputs":     [data_idx],
        "outputs":    [out_idx],
    }

def extract_operator_details(model):
    # build code_map
    code_map = {
        i: code.get("builtin_code", "UNKNOWN")
        for i, code in enumerate(model.get("operator_codes", []))
    }
    sub = model["subgraphs"][0]
    tensors = sub["tensors"]
    buffers = model["buffers"]
    raw_ops = sub["operators"]

    extracted = []
    for idx, op in enumerate(raw_ops):
        # 1) try the “reshape-as-transpose / reverse / tile” path
        custom = try_parameterized_op(idx, op, tensors, buffers, code_map)
        if custom:
            extracted.append(custom)
            continue

        # 2) fallback to builtin_options
        name = code_map.get(op.get("opcode_index", 0), "UNKNOWN")
        extracted.append({
            "op_index":   idx,
            "op_name":    name,
            "parameters": op.get("builtin_options", {}),
            "inputs":     op.get("inputs", []),
            "outputs":    op.get("outputs", []),
        })
    return extracted

def main():
    parser = argparse.ArgumentParser(
        description="Extract operators (with full params) from a TFLite JSON export"
    )
    parser.add_argument("json_path",
                        help="Path to the FlatBuffers JSON export of your .tflite")
    parser.add_argument("-o", "--output", default="extracted_ops.json",
                        help="Where to write the extracted ops JSON")
    args = parser.parse_args()

    # load & extract
    model = json.load(open(args.json_path, "r"))
    ops   = extract_operator_details(model)

    # write out
    with open(args.output, "w") as f:
        json.dump(ops, f, indent=2)
    print(f"✔ Extracted {len(ops)} ops to {args.output}")

    # also dump to stdout if you like
    #print(json.dumps(ops, indent=2))

if __name__ == "__main__":
    main()

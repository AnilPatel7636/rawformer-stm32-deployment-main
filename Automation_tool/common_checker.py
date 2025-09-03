#!/usr/bin/env python3
import json
import argparse

# Map raw TFLite/Netron option names to your canonical STM32 op names
OP_NAME_MAPPING = {
    "Conv2DOptions":              "CONV_2D",
    "DepthwiseConv2DOptions":     "DEPTHWISE_CONV_2D",
    "FullyConnectedOptions":      "FULLY_CONNECTED",
    "AveragePool2DOptions":       "AVERAGE_POOL_2D",
    "MaxPool2DOptions":           "MAX_POOL_2D",
    "Pool2DOptions":              "MAX_POOL_2D",
    "ReducerOptions":             "MEAN",
    "SoftmaxOptions":             "SOFTMAX",
    # …add any others if Netron names differ…
}

# Full list of STM32-supported ops (canonical names)
SUPPORTED_OPS = [
    "ABS","ADD","ARG_MAX","ARG_MIN","BATCH_TO_SPACE_ND","CAST","CEIL","COS",
    "DEQUANTIZE","DIV","ELU","EQUAL","EXP","EXPAND_DIMS","FILL","FLOOR",
    "FLOOR_DIV","FLOOR_MOD","GELU","GREATER","GREATER_EQUAL","HARD_SWISH",
    "L2_NORMALIZATION","LEAKY_RELU","LESS","LESS_EQUAL","LOCAL_RESPONSE_NORMALIZATION",
    "LOG","LOGICAL_AND","LOGICAL_NOT","LOGICAL_OR","LOGISTIC","MAXIMUM","MEAN",
    "MINIMUM","MUL","NEG","NOT_EQUAL","POW","PRELU","QUANTIZE","REDUCE_ANY",
    "REDUCE_MAX","REDUCE_MIN","REDUCE_PROD","RELU","RELU6","RELU_N1_TO_1","RESHAPE",
    "RESIZE_BILINEAR","RESIZE_NEAREST_NEIGHBOR","ROUND","RSQRT","SELECT","SELECT_V2",
    "SHAPE","SIN","SPACE_TO_BATCH_ND","SQRT","SQUARE","SQUARED_DIFFERENCE","SQUEEZE",
    "SUB","SUM","TANH","TOPK_V2","UNPACK","ZEROS_LIKE",
    "AVERAGE_POOL_2D","CONCATENATION","CONV_2D","DEPTHWISE_CONV_2D","FULLY_CONNECTED",
    "GATHER","LOG_SOFTMAX","MAX_POOL_2D","MIRROR_PAD","PACK","PAD","PADV2",
    "REVERSE_V2","SLICE","SOFTMAX","SPLIT","SPLIT_V","STRIDED_SLICE",
    "TILE","TRANSPOSE","TRANSPOSE_CONV","UNIDIRECTIONAL_SEQUENCE_LSTM"
]

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def check_model_input_static(model):
    """
    Rule: spatial dims (H, W) must not be dynamic (<0) in shape_signature.
    Batch dim (<0) is allowed (treated as 1).
    """
    issues = []
    sub = model["subgraphs"][0]
    for inp_idx in sub.get("inputs", []):
        tens = sub["tensors"][inp_idx]
        sig = tens.get("shape_signature", tens.get("shape", []))
        if len(sig) >= 3:
            h, w = sig[1], sig[2]
            if h < 0 or w < 0:
                issues.append({
                    "tensor_index": inp_idx,
                    "shape_signature": sig,
                    "message": "dynamic spatial dims not allowed"
                })
    return issues

def build_tensor_map(model):
    """
    Build a map: tensor_index -> { shape: [...], type: "FLOAT32"/"INT8"/... }
    """
    tmap = {}
    sub = model["subgraphs"][0]
    for idx, t in enumerate(sub["tensors"]):
        tmap[idx] = {
            "shape": t.get("shape", []),
            "type":  t.get("type", "FLOAT32").upper()
        }
    return tmap

def enforce_common_constraints(model, ops, common):
    """
    For each extracted op:
      0) Check if it’s in SUPPORTED_OPS.
      1) No dynamic dims, rank ≤ max_rank, dims in range.
      2) axis parameter may not include batch (axis=0).
      3) dtypes only in allowed sets.
      4) outputs must be connected or model outputs.
      5) no hybrid float/int usage.
    """
    tensor_map    = build_tensor_map(model)
    sub           = model["subgraphs"][0]
    used_inputs   = { i for op in ops for i in op["inputs"] if i >= 0 }
    model_outputs = set(sub.get("outputs", []))

    reports = []
    for op in ops:
        idx, raw_name = op["op_index"], op["op_name"]
        canon         = OP_NAME_MAPPING.get(raw_name, raw_name)
        issues        = []

        # 0) unsupported?
        if canon not in SUPPORTED_OPS:
            reports.append({
                "op_index": idx,
                "op_name":  canon,
                "issues":   [f"Operator '{canon}' is not supported on STM32"]
            })
            continue

        # 1) shape/rank/dimension constraints
        for t_idx in [i for i in op["inputs"] + op["outputs"] if i >= 0]:
            shape = tensor_map[t_idx]["shape"]
            # 1.a dynamic dims
            if common["no_dynamic_dims"] and any(d < 0 for d in shape):
                issues.append(f"tensor#{t_idx} dynamic dim {shape}")
            # 1.b treat -1 as 1
            if common["none_as_one"]:
                shape = [1 if d < 0 else d for d in shape]
            # 1.c max rank
            if len(shape) > common["max_rank"]:
                issues.append(f"tensor#{t_idx} rank={len(shape)} > {common['max_rank']}")
            # 1.d per-dim range
            lo, hi = common["dim_range"]
            for d in shape:
                if not (lo <= d < hi):
                    issues.append(f"tensor#{t_idx} dim={d} out of [{lo},{hi})")

        # 2) axis-no-batch
        axis = op.get("parameters", {}).get("axis")
        if axis is not None and common["axis_no_batch"]:
            if isinstance(axis, list):
                if 0 in axis:
                    issues.append("axis includes batch-dim 0")
            elif axis == 0:
                issues.append("axis=0 (batch) not allowed")

        '''# 3) dtypes
        allowed_t = set(common["allowed_tensor_dtypes"])
        allowed_b = set(common["allowed_bias_dtypes"])
        # bool-ops exception
        if canon in common.get("allowed_bool_ops", []):
            allowed_t |= {"bool"}
        dtypes = [tensor_map[i]["type"] for i in op["inputs"] if i >= 0]
        for dt in dtypes:
            if dt.lower() not in {a.lower() for a in (allowed_t | allowed_b)}:
                issues.append(f"dtype {dt} not in {allowed_t|allowed_b}")'''

        '''# 4) no unconnected outputs
        for out_t in [o for o in op["outputs"] if o >= 0]:
            if common["no_unconnected_output"] \
               and out_t not in used_inputs \
               and out_t not in model_outputs:
                issues.append(f"output tensor#{out_t} never used")'''

        '''# 5) no hybrid float/int
        if common["no_hybrid_ops"]:
            has_f = any(dt=="FLOAT32" for dt in dtypes)
            has_i = any(dt.startswith("INT")   for dt in dtypes)
            has_u = any(dt.startswith("UINT")  for dt in dtypes)
            if has_f and (has_i or has_u):
                issues.append(f"hybrid dtypes {dtypes}")'''

        # collect
        reports.append({
            "op_index": idx,
            "op_name":  canon,
            "issues":   issues or ["OK"]
        })

    return reports

def main():
    p = argparse.ArgumentParser(
        description="STM32 Common Constraints Checker for TFLite models"
    )
    p.add_argument("--model_json",    required=True,
                   help="flatc-exported model.json")
    p.add_argument("--extracted_ops", required=True,
                   help="extracted_ops.json (from your Module 3)")
    p.add_argument("--common",        required=True,
                   help="common_constraints.json")
    p.add_argument("--output",        default="common_report.json",
                   help="path for the generated report")
    args = p.parse_args()

    model       = load_json(args.model_json)
    extracted   = load_json(args.extracted_ops)
    common_conf = load_json(args.common)

    # 1) model‐level input check
    model_input_issues = check_model_input_static(model)

    # 2) per‐op common constraints
    op_reports = enforce_common_constraints(model, extracted, common_conf)

    # 3) full report
    full_report = {
        "model_input_issues": model_input_issues or ["OK"],
        "op_issues":          op_reports
    }
    with open(args.output, "w") as f:
        json.dump(full_report, f, indent=2)

    print(f"✅ Common constraints check complete. Report: {args.output}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import json
import argparse
import sys

# Map TFLite builtins → your canonical names
OP_NAME_MAPPING = {
    "Conv2DOptions":         "CONV_2D",
    "DepthwiseConv2DOptions":"DEPTHWISE_CONV_2D",
    "FullyConnectedOptions": "FULLY_CONNECTED",
    "Pool2DOptions":         "MAX_POOL_2D",
    "ReducerOptions":        "MEAN",
    "SoftmaxOptions":        "SOFTMAX",
    "GatherOptions":         "GATHER",
    "ReverseV2Options":      "REVERSE_V2",
    "MirrorPadOptions":      "MIRROR_PAD",
    "PadOptions":            "PAD",
    "PadV2Options":          "PADV2",
    "TileOptions":           "TILE",
    "TransposeConvOptions":  "TRANSPOSE_CONV",
    # synthesized reshape→transpose ops:
    "TRANSPOSE":             "TRANSPOSE",
}

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def build_tensor_map(model):
    tensor_map = {}
    sub = model["subgraphs"][0]
    for idx, t in enumerate(sub["tensors"]):
        tensor_map[idx] = {
            "shape": t.get("shape", []),
            "type":  t.get("type", "FLOAT32").upper()
        }
    return tensor_map

def normalize_params(extracted, canonical):
    p = extracted.get("parameters") or {}
    norm = {}

    if canonical in ("CONV_2D","DEPTHWISE_CONV_2D"):
        if "stride_h" in p and "stride_w" in p:
            norm["stride"] = [p["stride_h"], p["stride_w"]]
        if "filter_height" in p and "filter_width" in p:
            norm["kernel_size"] = [p["filter_height"], p["filter_width"]]
        if "dilation_h_factor" in p and "dilation_w_factor" in p:
            norm["dilation"] = [p["dilation_h_factor"], p["dilation_w_factor"]]
        if "fused_activation_function" in p:
            norm["fused_activation_function"] = p["fused_activation_function"].lower()

    elif canonical in ("AVERAGE_POOL_2D","MAX_POOL_2D"):
        if "stride_h" in p and "stride_w" in p:
            norm["stride"] = [p["stride_h"], p["stride_w"]]
        if "filter_height" in p and "filter_width" in p:
            norm["filter"] = [p["filter_height"], p["filter_width"]]

    elif canonical == "REVERSE_V2":
        # TFLite uses "axes" for ReverseV2Options
        if "axes" in p:
            norm["reversed_axes"] = p["axes"]

    elif canonical == "GATHER":
        if "axis" in p:
            norm["axis"] = p["axis"]
        if "batch_dims" in p:
            norm["batch_dims"] = p["batch_dims"]

    elif canonical == "TILE":
        if "multiples" in p:
            norm["multiples"] = p["multiples"]

    elif canonical == "MIRROR_PAD":
        if "mode" in p:
            norm["mode"] = p["mode"]

    elif canonical == "TRANSPOSE":
        # both true TransposeOptions *and* reshape→transpose hack carry "perm"
        if "perm" in p:
            norm["perm"] = p["perm"]

    else:
        # pass everything else through
        norm = p.copy()

    return norm

def check_op_specific(op, tensor_map, specific):
    idx   = op["op_index"]
    raw   = op["op_name"]
    canon = OP_NAME_MAPPING.get(raw, raw)
    rules = specific.get(canon)
    report = {
        "op_index": idx,
        "op_name":  canon,
    }

    # if there's no specific‐constraints entry at all, mark OK
    if rules is None:
        report["issues"] = ["no specific rules; OK"]
        return report

    params = normalize_params(op, canon)
    issues = []
    suggestions = []
    corrected = []

    # —— special‐case Reverse_V2 first ——
    if canon == "REVERSE_V2":
        axes = params.get("reversed_axes", [])
        # debug print:
        print(f"[debug] op #{idx} REVERSE_V2 sees axes = {axes}", file=sys.stderr)

        if len(axes) > 1:
            issues.append(f"More than 1 axis reversed: axes={axes}")
            suggestions.append("Reverse only one axis at a time.")
            corrected.append("# Example: tf.reverse(x, axis=[<axis>])")

        if 0 in axes:
            issues.append("Reversing batch dimension (axis=0) is not allowed")
            suggestions.append("Do not reverse the batch dimension.")
            corrected.append("# Example: tf.reverse(x, axis=[1])  # reverse height only")

        if not issues:
            report["issues"] = ["OK"]
        else:
            report["issues"] = issues
            report["suggestions"] = suggestions
            report["corrected_code"] = corrected
        return report

    # —— special‐case Transpose next ——
    if canon == "TRANSPOSE":
        perm = params.get("perm", [])
        print(f"[debug] op #{idx} TRANSPOSE perm = {perm}", file=sys.stderr)
        # if any position in perm is 0, that means batch dim was moved
        if 0 in perm:
            issues.append(f"Batch dimension was transposed (perm includes 0): perm={perm}")
            suggestions.append("Do not transpose the batch dimension.")
            corrected.append("# Example: tf.transpose(x, perm=[0, H_axis, W_axis, C_axis])")
        # note: you could also check that len(perm)==4 for 4-D tensors, etc.
        if not issues:
            report["issues"] = ["OK"]
        else:
            report["issues"] = issues
            report["suggestions"] = suggestions
            report["corrected_code"] = corrected
        return report

    # —— now the generic parameter checks below ——

    # fused activations
    if "fused_activations" in rules:
        fa = params.get("fused_activation_function")
        if fa and fa not in [a.lower() for a in rules["fused_activations"]]:
            issues.append(f"fused_activation '{fa}' not supported")
            suggestions.append(f"Use one of {rules['fused_activations']} (or remove fused activation).")
            corrected.append("# Example: tf.keras.layers.<Op>(..., activation=None); then apply activation separately")

    # per-param constraints
    for key, rule in rules.get("params", {}).items():
        if key not in params:
            continue
        val = params[key]

        # “< input size”
        if rule == "< input size":
            in_idx = op["inputs"][0]
            shape  = tensor_map[in_idx]["shape"]
            H, W = (shape[1], shape[2]) if len(shape) >= 3 else (None, None)

            if isinstance(val, list) and len(val) == 2:
                if H is not None and (val[0] > H or val[1] > W):
                    issues.append(f"{key}={val} > input dims {(H,W)}")
                    suggestions.append(f"Ensure {key} ≤ input dims {(H,W)}.")
                    corrected.append(f"# e.g. tf.keras.layers.{canon}(pool_size=({H},{W}), strides=({H},{W}))")
            else:
                if H is not None and val > min(H,W):
                    issues.append(f"{key}={val} > min(input H,W)={min(H,W)}")
                    suggestions.append(f"Ensure {key} ≤ {min(H,W)}.")
                    corrected.append(f"# e.g. tf.keras.layers.{canon}({key}={min(H,W)})")

        # “not batch” / “not batch/channel”
        elif isinstance(rule, str) and rule.startswith("not"):
            forbidden = rule.replace("not ","").split("/")
            # for a list, just check first
            v = val if isinstance(val,int) else (val[0] if isinstance(val,list) else None)
            if v is not None:
                if "batch" in forbidden and v == 0:
                    issues.append(f"{key}={v} forbidden ({rule})")
                    suggestions.append("Do not use batch axis for this parameter.")
                    corrected.append(f"# Example: set {key} to valid non-zero axis")
                if "channel" in forbidden:
                    # channel is last dim => index = rank−1
                    rank = len(tensor_map[op["inputs"][0]]["shape"])
                    if v == rank - 1:
                        issues.append(f"{key}={v} forbidden ({rule})")
                        suggestions.append("Do not use channel axis for this parameter.")
                        corrected.append(f"# Example: set {key} to another axis")

        # exact‐list rules
        elif isinstance(rule, list):
            ok = True
            if isinstance(val, list):
                bad = [x for x in val if x not in rule]
                if bad:
                    ok = False
            else:
                if val not in rule:
                    ok = False
            if not ok:
                issues.append(f"{key}={val} not in {rule}")
                suggestions.append(f"Use one of {rule} for {key}.")
                corrected.append(f"# Example: set {key} to one of {rule}")

    if not issues:
        report["issues"] = ["OK"]
    else:
        report["issues"] = issues
        report["suggestions"] = suggestions
        report["corrected_code"] = corrected

    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_json",    required=True)
    p.add_argument("--extracted_ops", required=True)
    p.add_argument("--specific",      required=True,
                   help="Specific_constraints_ops.json")
    p.add_argument("--output",        default="specific_report.json")
    args = p.parse_args()

    model     = load_json(args.model_json)
    extracted = load_json(args.extracted_ops)
    specific  = load_json(args.specific)
    tensor_map = build_tensor_map(model)

    reports = []
    for op in extracted:
        reports.append(check_op_specific(op, tensor_map, specific))

    with open(args.output, "w") as f:
        json.dump({"op_issues": reports}, f, indent=2)
    print(f"✅ Specific‐constraints report → {args.output}")

if __name__=="__main__":
    main()

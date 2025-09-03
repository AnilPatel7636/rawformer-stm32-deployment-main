#!/usr/bin/env python3
import argparse
import subprocess
import json
import os
import sys

def run(cmd):
    print("▶", " ".join(cmd))
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.stdout:
        print(res.stdout.decode(), end="")
    if res.stderr:
        print(res.stderr.decode(), file=sys.stderr, end="")

def summarize_issues(json_path, txt_path, key_suggestions, key_corrected):
    """
    Reads a JSON report of the form:
      { "op_issues": [ {op_index, op_name, issues:[...], suggestions:[...], corrected_code:[...]}, … ] }
    and writes out a human‐readable summary only for ops with real violations.
    If none, it deletes txt_path (or never creates it).
    """
    with open(json_path) as f:
        data = json.load(f)
    out_lines = []
    for entry in data.get("op_issues", []):
        # consider 'OK' == no issues
        if entry.get("issues") == ["OK"]:
            continue
        out_lines.append(f"Op #{entry['op_index']}  {entry['op_name']}")
        for issue in entry.get("issues", []):
            out_lines.append(f"  • ISSUE: {issue}")
        for sug in entry.get("suggestions", []):
            out_lines.append(f"    → SUGGESTION: {sug}")
        for cc in entry.get("corrected_code", []):
            out_lines.append(f"    → EXAMPLE: {cc}")
        out_lines.append("")  # blank line between ops

    if out_lines:
        with open(txt_path, "w") as f:
            f.write("\n".join(out_lines))
        print(f"✔ Wrote issues summary to {txt_path}")
    else:
        # nothing to report
        if os.path.exists(txt_path):
            os.remove(txt_path)
        print(f"✔ No issues; skipped {txt_path}")

def main():
    p = argparse.ArgumentParser(description="One-shot STM32-compatibility tool")
    p.add_argument("model", help=".tflite model")
    p.add_argument("--schema",   default="/content/Automation_tool/Automation_tool/schema_correct.fbs",
                   help="FlatBuffers schema .fbs for TFLite")
    p.add_argument("--extract",  default="/content/Automation_tool/Automation_tool/test_extracter.py",
                   help="Your op‐extractor script")
    p.add_argument("--common",   default="/content/Automation_tool/Automation_tool/common_checker.py",
                   help="Your common_constraints checker")
    p.add_argument("--specific", default="/content/Automation_tool/Automation_tool/specific_checker_test.py",
                   help="Your specific_constraints checker")
    p.add_argument("--common_json",   default="/content/Automation_tool/Automation_tool/common_constraints.json")
    p.add_argument("--specific_json", default="/content/Automation_tool/Automation_tool/Specific_constraints_ops.json")
    p.add_argument("--outdir", default="compat_reports",
                   help="Where to put all intermediate + final files")
    args = p.parse_args()

    # prepare output dir
    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.model))[0]

    # 1) FlatBuffers → JSON
    model_json = os.path.join(args.outdir, base + ".json")
    run([
        "flatc", "-t",
        "--strict-json", "--defaults-json",
        args.schema, "--", args.model
    ])
    # flatc by default writes <model>.json in cwd; move it into outdir
    if os.path.exists(base + ".json"):
        os.replace(base + ".json", model_json)
    print(f"✔ Exported TFLite→JSON: {model_json}")

    # 2) Extract ops
    extracted_ops = os.path.join(args.outdir, base + "_ops.json")
    run([
        sys.executable, args.extract,
        model_json,
        "-o", extracted_ops
    ])

    # 3) Common constraints
    common_report = os.path.join(args.outdir, base + "_common_report.json")
    run([
        sys.executable, args.common,
        "--model_json",   model_json,
        "--extracted_ops",extracted_ops,
        "--common",       args.common_json,
        "--output",       common_report
    ])
    # produce plain-text summary
    summarize_issues(common_report,
                    os.path.join(args.outdir, base + "_common_issues.txt"),
                    key_suggestions="suggestions",
                    key_corrected="corrected_code")

    # 4) Specific constraints
    specific_report = os.path.join(args.outdir, base + "_specific_report.json")
    run([
        sys.executable, args.specific,
        "--model_json",    model_json,
        "--extracted_ops", extracted_ops,
        "--specific",      args.specific_json,
        "--output",        specific_report
    ])
    summarize_issues(specific_report,
                    os.path.join(args.outdir, base + "_specific_issues.txt"),
                    key_suggestions="suggestions",
                    key_corrected="corrected_code")

    print("🎉 All done — reports in", args.outdir)

if __name__ == "__main__":
    main()

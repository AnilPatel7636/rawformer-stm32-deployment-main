#!/usr/bin/env python3
import json
import re
import argparse
from pathlib import Path

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def match_suggestions(violation, suggestions_map):
    """
    Given a violation string and a suggestions_map keyed by substrings,
    return list of (message, code) pairs for every matching key.
    """
    v_lower = violation.lower()
    matches = []
    for key, spec in suggestions_map.items():
        if key.lower() in v_lower:
            # Prepare formatting parameters if needed
            params = {}
            # extract axis if needed
            if "{axis}" in spec.get("template", ""):
                # look for e.g. axis=3 or axes=[0,1]
                m = re.search(r"axis(?:es)?\s*=?\s*\[?([0-9, ]+)\]?", violation)
                if m:
                    # pick first axis
                    first = m.group(1).split(',')[0].strip()
                    params["axis"] = first
            # extract tile multiples if template needs them
            if "{m_h}" in spec.get("template", ""):
                # default safe fallback
                params["m_h"] = 1
                params["m_w"] = 1
                params["m_c"] = 1
            code = spec["template"].format(**params)
            matches.append({
                "message": spec["message"],
                "corrected_code": code
            })
    return matches

def build_suggestion_report(report, suggestions_map):
    out = {
        "model_input_suggestions": [],
        "op_suggestions": []
    }

    # 1) Model-level (common_constraints.model_input_issues)
    for mi in report.get("common_constraints", {}).get("model_input_issues", []):
        for issue in mi.get("issues", []):
            sug = match_suggestions(issue, suggestions_map)
            if not sug:
                sug = [{"message": "No suggestion available for this input issue.", "corrected_code": ""}]
            out["model_input_suggestions"].append({
                "tensor_index": mi.get("tensor_index"),
                "shape_signature": mi.get("shape_signature"),
                "issue": issue,
                "suggestions": sug
            })

    # 2) Op-level (specific_constraints.op_issues)
    for section in ("common_constraints", "specific_constraints"):
        for op in report.get(section, {}).get("op_issues", []):
            issues = op.get("issues", [])
            all_matches = []
            for iv in issues:
                all_matches.extend(match_suggestions(iv, suggestions_map))
            if not all_matches:
                all_matches = [{"message": "No applicable suggestion for these issues.", "corrected_code": ""}]
            out["op_suggestions"].append({
                "op_index":   op.get("op_index"),
                "op_name":    op.get("op_name"),
                "section":    section,
                "issues":     issues,
                "suggestions": all_matches
            })

    return out

def main():
    p = argparse.ArgumentParser(
        description="Generate human-readable suggestions from a STM32 compatibility report"
    )
    p.add_argument("--report", 
                   required=True, 
                   help="Path to combined compatibility report JSON")
    p.add_argument("--suggestions", 
                   required=True, 
                   help="Path to suggestions.json (map of violation→message+template)")
    p.add_argument("--output", 
                   default="suggestion_report.json",
                   help="Where to write the suggestions")
    args = p.parse_args()

    report = load_json(args.report)
    suggestions_map = load_json(args.suggestions)

    suggestion_report = build_suggestion_report(report, suggestions_map)

    out_path = Path(args.output)
    with open(out_path, "w") as f:
        json.dump(suggestion_report, f, indent=2)
    print(f"✅ Suggestions written to {out_path}")

if __name__ == "__main__":
    main()

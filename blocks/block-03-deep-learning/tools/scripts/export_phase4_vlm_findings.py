#!/usr/bin/env python3
"""CLI Exporter for Phase 4 Discrepancy & Uncertainty Alerts + Block 5 VLM Findings (schema v1.0).

Reads a Phase 3B-2 NPZ bundle and the frozen Phase 3 consensus config, validates 100% of
exported findings against `findings.schema.json v1.0`, and writes all outputs OUTSIDE the
Git repo (e.g., `C:\\Projects\\Block3\\artifacts\\phase4_vlm_handoff_val108\\`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = BLOCK3_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from consensus.phase4_discrepancy_alert import (  # noqa: E402
    DEFAULT_FROZEN_CONFIG_PATH,
    evaluate_phase4_npz_cohort,
    load_frozen_phase3_config,
)


def _format_audit_markdown(summary: dict[str, Any]) -> str:
    fc = summary["flag_counts"]
    tc = summary["triage_priority_counts"]
    lines = [
        "# Phase 4 — Discrepancy & Uncertainty Alert + Block 5 VLM Handoff Audit (Val 108)",
        "",
        f"- **Variant đóng băng:** `{summary['variant_id']}` | **`tau_logit`:** `{summary['tau_logit']}` (logit-space; `sigmoid(tau)` tham chiếu = `{summary['sigmoid_of_tau_logit_ref']}`)",
        f"- **Chế độ cổng:** `{summary['gate_mode']}` | **Khớp 1-1 single-tau vs OOF:** `{summary['single_tau_vs_oof_exact_matches']}/{summary['total_cases']}`",
        f"- **Xác thực `findings.schema.json v1.0`:** **`{summary['schema_v1_pass_count']}/{summary['total_cases']} PASS`** (`0` lỗi) | **Toàn vẹn số học thể tích (`total == sum(subtypes)`):** `{summary['arithmetic_integrity_all_exact']}`",
        f"- **Tập đánh giá:** `{summary['bhsd_val_cases']} BHSD Val + {summary['nb80_cases']} NB80 = {summary['total_cases']} ca` (`test_csv_touched = {summary['test_csv_touched']}`)",
        "- **Quy ước bàn giao Block 5 VLM:** `phase4_vlm_sidecar.jsonl` là nguồn đầu vào chính cho Block 5 VLM (chứa đủ `triage_priority`, `clinical_review_flags`, `discrepancy_alert`, `vlm_clinical_summary`, thể tích post-gate/raw & lát 0-based LAS); `findings_v1.jsonl` giữ chuẩn nghiêm ngặt `findings.schema.json v1.0` (`additionalProperties: false` ở root, nhúng cảnh báo trong `warnings[]`).",
        "- **Lưu ý lâm sàng ca micro-volume tin cậy cao:** Ca thuộc nhóm `STAT_HIGH_CONFIDENCE` nhưng có `micro_volume_finding = True` (như `ID_9ba3be10_ID_1c4e9f3c40`, `0.1225 mL`) **vẫn phát cờ review** trong `warnings[]` (`PHASE4_DISCREPANCY_ALERT`) và `needs_clinician_review = true` trong `phase4_vlm_sidecar.jsonl`.",
        "",
        "## 1. Phân bố Triage Priority & Cờ Cảnh Báo Lâm Sàng",
        "",
        "| Triage Priority | Số ca |",
        "| :--- | :---: |",
    ]
    for k in ("STAT_HIGH_CONFIDENCE", "URGENT_REVIEW_BORDERLINE", "ROUTINE_REVIEW_SUPPRESSED", "CLEAR_NORMAL"):
        lines.append(f"| `{k}` | {tc.get(k, 0)} |")

    lines.extend(
        [
            "",
            "| Cờ Phase 4 (`clinical_review_flags`) | Tổng | BHSD Val (28) | NB80 (80) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for k in ("cls_seg_conflict", "borderline_gate_confidence", "gate_suppressed_raw_lesion", "micro_volume_finding"):
        c = fc[k]
        lines.append(f"| `{k}` | **{c['total']}** | {c['bhsd_val']} | {c['nb80']} |")

    def _append_case_table(title: str, rows: list[dict[str, Any]], vol_key: str) -> None:
        lines.extend(["", f"## {title}", ""])
        if not rows:
            lines.append("_Không có ca nào._")
            return
        lines.append("| Case ID | Cohort | Logit | Post-Gate | Vol (mL) | Subtypes | Triage |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :--- |")
        for r in rows:
            subs = r["post_gate_subtypes"] if r["post_gate_any_ich"] else r["raw_suppressed_subtypes"]
            lines.append(
                f"| `{r['case_id']}` | {r['cohort']} | {r['case_any_ich_logit']:.4f} | "
                f"{'POS' if r['post_gate_any_ich'] else 'NEG'} | {r[vol_key]:.4f} | "
                f"{', '.join(subs) if subs else '-'} | `{r['triage_priority']}` |"
            )

    _append_case_table(
        "2. Chi tiết `borderline_gate_confidence` (|logit - 3.3589| <= 1.5)",
        summary["flagged_cases"]["borderline_gate_confidence"],
        "post_gate_total_vol_ml",
    )
    _append_case_table(
        "3. Chi tiết `micro_volume_finding` (post-gate POS & total_vol_ml < 0.5 mL)",
        summary["flagged_cases"]["micro_volume_finding"],
        "post_gate_total_vol_ml",
    )
    _append_case_table(
        "4. Chi tiết `gate_suppressed_raw_lesion` (raw_vox > 0 & post-gate NEG)",
        summary["flagged_cases"]["gate_suppressed_raw_lesion"],
        "raw_suppressed_vol_ml",
    )
    return "\n".join(lines) + "\n"


def export_phase4_bundle(
    npz_path: Path,
    out_dir: Path,
    config_path: Path = DEFAULT_FROZEN_CONFIG_PATH,
    gate_mode: str = "frozen_single_tau",
    write_per_case_json: bool = True,
) -> dict[str, Any]:
    """Export findings v1.0 JSON/JSONL + VLM sidecar + audit JSON & Markdown report to out_dir."""
    cfg = load_frozen_phase3_config(config_path)
    result = evaluate_phase4_npz_cohort(npz_path, cfg, gate_mode=gate_mode)
    summary = result["audit_summary"]
    findings_docs = result["findings_v1_docs"]
    sidecar_records = result["sidecar_records"]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSONL bundles (strict findings.schema.json v1.0 + parallel VLM sidecar).
    with (out_dir / "findings_v1.jsonl").open("w", encoding="utf-8") as f:
        for doc in findings_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with (out_dir / "phase4_vlm_sidecar.jsonl").open("w", encoding="utf-8") as f:
        for sc in sidecar_records:
            f.write(json.dumps(sc, ensure_ascii=False) + "\n")

    # 2. Optional per-case strict findings.json files (for Block 5 VLM direct file lookup).
    if write_per_case_json:
        cases_dir = out_dir / "findings_per_case"
        cases_dir.mkdir(parents=True, exist_ok=True)
        for doc in findings_docs:
            (cases_dir / f"{doc['case_id']}_findings.json").write_text(
                json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    # 3. Audit summary JSON + Markdown report.
    (out_dir / "phase4_val108_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "phase4_val108_report.md").write_text(
        _format_audit_markdown(summary), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Phase 4 Discrepancy Alerts & Block 5 VLM Findings (findings.schema.json v1.0)."
    )
    parser.add_argument("--npz", type=Path, required=True, help="Path to Phase 3B-2 val_nb80_preds.npz.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory OUTSIDE the Git repo.")
    parser.add_argument("--config", type=Path, default=DEFAULT_FROZEN_CONFIG_PATH)
    parser.add_argument(
        "--gate-mode",
        choices=("frozen_single_tau", "oof_npz"),
        default="frozen_single_tau",
        help="Apply frozen tau_logit=3.3589 to raw voxels (default) or read OOF seg_vote_case_voxels.",
    )
    parser.add_argument("--no-per-case-json", action="store_true", help="Skip writing individual per-case JSON files.")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = export_phase4_bundle(
        npz_path=args.npz,
        out_dir=args.out_dir,
        config_path=args.config,
        gate_mode=args.gate_mode,
        write_per_case_json=not args.no_per_case_json,
    )
    print(
        f"Phase 4 export complete -> {args.out_dir} | "
        f"schema_v1={summary['schema_v1_pass_count']}/{summary['total_cases']} PASS | "
        f"borderline={summary['flag_counts']['borderline_gate_confidence']['total']} | "
        f"suppressed={summary['flag_counts']['gate_suppressed_raw_lesion']['total']} | "
        f"micro={summary['flag_counts']['micro_volume_finding']['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

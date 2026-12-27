#!/usr/bin/env python3
"""Streaming, auditable pre-model staging of the LendingClub accepted-loan CSV.

No label maturity or modeling split is asserted. Staged data remain private.
Requires Python 3.10+ and PyArrow 21 (tested environment).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

# Provisional candidate variables, not an approved model feature allowlist.
# The true availability of every candidate must still be checked against the data dictionary.
NUMERIC = [
    "loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti",
    "fico_range_low", "fico_range_high", "delinq_2yrs", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "collections_12_mths_ex_med",
    "mths_since_last_major_derog", "annual_inc_joint", "dti_joint", "acc_now_delinq",
    "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim", "acc_open_past_24mths",
    "avg_cur_bal", "bc_open_to_buy", "bc_util", "mort_acc", "pub_rec_bankruptcies",
    "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit",
    "total_il_high_credit_limit",
]
CATEGORICAL = [
    "loan_status", "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "purpose", "application_type", "verification_status_joint",
]
DATE = ["issue_d", "earliest_cr_line"]
RAW_KEEP = ["id", *DATE, "term", *CATEGORICAL, *NUMERIC]
POLICY = {"loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "fico_range_low", "fico_range_high"}
METADATA = {"id", "issue_d", "loan_status", "funded_amnt"}
POST_OUTCOME_PREFIX = ("last_pymnt", "next_pymnt", "last_credit_pull", "last_fico", "out_prncp", "total_pymnt", "total_rec_", "hardship", "settlement", "debt_settlement", "recoveries", "collection_recovery_fee", "pymnt_plan", "deferral_term", "payment_plan_start_date", "orig_projected_additional_accrued_interest")
PRIVACY_EXCLUDE = {"member_id", "emp_title", "desc", "url", "title", "zip_code", "addr_state"}
SCHEMA = pa.schema([
    ("loan_id", pa.int64()), ("issue_date", pa.date32()), ("earliest_credit_line_date", pa.date32()),
    ("term_months", pa.int16()), *[(x, pa.string()) for x in CATEGORICAL],
    *[(x, pa.float64()) for x in NUMERIC], ("resolved_chargeoff_candidate", pa.int8()),
], metadata={
    b"dataset_stage": b"private_pre_model_staging",
    b"target_note": b"provisional terminal status mapping only; no maturity cutoff or event horizon validated",
    b"feature_note": b"not an approved model feature list; timing validation required",
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def trim(a: pa.Array) -> pa.Array:
    a = pc.utf8_trim_whitespace(a)
    return pc.if_else(pc.equal(a, ""), pa.scalar(None, pa.string()), a)


def numeric(a: pa.Array, col: str, bad: Counter) -> pa.Array:
    a = trim(a)
    if col in {"int_rate", "revol_util", "bc_util"}:
        a = pc.replace_substring_regex(a, pattern=r"%$", replacement="")
    is_valid = pc.fill_null(pc.match_substring_regex(a, r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"), False)
    bad[col] += int(pc.sum(pc.cast(pc.and_(pc.is_valid(a), pc.invert(is_valid)), pa.int64())).as_py() or 0)
    parsed = pc.cast(pc.if_else(is_valid, a, pa.scalar(None, pa.string())), pa.float64())
    finite = pc.fill_null(pc.is_finite(parsed), False)
    bad[col] += int(pc.sum(pc.cast(pc.and_(pc.is_valid(parsed), pc.invert(finite)), pa.int64())).as_py() or 0)
    return pc.if_else(finite, parsed, pa.scalar(None, pa.float64()))


def month_date(a: pa.Array, col: str, bad: Counter) -> pa.Array:
    a = trim(a)
    d = pc.cast(pc.strptime(a, format="%b-%Y", unit="s", error_is_null=True), pa.date32())
    bad[col] += int(pc.sum(pc.cast(pc.and_(pc.is_valid(a), pc.is_null(d)), pa.int64())).as_py() or 0)
    return d


def term(a: pa.Array, bad: Counter) -> pa.Array:
    a = trim(a)
    valid = pc.fill_null(pc.match_substring_regex(a, r"^\d{1,3}\s+months?$"), False)
    bad["term"] += int(pc.sum(pc.cast(pc.and_(pc.is_valid(a), pc.invert(valid)), pa.int64())).as_py() or 0)
    digits = pc.replace_substring_regex(a, pattern=r"\s+months?$", replacement="")
    return pc.cast(pc.if_else(valid, digits, pa.scalar(None, pa.string())), pa.int16())


def group_counts(table: pa.Table, tally: Counter) -> None:
    grouped = table.select(["issue_date", "term_months", "loan_status", "loan_id"]).group_by(["issue_date", "term_months", "loan_status"]).aggregate([("loan_id", "count")])
    for row in grouped.to_pylist():
        month = row["issue_date"].isoformat()[:7] if row["issue_date"] else "MISSING"
        tally[(month, row["term_months"], row["loan_status"] or "MISSING")] += row["loan_id_count"]


def column_role(name: str) -> str:
    if name in METADATA:
        return "audit_only_metadata_or_outcome"
    if name in POLICY:
        return "secondary_candidate_policy_or_at_origination_verify_timing"
    if name in RAW_KEEP:
        return "primary_candidate_verify_definition_and_scoring_time"
    if name in PRIVACY_EXCLUDE:
        return "excluded_privacy_or_geographic_proxy"
    if name.startswith(POST_OUTCOME_PREFIX):
        return "excluded_post_origination_or_outcome_leakage_risk"
    return "excluded_from_initial_staging_scope_pending_definition_review"


def run(source: Path, project: Path, expected_sha256: str | None) -> None:
    start = time.monotonic()
    if not source.is_file():
        raise FileNotFoundError(source.name)
    stage = project / "data/processed/accepted_loans_staging.parquet"
    temp = stage.with_suffix(".parquet.partial")
    auditdir = project / "reports/audit"
    stage.parent.mkdir(parents=True, exist_ok=True)
    auditdir.mkdir(parents=True, exist_ok=True)
    if stage.exists() or temp.exists():
        raise FileExistsError("Refusing to overwrite existing staging output")
    digest = sha256(source)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Source checksum changed since integrity check")
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as f:
        columns = next(csv.reader(f))
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate source column names")
    if (missing := set(RAW_KEEP) - set(columns)):
        raise ValueError(f"Missing expected source columns: {sorted(missing)}")
    # Read every source field as a string to audit the complete schema while streaming.
    reader = pacsv.open_csv(str(source),
        read_options=pacsv.ReadOptions(block_size=24 * 1024 * 1024),
        parse_options=pacsv.ParseOptions(newlines_in_values=True, ignore_empty_lines=True),
        convert_options=pacsv.ConvertOptions(column_types={x: pa.string() for x in columns}, strings_can_be_null=True, null_values=[""]))
    missingness = Counter({x: 0 for x in columns})
    parsed_missingness = Counter({x: 0 for x in SCHEMA.names})
    parse_fail = Counter()
    status_vintage = Counter()
    seen_ids: set[int] = set()
    duplicate_ids = 0
    footer_count = 0
    nonloan_patterns = Counter()
    ingested = 0
    retained = 0
    max_buffered_rows = 0
    valid_term_counts = Counter()
    issue_min = issue_max = None
    with pq.ParquetWriter(temp, SCHEMA, compression="zstd", compression_level=3, use_dictionary=True) as writer:
        for n, batch in enumerate(reader, 1):
            ingested += batch.num_rows
            max_buffered_rows = max(max_buffered_rows, batch.num_rows)
            ids = trim(batch.column(batch.schema.get_field_index("id")))
            mask = pc.fill_null(pc.match_substring_regex(ids, r"^\d+$"), False)
            invalid = batch.filter(pc.invert(mask))
            if invalid.num_rows:
                # Only remove recognized summary lines with no loan fields populated.
                invalid_ids = trim(invalid.column(invalid.schema.get_field_index("id")))
                recognized = pc.fill_null(pc.match_substring_regex(invalid_ids, r"^(?:Total amount funded in policy code [12]:|Loans that do not meet the credit policy$)"), False)
                no_loan_fields = all(invalid.column(invalid.schema.get_field_index(c)).null_count == invalid.num_rows for c in columns if c != "id")
                if not pc.all(recognized).as_py() or not no_loan_fields:
                    raise ValueError(f"Encountered {invalid.num_rows} non-loan ID rows not matching the permitted summary-footer rule; inspect format privately before proceeding")
                footer_count += invalid.num_rows
                for entry in invalid_ids.to_pylist():
                    if entry == "Loans that do not meet the credit policy":
                        nonloan_patterns["section_heading"] += 1
                    elif entry.startswith("Total amount funded in policy code 1:"):
                        nonloan_patterns["policy_code_1_summary"] += 1
                    elif entry.startswith("Total amount funded in policy code 2:"):
                        nonloan_patterns["policy_code_2_summary"] += 1
            batch = batch.filter(mask)
            if batch.num_rows == 0:
                continue
            retained += batch.num_rows
            for col, arr in zip(columns, batch.columns):
                missingness[col] += arr.null_count
            get = lambda name: batch.column(batch.schema.get_field_index(name))
            loan_ids = pc.cast(trim(get("id")), pa.int64())
            for lid in loan_ids.to_pylist():
                if lid in seen_ids:
                    duplicate_ids += 1
                else:
                    seen_ids.add(lid)
            issue = month_date(get("issue_d"), "issue_d", parse_fail)
            earliest = month_date(get("earliest_cr_line"), "earliest_cr_line", parse_fail)
            terms = term(get("term"), parse_fail)
            for rec in pc.value_counts(terms).to_pylist():
                valid_term_counts[str(rec["values"])] += rec["counts"]
            mm = pc.min_max(issue).as_py()
            if mm["min"]:
                issue_min = min(issue_min, mm["min"]) if issue_min else mm["min"]
                issue_max = max(issue_max, mm["max"]) if issue_max else mm["max"]
            cats = [trim(get(c)) for c in CATEGORICAL]
            status = cats[0]
            # Candidate *terminal* outcome, NOT a mature-cohort or fixed-horizon target.
            label = pc.if_else(pc.equal(status, "Charged Off"), pa.scalar(1, pa.int8()),
                      pc.if_else(pc.equal(status, "Fully Paid"), pa.scalar(0, pa.int8()), pa.scalar(None, pa.int8())))
            nums = [numeric(get(c), c, parse_fail) for c in NUMERIC]
            tab = pa.Table.from_arrays([loan_ids, issue, earliest, terms, *cats, *nums, label], schema=SCHEMA)
            for name, a in zip(SCHEMA.names, tab.columns):
                parsed_missingness[name] += a.null_count
            group_counts(tab, status_vintage)
            writer.write_table(tab)
            if n % 15 == 0:
                print(f"Progress: {retained:,} loan rows staged", flush=True)
    if not retained or ingested != retained + footer_count:
        raise RuntimeError("Source-to-output count reconciliation failed")
    # Re-read every selected column of every row group. Compare counts, groups, nulls.
    check_rows = 0
    check_groups = Counter()
    check_nulls = Counter({x: 0 for x in SCHEMA.names})
    check_label = Counter()
    pf = pq.ParquetFile(temp)
    if pf.schema_arrow != SCHEMA:
        raise ValueError("Parquet schema differs from expected schema")
    for rb in pf.iter_batches(batch_size=65536):
        check_rows += rb.num_rows
        for col, arr in zip(SCHEMA.names, rb.columns):
            check_nulls[col] += arr.null_count
        group_counts(pa.Table.from_batches([rb]), check_groups)
        for r in pc.value_counts(rb.column(rb.schema.get_field_index("resolved_chargeoff_candidate"))).to_pylist():
            check_label[str(r["values"])] += r["counts"]
    if check_rows != retained or check_groups != status_vintage or check_nulls != parsed_missingness:
        raise RuntimeError("Readback verification failed")
    by_status = Counter()
    for (_, _, status), count in status_vintage.items():
        by_status[status] += count
    if check_label["1"] != by_status["Charged Off"] or check_label["0"] != by_status["Fully Paid"] or sum(check_label.values()) != retained:
        raise RuntimeError("Terminal label reconciliation failed")
    # Atomic promotion only after verification.
    os.replace(temp, stage)
    raw_bytes = source.stat().st_size
    out_bytes = stage.stat().st_size
    summary = {
        "stage": "private_pre_model_staging", "source_file": source.name, "source_sha256": digest,
        "source_gzip_integrity": "verified separately before processing and stream read completed",
        "raw_compressed_bytes": raw_bytes, "source_columns": len(columns),
        "parsed_nonblank_source_records": ingested, "recognized_nonloan_footer_records": footer_count, "recognized_nonloan_record_types": dict(nonloan_patterns),
        "retained_loan_rows": retained, "unique_loan_ids": len(seen_ids), "duplicate_id_occurrences": duplicate_ids,
        "output_file": stage.name, "parquet_columns": len(SCHEMA), "parquet_bytes": out_bytes,
        "parquet_sha256": sha256(stage), "parquet_readback_rows": check_rows,
        "reduction_vs_compressed_source_pct": 100*(1-out_bytes/raw_bytes),
        "issue_month_range": [issue_min.isoformat() if issue_min else None, issue_max.isoformat() if issue_max else None],
        "term_counts": dict(valid_term_counts), "status_counts": dict(by_status.most_common()),
        "candidate_terminal_labels": {"charged_off": check_label["1"], "fully_paid": check_label["0"], "unresolved_or_other": check_label["None"]},
        "parse_failures": {k: v for k,v in sorted(parse_fail.items())},
        "output_null_counts": dict(parsed_missingness), "row_groups": pf.num_row_groups,
        "max_input_batch_rows": max_buffered_rows, "elapsed_seconds": round(time.monotonic()-start, 2),
        "python_version": platform.python_version(), "pyarrow_version": pa.__version__, "codec": "zstd", "compression_level": 3,
        "checks": {"source_hash_matches_expected": digest == expected_sha256 if expected_sha256 else None,
            "source_rows_reconcile": True, "all_nonloan_records_recognized": sum(nonloan_patterns.values()) == footer_count, "full_parquet_readback": True, "schema_match": True,
            "status_vintage_term_reconcile": True, "null_counts_reconcile": True, "terminal_candidate_mapping_reconciles": True,
            "duplicate_id_check": duplicate_ids == 0},
        "limitations": ["Candidate features only: availability and definitions not yet verified against the source data dictionary.",
            "No documented observation cutoff has been established; no maturity/seasoning filter applied.",
            "No final target, chronological split, imputation, scaling or model training performed.",
            "All loan statuses retained for an auditable staging dataset; only Fully Paid and Charged Off receive provisional labels.",
            "Storage reduction combines column selection and Zstandard Parquet encoding; it is not a compression-only comparison.",
            "Raw missingness counts use empty CSV fields parsed as null; whitespace-only selected values are normalized on output.",
            "Loan IDs in private staging exist only for integrity checks; never publish them or use them as predictors.",
            "The candidate terminal cohort is a resolved-only selection, not a population default rate.",
            "Source site terms, official data dictionary and exact observation snapshot date remain to be checked before modeling or publishing."],
    }
    (auditdir / "staging_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (auditdir / "source_schema_missingness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["source_column", "retained", "provisional_role", "raw_null_count", "raw_null_pct"])
        for c in columns:
            w.writerow([c, c in RAW_KEEP, column_role(c), missingness[c], round(100*missingness[c]/retained, 6)])
    with (auditdir / "status_by_vintage_term.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["issue_month", "term_months", "loan_status", "loan_count"])
        for (month, terms, st), count in sorted(status_vintage.items(), key=lambda x: (x[0][0], str(x[0][1]), x[0][2])):
            w.writerow([month, terms, st, count])
    print(json.dumps({k: summary[k] for k in ["retained_loan_rows", "source_columns", "parquet_columns", "raw_compressed_bytes", "parquet_bytes", "reduction_vs_compressed_source_pct", "issue_month_range", "candidate_terminal_labels", "status_counts", "recognized_nonloan_footer_records", "duplicate_id_occurrences", "parse_failures", "elapsed_seconds", "checks"]}, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--expected-sha256")
    args = p.parse_args()
    run(args.source.expanduser().resolve(), args.project.expanduser().resolve(), args.expected_sha256)

if __name__ == "__main__":
    main()

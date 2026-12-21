"""Deterministic recon: profile the user's attached files before any agent runs.

No AI, no cost. Data files are profiled (columns, types, missing values, ranges,
sample rows) rather than pasted. Notes and code are included as text, within
size caps. PDFs are passed to the model as documents.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

DATA_EXT = {".csv", ".tsv", ".tab"}
PANDAS_EXT = {".xlsx", ".xls", ".parquet", ".feather"}
JSON_EXT = {".json", ".jsonl", ".ndjson"}
TEXT_EXT = {
    ".md", ".txt", ".rst", ".py", ".r", ".R", ".jl", ".m", ".ipynb", ".sh", ".toml", ".yaml",
    ".yml", ".cfg", ".ini", ".js", ".ts", ".c", ".cpp", ".h", ".hpp", ".rs", ".go", ".java",
    ".sql", ".tex", ".bib", ".nf", ".smk", ".wdl", ".cwl",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".ipynb_checkpoints", ".mypy_cache", "runs"}
MAX_FILE_CHARS = 40_000
MAX_TEXT_CHARS = 200_000
MAX_PDF_BYTES = 32 * 1024 * 1024
MAX_SCAN_ROWS = 2_000_000
SAMPLE_ROWS = 5
TYPE_SAMPLE = 5_000


@dataclass
class Recon:
    profile: str = ""
    text_context: str = ""
    pdfs: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def gather(paths: list[str | Path]) -> Recon:
    recon = Recon()
    profile_parts: list[str] = []
    text_parts: list[str] = []
    budget = [MAX_TEXT_CHARS]

    for raw in paths:
        p = Path(raw).expanduser()
        if not p.exists():
            recon.warnings.append(f"Context path not found: {p}")
            continue
        if p.is_dir():
            profile_parts.append(_tree(p))
            for f in sorted(_walk(p)):
                _one_file(f, recon, profile_parts, text_parts, budget, in_dir=True)
        else:
            _one_file(p, recon, profile_parts, text_parts, budget, in_dir=False)

    recon.profile = "\n\n".join(profile_parts) or "(no files attached)"
    recon.text_context = "\n\n".join(text_parts)
    return recon


def _walk(root: Path):
    for p in root.rglob("*"):
        if any(part in SKIP_DIRS or part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.is_file():
            yield p


def _one_file(p: Path, recon: Recon, profile_parts: list[str], text_parts: list[str],
              budget: list[int], in_dir: bool) -> None:
    ext = p.suffix.lower()
    try:
        if ext in DATA_EXT:
            profile_parts.append(profile_delimited(p))
        elif ext in PANDAS_EXT:
            profile_parts.append(_profile_with_pandas(p))
        elif ext in JSON_EXT:
            profile_parts.append(profile_json(p))
        elif ext == ".pdf":
            size = p.stat().st_size
            if size > MAX_PDF_BYTES:
                recon.warnings.append(f"{p.name}: PDF over 32 MB, skipped")
            else:
                recon.pdfs.append(p)
                profile_parts.append(f"### {p}\nPDF, {size / 1e6:.1f} MB, attached as a document.")
        elif ext in TEXT_EXT or p.suffix in TEXT_EXT:
            text = p.read_text(errors="replace")
            if ext == ".py":
                outline = _python_outline(text)
                if outline:
                    profile_parts.append(f"### {p}\nPython: {outline}")
            if len(text) > MAX_FILE_CHARS or len(text) > budget[0]:
                note = f"### {p}\n{len(text):,} characters; too large to include in full. First 2,000 characters:\n{text[:2000]}"
                profile_parts.append(note)
            else:
                budget[0] -= len(text)
                text_parts.append(f"=== FILE: {p} ===\n{text}")
        else:
            if not in_dir:
                profile_parts.append(f"### {p}\n{p.stat().st_size:,} bytes, type not profiled.")
    except Exception as exc:  # recon must never crash a run
        recon.warnings.append(f"{p}: could not profile ({exc})")


def _tree(root: Path, max_entries: int = 200) -> str:
    lines = [f"### Directory tree: {root}"]
    count = 0
    for p in sorted(_walk(root)):
        count += 1
        if count > max_entries:
            lines.append("  ... (truncated)")
            break
        lines.append(f"  {p.relative_to(root)}  ({p.stat().st_size:,} B)")
    return "\n".join(lines)


def _python_outline(text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(f"def {node.name}()")
        elif isinstance(node, ast.ClassDef):
            names.append(f"class {node.name}")
    return ", ".join(names[:40])


# ---------------------------------------------------------------- delimited


def _infer(value: str) -> str:
    v = value.strip()
    if v == "" or v.lower() in {"na", "nan", "null", "none", "n/a", "-"}:
        return "missing"
    if v.lower() in {"true", "false"}:
        return "bool"
    try:
        int(v)
        return "int"
    except ValueError:
        pass
    try:
        float(v)
        return "float"
    except ValueError:
        return "str"


def profile_delimited(path: Path) -> str:
    with open(path, newline="", errors="replace") as f:
        head = f.read(64_000)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(head, delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel_tab if path.suffix.lower() in {".tsv", ".tab"} else csv.excel
        reader = csv.reader(f, dialect)
        header = next(reader, None)
        if header is None:
            return f"### {path}\nEmpty file."
        ncol = len(header)
        types: list[dict[str, int]] = [{} for _ in range(ncol)]
        missing = [0] * ncol
        nums: list[list[float]] = [[math.inf, -math.inf, 0.0, 0] for _ in range(ncol)]  # min max sum n
        distinct: list[dict[str, int]] = [{} for _ in range(ncol)]
        samples: list[list[str]] = []
        rows = 0
        ragged = 0
        for row in reader:
            rows += 1
            if rows > MAX_SCAN_ROWS:
                break
            if len(row) != ncol:
                ragged += 1
            if len(samples) < SAMPLE_ROWS:
                samples.append(row)
            for i in range(min(ncol, len(row))):
                v = row[i]
                t = _infer(v) if rows <= TYPE_SAMPLE else None
                if t:
                    types[i][t] = types[i].get(t, 0) + 1
                if v.strip() == "" or v.strip().lower() in {"na", "nan", "null", "none", "n/a"}:
                    missing[i] += 1
                    continue
                try:
                    x = float(v)
                    s = nums[i]
                    s[0], s[1], s[2], s[3] = min(s[0], x), max(s[1], x), s[2] + x, s[3] + 1
                except ValueError:
                    if len(distinct[i]) < 1000:
                        distinct[i][v] = distinct[i].get(v, 0) + 1
    truncated = rows > MAX_SCAN_ROWS
    rows = min(rows, MAX_SCAN_ROWS)
    lines = [
        f"### {path}",
        f"Delimited ({repr(dialect.delimiter)}), {rows:,} data rows{' (scan truncated)' if truncated else ''}, {ncol} columns"
        + (f", {ragged} rows with wrong column count" if ragged else ""),
        "| column | type | missing | summary |",
        "|---|---|---|---|",
    ]
    for i, name in enumerate(header):
        t = {k: v for k, v in types[i].items() if k != "missing"}
        if "int" in t and "float" in t:  # integers mixed with decimals are just floats
            t["float"] += t.pop("int")
        kind = max(t, key=t.get) if t else "empty"
        if len(t) > 1:
            kind += " (mixed: " + ", ".join(sorted(t)) + ")"
        miss = f"{missing[i] / rows:.1%}" if rows else "-"
        s = nums[i]
        if s[3]:
            summary = f"min {s[0]:.4g}, max {s[1]:.4g}, mean {s[2] / s[3]:.4g}"
        elif distinct[i]:
            top = sorted(distinct[i].items(), key=lambda kv: -kv[1])[:5]
            more = "+" if len(distinct[i]) >= 1000 else ""
            summary = f"{len(distinct[i])}{more} distinct; top: " + ", ".join(f"{k!r}×{v}" for k, v in top)
        else:
            summary = "-"
        lines.append(f"| {name} | {kind} | {miss} | {summary} |")
    lines.append("Sample rows:")
    lines.append(" | ".join(header))
    lines.extend(" | ".join(r) for r in samples)
    return "\n".join(lines)


def _profile_with_pandas(path: Path) -> str:
    try:
        import pandas as pd  # optional dependency
    except ImportError:
        return f"### {path}\n{path.stat().st_size:,} bytes. Install pandas (pip install 'planning-council[data]') to profile this format."
    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
    elif path.suffix.lower() == ".parquet":
        sheets = {"data": pd.read_parquet(path)}
    else:
        sheets = {"data": pd.read_feather(path)}
    parts = [f"### {path}"]
    for name, df in sheets.items():
        parts.append(f"Sheet/table '{name}': {len(df):,} rows × {df.shape[1]} columns")
        parts.append("| column | dtype | missing | summary |\n|---|---|---|---|")
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s) and s.notna().any():
                summary = f"min {s.min():.4g}, max {s.max():.4g}, mean {s.mean():.4g}"
            else:
                summary = f"{s.nunique()} distinct"
            parts.append(f"| {col} | {s.dtype} | {s.isna().mean():.1%} | {summary} |")
        parts.append("Sample rows:\n" + df.head(SAMPLE_ROWS).to_string())
    return "\n".join(parts)


# ---------------------------------------------------------------- json


def _outline(value, depth: int = 0, max_depth: int = 3) -> str:
    pad = "  " * depth
    if isinstance(value, dict):
        if depth >= max_depth:
            return f"object({len(value)} keys)"
        inner = [f"{pad}  {k}: {_outline(v, depth + 1, max_depth)}" for k, v in list(value.items())[:30]]
        return "{\n" + "\n".join(inner) + f"\n{pad}}}"
    if isinstance(value, list):
        if not value:
            return "[] (empty)"
        return f"list[{len(value)}] of " + _outline(value[0], depth, max_depth)
    return type(value).__name__


def profile_json(path: Path) -> str:
    size = path.stat().st_size
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        records = []
        n = 0
        with open(path, errors="replace") as f:
            for line in f:
                if line.strip():
                    n += 1
                    if len(records) < 200:
                        records.append(json.loads(line))
        return f"### {path}\nJSON lines, {n:,} records. First record structure:\n{_outline(records[0]) if records else '(empty)'}"
    if size > 50_000_000:
        return f"### {path}\nJSON, {size / 1e6:.0f} MB, too large to profile."
    with open(path, errors="replace") as f:
        data = json.load(f)
    return f"### {path}\nJSON, {size:,} bytes. Structure:\n{_outline(data)}"

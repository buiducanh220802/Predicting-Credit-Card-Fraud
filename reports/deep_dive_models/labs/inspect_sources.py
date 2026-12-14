"""Đọc nguồn phục vụ bước kiểm kê; không import hay chạy mã huấn luyện.

Chạy bằng Python chuẩn, không cần cài thư viện. Chỉ ghi trong thư mục mới
reports/deep_dive_models/. Các cell đánh số từ 1, tính cả Markdown.
"""

from pathlib import Path
import ast
import hashlib
import json
import zipfile


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/deep_dive_models"
SRC = ROOT / "outputs/v3_to_v51_lineage_20261213/sources"
DOWNLOADS = Path("C:/Users/ADMIN/Downloads")
RESEARCH = DOWNLOADS / "research_v3.zip"
RELEASE = DOWNLOADS / "S6E11_Three_Submitted_Solutions_Archive.zip"
NOTEBOOKS = {
    "V1": SRC / "V1_Frozen_original.ipynb",
    "V3": SRC / "V3_Research_archived_as_V2_original.ipynb",
    "V51": ROOT / "references/V5_01_Full_Refit.ipynb",
    "baseline00": ROOT / "notebooks/00_GM80_V51_20.ipynb",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    dest = OUT / "evidence/source_views"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {"cell_numbering": "1-based, including Markdown", "notebooks": {}, "archive_scripts": {}, "archive_members": {}}
    for name, path in NOTEBOOKS.items():
        raw = path.read_bytes()
        nb = json.loads(raw)
        lines = []
        cells = []
        for i, cell in enumerate(nb["cells"]):
            source = "".join(cell.get("source", []))
            record = {"cell1": i + 1, "cell0": i, "type": cell["cell_type"], "line_count": len(source.splitlines())}
            if cell["cell_type"] == "code":
                ast.parse(source, filename=f"{path.name}:cell{i+1}")
                lines.append(f"# ===== {name} | notebook cell {i+1} (index {i}) =====")
                record["view_start_line"] = len(lines) + 1
                lines.extend(source.splitlines())
                lines.append("")
            cells.append(record)
        target = dest / f"{name}_code.py"
        target.write_text("\n".join(lines) + "\n", encoding="utf8")
        manifest["notebooks"][name] = {"source": str(path), "sha256": sha(raw), "bytes": len(raw), "view": str(target), "cells": cells}

    with zipfile.ZipFile(RESEARCH) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            manifest["archive_members"][info.filename] = {"bytes": info.file_size}
            if info.filename.startswith("research_v3/scripts/") and info.filename.endswith(".py"):
                raw = z.read(info)
                ast.parse(raw.decode("utf-8-sig"), filename=info.filename)
                target = dest / Path(info.filename).name
                target.write_bytes(raw)
                manifest["archive_scripts"][info.filename] = {"sha256": sha(raw), "bytes": len(raw), "copy": str(target)}
        for member in ["research_v3/logs/experiments.jsonl", "research_v3/checkpoints/winning_tree_fe_flags.json", "research_v3/checkpoints/v3_final_artifacts/v3_manifest.json"]:
            raw = z.read(member)
            target = dest / Path(member).name
            target.write_bytes(raw)
            manifest["archive_scripts"][member] = {"sha256": sha(raw), "bytes": len(raw), "copy": str(target)}

    with zipfile.ZipFile(RELEASE) as z:
        exact = {}
        for name in ["V1", "V3"]:
            expected = NOTEBOOKS[name].read_bytes()
            candidates = [x for x in z.namelist() if x.endswith(".ipynb") and ("/V1/" if name == "V1" else "/V2/") in x]
            exact[name] = [x for x in candidates if z.read(x) == expected]
            if len(exact[name]) != 1:
                raise AssertionError((name, exact[name]))
        manifest["notebook_release_byte_matches"] = exact

    path = OUT / "evidence/source_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"status": "PASS", "source_manifest": str(path), "notebooks_parsed_only": list(NOTEBOOKS), "archive_scripts_copied_not_run": len(manifest["archive_scripts"]), "release_byte_matches": exact}, ensure_ascii=False))


if __name__ == "__main__":
    main()

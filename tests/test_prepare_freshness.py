import csv
import importlib.util
import struct
import zlib
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_freshness_dataset.py"
spec = importlib.util.spec_from_file_location("prepare_freshness_dataset", SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def save(path: Path, color, fmt="JPEG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 20), color).save(path, fmt)
    return path


def png_with_bad_idat_crc(path: Path):
    save(path, (1, 2, 3), "PNG")
    data = bytearray(path.read_bytes())
    pos = data.index(b"IDAT")
    length = struct.unpack(">I", data[pos - 4:pos])[0]
    crc_pos = pos + 4 + length
    data[crc_pos:crc_pos + 4] = struct.pack(">I", zlib.crc32(b"x") & 0xFFFFFFFF)
    path.write_bytes(bytes(data))


def run(tmp_path, *extra, out="out"):
    argv = ["--input-dir", str(tmp_path / "in"), "--output-dir", str(tmp_path / out), "--source", "t", *extra]
    code = prep.main(argv)
    with (tmp_path / out / "manifest.csv").open(encoding="utf-8") as stream:
        return code, list(csv.DictReader(stream))


def by_status(rows, status):
    return [r for r in rows if r["status"] == status]


def test_organizes_and_records_source_path(tmp_path):
    save(tmp_path / "in/apple/fresh/a.JPG", (255, 0, 0))
    save(tmp_path / "in/rotten_banana/b.jpg", (0, 255, 0))
    save(tmp_path / "in/tomato/Semi-Fresh/c.png", (0, 0, 255), "PNG")
    _, rows = run(tmp_path)
    accepted = {r["source_path"]: r for r in by_status(rows, "accepted")}
    assert accepted["apple/fresh/a.JPG"]["image_path"].startswith("produto_fresco/apple/")
    assert accepted["rotten_banana/b.jpg"]["image_path"].startswith("produto_estragado/banana/")
    assert accepted["tomato/Semi-Fresh/c.png"]["label"] == "produto_estragado"
    assert (tmp_path / "out" / accepted["apple/fresh/a.JPG"]["image_path"]).suffix == ".jpg"


def test_png_with_bad_crc_is_corrupt_not_a_crash(tmp_path):
    png_with_bad_idat_crc(tmp_path / "in/apple/fresh/bad.png")
    save(tmp_path / "in/apple/fresh/ok.jpg", (9, 9, 9))
    (tmp_path / "in/apple/fresh/text.jpg").write_text("not an image")
    code, rows = run(tmp_path)
    assert code == 0
    corrupt = by_status(rows, "corrupt")
    assert {r["source_path"] for r in corrupt} == {"apple/fresh/bad.png", "apple/fresh/text.jpg"}
    assert all(r["image_path"] == "" and r["notes"] for r in corrupt)
    assert len(by_status(rows, "accepted")) == 1


def test_duplicate_records_origin_and_flags_label_conflict(tmp_path):
    first = save(tmp_path / "in/apple/fresh/a2.JPG", (10, 20, 30))
    same = tmp_path / "in/apple/fresh/copy.jpg"
    same.write_bytes(first.read_bytes())
    conflict = tmp_path / "in/tomato/rotten/copy.jpg"
    conflict.parent.mkdir(parents=True)
    conflict.write_bytes(first.read_bytes())
    _, rows = run(tmp_path)
    dups = {r["source_path"]: r for r in by_status(rows, "duplicate")}
    assert len(by_status(rows, "accepted")) == 1
    assert "CONFLITO" not in dups["apple/fresh/copy.jpg"]["notes"]
    assert "apple/fresh/a2.JPG" in dups["apple/fresh/copy.jpg"]["notes"]
    assert "CONFLITO" in dups["tomato/rotten/copy.jpg"]["notes"]


def test_jfif_is_accepted_and_stored_as_jpg(tmp_path):
    save(tmp_path / "in/apple/fresh/photo.jfif", (5, 5, 5))
    _, rows = run(tmp_path)
    (row,) = by_status(rows, "accepted")
    assert row["image_path"].endswith(".jpg")


def test_label_then_product_layout_keeps_product(tmp_path):
    save(tmp_path / "in/fresh/kiwi/k1.jpg", (1, 1, 1))
    _, rows = run(tmp_path)
    (row,) = by_status(rows, "accepted")
    assert row["product"] == "kiwi"


def test_refuses_non_empty_output_and_clean_discards_previous_run(tmp_path):
    img = save(tmp_path / "in/apple/fresh/a.jpg", (7, 7, 7))
    run(tmp_path)
    with pytest.raises(SystemExit):
        run(tmp_path)
    # label corrected: the old copy must not survive under the old class
    moved = tmp_path / "in/apple/rotten/a.jpg"
    moved.parent.mkdir(parents=True)
    img.rename(moved)
    _, rows = run(tmp_path, "--clean")
    files = {p.relative_to(tmp_path / "out").parts[0] for p in (tmp_path / "out").rglob("*.jpg")}
    assert files == {"produto_estragado"}
    assert len(by_status(rows, "accepted")) == 1


def test_clean_refuses_to_delete_unknown_items(tmp_path):
    save(tmp_path / "in/apple/fresh/a.jpg", (7, 7, 7))
    (tmp_path / "out").mkdir()
    (tmp_path / "out/important.txt").write_text("keep")
    with pytest.raises(SystemExit):
        run(tmp_path, "--clean")
    assert (tmp_path / "out/important.txt").exists()


def test_rejects_input_inside_output(tmp_path):
    save(tmp_path / "out/in/apple/fresh/a.jpg", (7, 7, 7))
    with pytest.raises(SystemExit):
        prep.main(["--input-dir", str(tmp_path / "out/in"), "--output-dir", str(tmp_path / "out"),
                   "--source", "t", "--clean"])
    assert (tmp_path / "out/in/apple/fresh/a.jpg").exists()

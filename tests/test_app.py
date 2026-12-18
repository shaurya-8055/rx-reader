import importlib.util
import subprocess
from pathlib import Path

import pytest

from rxreader.catalog import Catalog, load_catalog
from rxreader.extract import Extraction
from rxreader.schema import Prescription, RxLine

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("rx_app", ROOT / "app" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)  # must not start a server or contact llama.cpp

CAT = Catalog(load_catalog(ROOT / "tests" / "fixtures" / "catalog.csv"))


def _fake(conf=None):
    def extract(image):
        assert image.exists()
        return Extraction(Prescription(lines=[RxLine(drug="Dolo", strength="650", dose_pattern="1-0-1", duration_days=5)]), conf, 0.0, 0.0)
    return extract


def test_app_handler_deletes_upload(tmp_path):
    img = tmp_path / "up.png"
    img.write_bytes(b"x")
    rows = app.handle(str(img), extract=_fake([0.9]), catalog=CAT, tau=0.5)
    assert not img.exists()
    assert len(rows) == 1 and rows[0][0] == "Dolo" and rows[0][1] == "Dolo 650" and rows[0][4] == "auto"
    assert rows[0][6] == "Paracip 650 ₹24.00"  # cheaper substitute priced in rupees


def test_app_handler_deletes_upload_on_error(tmp_path):
    img = tmp_path / "up.png"
    img.write_bytes(b"x")

    def boom(image):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        app.handle(str(img), extract=boom, catalog=CAT, tau=0.5)
    assert not img.exists()


def test_tau_unset_means_nothing_auto(tmp_path, monkeypatch):
    monkeypatch.delenv("RX_TAU", raising=False)
    assert app.get_tau() == float("inf")
    img = tmp_path / "up.png"
    img.write_bytes(b"x")
    rows = app.handle(str(img), extract=_fake(None), catalog=CAT)
    assert rows and all(r[4] == "review" for r in rows)


def test_banner():
    assert app.BANNER == "Demo only. Not medical advice. Every order is checked by a pharmacist."


def test_export_gguf_arch_check_fails(tmp_path):
    (tmp_path / "convert_hf_to_gguf.py").write_text("# no qwen here\n")
    r = subprocess.run(
        ["bash", str(ROOT / "scripts" / "export_gguf.sh"), "adapter", str(tmp_path / "out")],
        env={"PATH": "/usr/bin:/bin", "LLAMA_CPP_DIR": str(tmp_path)}, capture_output=True, text=True,
    )
    assert r.returncode != 0 and "Qwen3VLForConditionalGeneration" in r.stderr


def test_export_gguf_syntax():
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "export_gguf.sh")]).returncode == 0
    assert subprocess.run(["bash", "-n", str(ROOT / "app" / "start.sh")]).returncode == 0

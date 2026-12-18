import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "prepublish_check.sh"
AT = "@"  # addresses are built at runtime so this file passes the check itself
GIT = ["git", "-c", "user.name=x", "-c", "user.email=x@users.noreply.github.com"]


def _git(repo, *args):
    subprocess.run([*GIT, *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path, files):
    _git(tmp_path, "init", "-q")
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "c")
    return tmp_path


def _check(repo):
    return subprocess.run(["bash", str(SCRIPT)], cwd=repo, capture_output=True, text=True)


def test_clean_repo_passes(tmp_path):
    r = _check(_repo(tmp_path, {"a.txt": "hello", "assets/L.txt": "info" + AT + "fonts.example.com"}))
    assert r.returncode == 0 and "prepublish: ok" in r.stdout


def test_deleted_gold_file_still_in_history(tmp_path):
    _repo(tmp_path, {"data/gold/a.json": "{}"})
    _git(tmp_path, "rm", "-q", "data/gold/a.json")
    _git(tmp_path, "commit", "-qm", "rm")
    r = _check(tmp_path)
    assert r.returncode == 1 and "data/gold/a.json" in r.stdout + r.stderr


def test_image_is_flagged(tmp_path):
    r = _check(_repo(tmp_path, {"x/Scan.JPG": "x"}))
    assert r.returncode == 1 and "Scan.JPG" in r.stdout


def test_hf_token_is_flagged_but_not_printed(tmp_path):
    token = "hf_" + "a" * 34
    r = _check(_repo(tmp_path, {"k.txt": token}))
    assert r.returncode == 1 and "k.txt" in r.stdout and token not in r.stdout + r.stderr


def test_email_is_flagged(tmp_path):
    r = _check(_repo(tmp_path, {"n.txt": "mail someone" + AT + "gmail.com"}))
    assert r.returncode == 1 and "n.txt" in r.stdout


def test_bad_revision_exits_2(tmp_path):
    _repo(tmp_path, {"a.txt": "x"})
    r = subprocess.run(["bash", str(SCRIPT), "nope"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 2 and "bad revision" in r.stderr


def test_non_ascii_image_is_flagged(tmp_path):
    r = _check(_repo(tmp_path, {"p\u00e4rchi.jpg": "x"}))
    assert r.returncode == 1 and "p\u00e4rchi.jpg" in r.stdout


def test_non_ascii_gold_file_is_flagged(tmp_path):
    r = _check(_repo(tmp_path, {"data/gold/\u00e9.json": "{}"}))
    assert r.returncode == 1 and "data/gold/\u00e9.json" in r.stdout


def test_merge_only_files_are_flagged(tmp_path):
    _repo(tmp_path, {"a.txt": "x"})
    _git(tmp_path, "checkout", "-q", "-b", "side")
    (tmp_path / "b.txt").write_text("b")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "side")
    _git(tmp_path, "checkout", "-q", "-")
    (tmp_path / "c.txt").write_text("c")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "main")
    _git(tmp_path, "merge", "-q", "--no-ff", "--no-commit", "side")
    (tmp_path / "preds").mkdir()
    (tmp_path / "preds" / "x.jsonl").write_text("{}")
    (tmp_path / "m.png").write_text("x")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "merge")
    r = _check(tmp_path)
    assert r.returncode == 1 and "preds/x.jsonl" in r.stdout and "m.png" in r.stdout

import json
import zipfile
from research.evidence import sha256,archive_run

def test_hash_and_bundle(tmp_path):
    r=tmp_path/"run";r.mkdir()
    (r/"run.json").write_text('{"returncode":0}')
    (r/"full.log").write_text("ok")
    digest=sha256(r/"full.log")
    assert len(digest)==64
    dest=tmp_path/"bundle.zip"
    archive_run(r,dest)
    with zipfile.ZipFile(dest) as z:
        assert set(z.namelist())=={"run.json","full.log"}


def test_package_multi_run_suite(tmp_path):
    root = tmp_path / "suite"
    child = root / "fold_3_seed10"
    child.mkdir(parents=True)
    (root / "protocol.json").write_text('{"folds":[3,10]}')
    (child / "run.json").write_text('{"returncode":0}')
    (child / "full.log").write_text("trained")
    archive = tmp_path / "suite.zip"
    archive_run(root, archive)
    with zipfile.ZipFile(archive) as z:
        assert "protocol.json" in z.namelist()
        assert "fold_3_seed10/run.json" in z.namelist()


def test_empty_run_dir_rejected(tmp_path):
    import pytest
    root = tmp_path / "empty"
    root.mkdir()
    with pytest.raises(ValueError):
        archive_run(root, tmp_path / "wrong.zip")

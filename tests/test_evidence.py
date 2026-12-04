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

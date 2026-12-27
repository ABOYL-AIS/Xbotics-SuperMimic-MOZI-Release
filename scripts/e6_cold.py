"""Include the four reselected E5 policies without altering any E5 archive."""
import io
import json
from pathlib import Path
import sys
import tarfile

from e2_cold import clean, main, sha
from e6_rules import OLD


def backup(root):
    main(root)
    old = root/"reselect/evaluation"
    lock = old/"reselect_locked.sha256"
    assert sha(lock) == sha(root/"report/reselect_locked.sha256")
    with (root/"report/git_commit.txt").open("a") as manifest:
        for key in OLD:
            sel = old/key/"selection.json"
            assert f"{sha(sel)}  {key}/selection.json" in lock.read_text().splitlines()
            pick = json.loads(sel.read_text())["selected"]
            ck = root.parent/f"e5/{key}/train/checkpoints/iter{pick['step']}"
            assert sha(ck/"policy.onnx") == pick["sha256"]
            path = root/f"cold/Reselect-{key}.tar"
            files = (sel,lock,ck/"policy.onnx",ck/"sha256.txt")
            with tarfile.open(path,"x") as tar:
                for p in files:
                    data = clean(p.name,p.read_bytes())
                    info = tarfile.TarInfo(p.name)
                    info.size = len(data)
                    tar.addfile(info,io.BytesIO(data))
            with tarfile.open(path) as tar:
                assert all(tar.extractfile(p.name).read()==p.read_bytes() for p in files)
            print(f"{path.name}={sha(path)}",file=manifest)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    backup(Path(sys.argv[1]))

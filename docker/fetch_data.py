"""Download the authors' public data set (NeRF snapshots and camera files), all or selected objects."""
import os
import sys

import gdown

FOLDER = "1pNuiV0qzxnzdXVDubmjL20QCAzvZLrGu"


def main():
    wanted = sys.argv[1].split()
    out = os.path.join(os.environ.get("WORK", "/work"), "data")
    if wanted != ["all"] and all(
            os.path.isfile(os.path.join(out, o, n)) for o in wanted for n in ("base.ingp", "base_cam.json")):
        print("[fetch] data already present")
        return 0
    for entry in gdown.download_folder(id=FOLDER, output=out + "/", skip_download=True, quiet=True):
        name = entry.path.split("/")[0]
        target = os.path.join(out, entry.path)
        if (wanted == ["all"] or name in wanted) and not os.path.isfile(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            try:
                gdown.download(id=entry.id, output=target, quiet=True)
            except gdown.exceptions.FileURLRetrievalError:
                print(f"[fetch] Google Drive refused {entry.path} (often a download limit). Download it in a browser from\n"
                      f"[fetch] https://drive.google.com/drive/folders/{FOLDER} and put it in out/data/{entry.path}")
                return 1
            print("[fetch]", entry.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

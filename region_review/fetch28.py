"""Download provider archives only. Does not inspect any masks."""
from pathlib import Path
import sys
import hashlib
from zipfile import ZipFile
from collections import Counter
import fetch27

SOURCES = {
    "liu": ("https://zenodo.org/records/17335521/files/Dataset.zip?download=1",819936865,None),
    "laser": ("https://zenodo.org/records/23489155/files/CVM_link_crack_density_dataset_v1.zip?download=1",140584234,None),
    "seg": ("https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip",None,None)
}
CHECKSUM = {"liu":"a66b754675da8cb04928aefec76a72be","laser":"20b1f115555c55f181ac96f39515fb18"}

def inventory(name):
    fetch27.SOURCES.update(SOURCES)
    p=fetch27.fetch(name)
    if name in CHECKSUM:
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"md5").hexdigest()==CHECKSUM[name]
    with ZipFile(p) as f:
        files = f.namelist()
        assert len(files)==len(set(files))
        print(name,len(files),Counter(Path(x).suffix for x in files).most_common(9),files[0],files[-1])
    Path("sources",name+".list").write_text("\n".join(files)+"\n",encoding="utf8")

if __name__=="__main__":
    for k in sys.argv[1:]:
        inventory(k)

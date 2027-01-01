"""Restore the exact evaluated photo set from provider archives and released manifests."""
from pathlib import Path
import argparse,shutil
import numpy as np
from PIL import Image
from final_sources import ORDER,Source
from point_checks.files import verify,read,array_digest,digest
from point_checks.history import color_key


def create(replay,out):
    seal=replay/"photo28_seal.json"
    index=read(seal)
    for k in ORDER:
        manifest=replay/"num28"/(k+"_index.json")
        verify(manifest,index[k])
        data=read(manifest)
        test=data["rows"];all_rows=test+data["excluded"]
        target=out/k
        target.mkdir(exist_ok=True,parents=True)
        assert not (target/"rgb.npy").exists()and not(target/"index.json").exists()
        with Source(Path("sources"),k)as src:
            candidates=src.pairs()+src.excluded
            def pairs(rows):return sorted((q["image"],q["label"],q["family"]) for q in rows)
            assert pairs(candidates)==pairs(all_rows)
            rgb=np.empty((len(test),256,256,3),dtype="u1")
            for i,row in enumerate(test):
                im=src.photo(row)
                assert im.size==(row["w"],row["h"])
                assert color_key(im)==row["uid"]and digest(im.tobytes())==row["rgb"]
                rgb[i]=np.asarray(im.resize((256,256),Image.Resampling.BILINEAR))
                assert array_digest(rgb[i])==row["grid"]
            assert array_digest(rgb)==data["grid"]
            np.save(target/"rgb.npy",rgb)
            shutil.copyfile(manifest,target/"index.json")
            print(k,len(test),array_digest(rgb),flush=True)
    shutil.copyfile(seal,out/"photo_seal.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    p.add_argument("--out",type=Path,default=Path("surveys"))
    args=p.parse_args()
    create(args.replay,args.out)

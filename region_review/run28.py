"""Use only frozen states, never any target training."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from point_checks import checks,priors,fit,inventory
from point_checks.files import save,read,file_sha,verify
from point_checks.design import Plan
from final_sources import Source,ORDER

root=Path("surveys")
DATA=Path("common_mask/../data")


def plans(panel):
    for d in range(3):
        a=Plan(128,d)
        yield a.tag(),"prior",a


def main(a):
    panels=a.panels or ORDER
    checks.plans=plans
    if a.action=="verify":
        for entry in Path("common_mask/frozen.sha256").read_text().splitlines()[:8]:
            code,name=entry.split()
            verify(Path("common_mask")/name,code)
    if a.action=="seg_lock":
        save(root/"photo_seal.json",{"seg":file_sha(root/"seg/index.json")})
    if a.action=="prior":
        priors.build(root,panels,Path("common_mask/reference/U-MiT_best_val.pth"),None,"cuda","prior")
    if a.action=="sites":
        for k in panels:
            checks.pack_sites(root,k)
    if a.action=="answers":
        checks.Archive=lambda p,k,verify:Source(p,k,verify)
        for k in panels:
            checks.answer(root,k,Path("sources"))
    if a.action in ("seal_sites","seal_answers"):
        checks.make_seal(root,a.action[5:],panels)
    if a.action=="predict":
        import infer_pair as mod
        mod.ORDER=ORDER
        mod.MODEL=DATA
        mod.inference(SimpleNamespace(shards=a.shards,shard=a.shard,panels=panels,draws=a.draws,stop=0))
    if a.action=="seal_predict":
        import infer_pair as mod
        mod.ORDER=ORDER
        mod.seal()
    if a.action=="seal_pre":
        table={f"{k}/d{d}.npz":file_sha(f"thresholds/{k}/d{d}.npz")for k in ORDER for d in range(3)}
        save("thresholds/seal.json",dict(outputs=table,predictions=file_sha("predictions/seal.json")))
    if a.action=="seal_estimates":
        info={}
        for k in ORDER:
            data=read(root/k/"index.json")["rows"]
            for i in range(0,len(data),32):
                name=f"windows/{k}/b{i:04d}.npz"
                entry=read(Path(name).with_suffix(".json"))
                verify(name,entry["digest"])
                info[name]=entry["digest"]
            for name in ("entries","expanded","result"):
                path=Path("tracking")/k/(name+".npz")
                if name!="expanded" or path.exists():
                    info[str(path)]=file_sha(path)
        save("tracking/seal.json",dict(outputs=info,fields=file_sha("thresholds/seal.json")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("verify","seg_lock","prior","sites","answers","predict",
        "seal_sites","seal_answers","seal_predict","seal_pre","seal_estimates"))
    p.add_argument("panels",nargs="*")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--draws",type=int,nargs="+",default=[0,1,2])
    main(p.parse_args())

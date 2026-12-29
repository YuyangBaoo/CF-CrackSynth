"""Test the offline inference and report generation code on known arrays and a hidden Tk layout."""
from pathlib import Path
import tempfile,sys,runpy,json,queue,hashlib
def tests(path):
    sys.path.insert(0,str(path.resolve()))
    import inspection as ins, make_fixtures as fixture, review_choice
    from PIL import Image
    import numpy as np
    launch=runpy.run_path(str(path/'launcher.pyw'),run_name='unit')
    import tkinter as tk
    root=tk.Tk();root.withdraw()
    try:
        w=launch['Window'](root)
        for v in ins.SOURCES:
            w.source.set(ins.NAMES[v])
            assert w.source.get()!=w.target.get()
            assert len(w.selector['values'])==len(ins.TARGETS)-1
        layout=[root.winfo_reqwidth(),root.winfo_reqheight()]
        assert min(layout)>140
    finally:root.destroy()
    with tempfile.TemporaryDirectory(prefix='review-QA-') as tmp:
        home=Path(tmp)/'质检';home.mkdir()
        notes=queue.Queue()
        fixture.make(home/'source')
        for kind,photo in [('batch',home/'source'/'photos'),('image',path/'sample'/'pattern.png')]:
            launch['worker'](photo,home,'cracktree260','crack500',0,notes,path)
            msgs=[]
            while not notes.empty():msgs.append(notes.get())
            assert msgs[0][0]=='load' and msgs[-1][0]=='ok',msgs[-1]
            dest=msgs[-1][1]
            assert (dest/'index.html').exists()
            if kind=='batch':record=fixture.verify(home/'source',dest)
            else:
                for arm in ('anchor','probe'):
                    file=arm+'_scores.npy'
                    aa=np.load(path/'sample'/file,allow_pickle=False)
                    bb=np.load(dest/file,allow_pickle=False)
                    assert np.max(np.abs(aa-bb))<1e-6
        # Uneven grid and edge padding branch.
        test=np.arange(123*389*3,dtype=np.uint8).reshape((123,389,3))
        image=Image.fromarray(test)
        bundle=ins.bind(path/'models',path/'readouts.json','cfd','cif',1)
        score=ins.evaluate(image,bundle)
        assert score.shape==(2,123,389)
        tiny=ins.show(image,score,bundle[0],home/'tiny','界面 <sample> &.png','test')
        assert '界面 <sample>' not in (home/'tiny'/'index.html').read_text(encoding='utf8')
        for x in tiny['methods'].values():
            assert sum((s['x1']-s['x0'])*(s['y1']-s['y0']) for s in x['cells'])==123*389
        try:ins.process(photo,dest,bundle,path/'readouts.json')
        except FileExistsError:pass
        else:raise AssertionError('existing output should be protected')
    print(json.dumps(dict(layout=layout,fixtures=record,edge_case=list(score.shape),registry=ins.sha(path/'readouts.json')),ensure_ascii=False))
if __name__=='__main__':tests(Path(sys.argv[1]))

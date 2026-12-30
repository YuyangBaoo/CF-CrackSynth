"""Restore the training-window geometry for the padding illustration."""
from pathlib import Path
import sys,json,hashlib,io
import numpy as np
from PIL import Image,ImageOps
def recover(provider,out,descriptor=None):
    import duckdb
    row=descriptor if descriptor is not None else json.loads((out/'receipt.json').read_text(encoding='utf8'))
    assert row['bank']=='C/cracktree260' and int(row['number'])==15 and row['background_id']=='cif/5986'
    with duckdb.connect(':memory:')as cn:
        cn.execute('SET threads=1')
        [(b,)]=cn.execute('SELECT image.bytes FROM read_parquet(?) WHERE image_id=?',[str(provider/row['image']),5986]).fetchall()
    assert hashlib.sha256(b).hexdigest()==row['image_sha256']
    with Image.open(io.BytesIO(b))as im:x=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    h,w=x.shape[:2]
    assert hashlib.sha256(str((w,h)).encode()+x.tobytes()).hexdigest()==row['pixel_sha256']
    a=np.pad(x,((0,1024-h),(0,1024-w),(0,0)),mode='edge')
    y=np.asarray(Image.fromarray(a).resize((256,256),Image.Resampling.BILINEAR))
    assert hashlib.sha256(y.tobytes()).hexdigest()==row['grid_sha256']
    if (out/'training_arrays.npz').is_file():
        with np.load(out/'training_arrays.npz',allow_pickle=False)as z:assert np.array_equal(y,z['images'][0])
    else:
        assert np.array_equal(y,np.load(out/'native.npy',allow_pickle=False))
    np.save(out/'original.npy',x,allow_pickle=False)
    print('verified',row['background_id'],w,h)
if __name__=='__main__':
    assert __debug__
    recover(*map(Path,sys.argv[1:]))

"""Cross-module inventory and I/O checks. Only constructed toy data."""
import io,tempfile,unittest,json
from pathlib import Path
import numpy as np
from PIL import Image
import cif_full,panel_run,seal
from protocol_checks import fingerprint
class Scope(unittest.TestCase):
    def test_parquet(self):
        import duckdb
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'toy.parquet'
            conn=duckdb.connect(':memory:')
            im=io.BytesIO()
            Image.fromarray(np.full((16,31,3),127,np.uint8)).save(im,format='PNG')
            conn.execute("""create table sim as select 327 as image_id,31 as width,16 as height,
               struct_pack(bytes := ?::blob,path := NULL) as image,
               'source' as source_collection, 'site' as site,NULL as structure,NULL as component_id,
               struct_pack(category_id:=[2], iscrowd:=[0],segmentation:=[[[0.,0.,0.,4.,4.,4.,4.,0.]]]) as objects""",[im.getvalue()])
            conn.execute("COPY sim TO ? (FORMAT PARQUET)",[str(f)])
            conn.close()
            meta={'path':'data/'+f.name,'size':f.stat().st_size,'sha256':fingerprint(f)}
            row,x=next(cif_full.rgb_only(f,meta))
            self.assertNotIn('objects',row)
            self.assertEqual(x.shape,(16,31,3))
            self.assertEqual(int(x.min()),127)
            data=list(panel_run.pairs(f.parent,meta))
            self.assertEqual(data[0][0],row)
            self.assertEqual(data[0][2]['category_id'],[2])
    def test_scope(self):
        q=json.loads((Path(__file__).parent/'protocol.json').read_text())
        self.assertEqual(q['external']['primary_references'],['v6_unlinked','H'])
        self.assertEqual(q['external']['challenger'],'v6')
        self.assertFalse(q['next_phase']['authorized_full_run_now'])
        self.assertEqual(len(seal.expected()),105)
    def test_arms(self):
        import matrix
        self.assertEqual(matrix.D,seal.DOMAINS)
        self.assertEqual(matrix.PRIMARY,seal.ARMS)
        self.assertEqual(len(set(matrix.FULL)),13)
        self.assertEqual(len(set(matrix.COMMON)),9)
        self.assertFalse(set(['four','four_unlinked'])&set(matrix.FULL))
    def test_mass(self):
        import pressure
        m=np.array([[True,False],[False,True]])
        v=np.array([[False,True],[True,True]])
        p=np.array([[.9,.3],[.5,.2]])
        r=pressure.stats([pressure.components(m,v,p)])
        self.assertEqual(r['crack_area_retained'],.5)
        self.assertAlmostEqual(r['suppression_on_cracks'],.2)
        self.assertAlmostEqual(r['unfiltered_share'],1.1/1.9)
        self.assertEqual(r['background_mass_retained'],1.)
if __name__=='__main__':unittest.main()

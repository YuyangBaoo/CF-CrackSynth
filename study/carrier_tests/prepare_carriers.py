"""Run in the study workspace after rebuilding the licensed TUT inputs."""
import sys
from pathlib import Path
import numpy as np
from latent_audit import native
from paired_changes import digest


def prepare(archive):
    ids, rgb, y = native("tutproxy", archive)
    assert y.dtype == np.bool_ and y.shape==(64,256,256) and int(y.sum())==127397
    with Path("truth_tut14.npz").open("xb")as f:
        np.savez_compressed(f, ids=np.asarray(ids), rgb=np.array(digest(rgb)), label=y)


if __name__=="__main__":
    prepare(sys.argv[1])

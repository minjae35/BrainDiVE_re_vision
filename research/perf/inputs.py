"""Read only the prefix needed by an engineering fixture from frozen training arrays."""
import zipfile
from types import SimpleNamespace
import numpy as np
from integrate import STUDY

def training_fixture(n):
    def first(archive, key):
        with archive.open(key+'.npy') as f:
            version=np.lib.format.read_magic(f)
            if version!=(1,0):
                raise ValueError(f'Unexpected archived NPY version {version}')
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            if fortran or dtype.hasobject or n<1 or n>shape[0]:
                raise ValueError(f'Invalid training fixture array {key}')
            size=int(np.prod(shape[1:]))*n*dtype.itemsize
            a=np.frombuffer(f.read(size),dtype=dtype).reshape(n,*shape[1:])
            return a.copy()
    with zipfile.ZipFile(STUDY/'cache/sub-01_replication_higher.npz') as z:
        return SimpleNamespace(train_image=first(z,'train_image'),train_beta=first(z,'train_beta'))

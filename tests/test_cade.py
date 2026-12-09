"""Packed CADE matches dense reference convolution for signed pooled deltas."""
import ctypes
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


def dense_conv1d(x,w):
    out=np.zeros((x.shape[0],w.shape[0],x.shape[2]),dtype=np.float32)
    for k in range(3):
        sl=slice(max(0,k-1),min(x.shape[2],x.shape[2]+k-1))
        dst=slice(max(0,1-k),min(x.shape[2],x.shape[2]+1-k))
        out[:,:,dst]+=np.einsum('bcl,oc->bol',x[:,:,sl],w[:,:,k])
    return out


def test_cade_packed_update_matches_dense(tmp_path):
    if not shutil.which('g++'):pytest.skip('C++ compiler unavailable')
    so=tmp_path/'libcade.so'
    subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC',str(ROOT/'cpp/cade.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.cade_packed_ternary_output_owned_f32
    ptr=ctypes.POINTER(ctypes.c_float)
    uiptr=ctypes.POINTER(ctypes.c_uint32)
    countptr=ctypes.POINTER(ctypes.c_uint64)
    f.argtypes=[ptr,ptr,ptr,ptr,uiptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,countptr]
    B,C,O,L=1,16,3,7
    rng=np.random.default_rng(17)
    w=rng.normal(0,0.2,(O,C,3)).astype(np.float32)
    half=np.ascontiguousarray(w/2)
    cache=np.zeros((B,O,L),dtype=np.float32)
    prior=np.zeros((B,C,L),dtype=np.float32)
    packed=np.zeros((B*L*((2*C+31)//32),),dtype=np.uint32)
    counts=(ctypes.c_uint64*6)()
    for step in range(3):
        x=rng.choice([0.,0.5,1.],size=(B,C,L)).astype(np.float32)
        x=np.ascontiguousarray(x)
        ret=f(x.ctypes.data_as(ptr),w.ctypes.data_as(ptr),half.ctypes.data_as(ptr),
              cache.ctypes.data_as(ptr),packed.ctypes.data_as(uiptr),B,C,O,L,counts)
        assert ret==0
        target=dense_conv1d(x,w)
        assert np.allclose(cache,target,atol=1e-5)
        prior=x.copy()

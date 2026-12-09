import shutil
import subprocess
import torch
import pytest
from pathlib import Path

from presnn.cade import PackedCADE, progressive_cade_inference
from presnn.models import PRESNN

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    if not shutil.which('g++'):pytest.skip('C++ compiler unavailable')
    out=tmp_path_factory.mktemp('cade_lib')/'libcade.so'
    subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC',str(ROOT/'cpp/cade.cpp'),'-o',str(out)],check=True)
    return PackedCADE(out)


def test_full_stream_matches_reference_model(native):
    torch.set_num_threads(2)
    torch.manual_seed(12)
    model=PRESNN(6,dict(input_length=256,num_steps=8,warmup_steps=2,dropout=0.0)).eval()
    x=torch.randn(2,2,256)
    with torch.inference_mode():
        dense=model(x)[0]
        actual=progressive_cade_inference(model,x,native,confidence=2.0)
    assert actual['exit_steps'].tolist()==[8,8]
    assert torch.allclose(actual['logits'],dense[:,-1],atol=5e-4,rtol=5e-4)


def test_stop_does_not_observe_future_blocks(native):
    torch.manual_seed(17)
    model=PRESNN(6,dict(input_length=256,num_steps=8,warmup_steps=2,dropout=0.0)).eval()
    x=torch.randn(3,2,256)
    with torch.inference_mode():
        dense=model(x)[0]
        out=progressive_cade_inference(model,x,native,confidence=0.0)
        changed=x.clone();changed[:,:,96:]=torch.randn_like(changed[:,:,96:])*1000
        out_changed=progressive_cade_inference(model,changed,native,confidence=0.0)
    assert out['exit_steps'].tolist()==[3,3,3]
    assert torch.allclose(out['logits'],dense[:,2],atol=5e-4,rtol=5e-4)
    assert torch.allclose(out['logits'],out_changed['logits'],atol=5e-4,rtol=5e-4)

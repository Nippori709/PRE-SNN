import numpy as np
from presnn.risk import (one_sided_binomial_upper,candidate_statistics,
                         calibrate_harmful_risk,summarize_candidate)


def test_clopper_pearson_bounds():
    assert 0<one_sided_binomial_upper(0,2000,0.05)<0.005
    assert one_sided_binomial_upper(20,2000,0.05)>0.01
    assert one_sided_binomial_upper(2000,2000,0.05)==1.0


def test_harmful_event_excludes_irrecoverable_full_horizon_errors():
    # First two packets: an early mistake is corrected by the final step.
    # Third packet: final step is also wrong, so its early error is not harmful.
    logits=np.array([[[1,0],[0,4],[5,0]],[[1,0],[0,4],[5,0]],[[1,0],[0,4],[0,5]]],dtype=float)
    labels=np.array([0,0,0])
    rates=np.zeros((3,3,5),dtype=float)
    rows=candidate_statistics(logits,rates,labels,10,np.ones(5),thresholds=[0.90,2.0],warmup_steps=1)
    first=rows[0]
    assert first['harmful'].tolist()==[1,1,0]
    assert summarize_candidate(rows[1])['harmful_count']==0
    assert (rows[1]['steps']==3).all()


def test_calibration_selects_lower_cost_certified_policy():
    n=2000
    logits=np.tile(np.array([[[0,0],[4,0],[5,0]]],dtype=float),(n,1,1))
    labels=np.zeros(n,dtype=int)
    rates=np.zeros((n,3,5))
    rows=candidate_statistics(logits,rates,labels,10,np.ones(5),[0.90,2.0],warmup_steps=1)
    selected=calibrate_harmful_risk(rows,np.arange(n),risk_budget=0.01)
    assert selected['threshold']==0.90
    assert selected['selected_calibration']['harmful_risk_upper']<0.01

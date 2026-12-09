"""Exact information values by partitioning shared initial noise, not resampling it."""
import numpy as np
from scipy.special import ndtr

from adaptive import cue_policy, predictor, success
from kernel import CFG
from study import save


def interval_values(radii, q):
    """Rows are equiprobable contexts, columns are allowed steps; return reward gains."""
    gains = ndtr(radii) - .5
    edges = np.unique(np.r_[0., radii.ravel()])
    mid = (edges[1:] + edges[:-1]) / 2
    # On each negative-noise cell the entire context-by-step reward table is constant.
    hit = mid[:, None, None] < radii
    mass = np.diff(ndtr(edges))
    posterior = np.array([[q, 1-q], [1-q, q]])
    both = (posterior @ hit).max(axis=2).mean(axis=1)
    return dict(neither=gains.mean(axis=0).max(),
                z_only=mass @ hit.mean(axis=1).max(axis=1),
                cue_only=cue_policy(gains,q)[1], z_and_cue=mass @ both,
                true_context=gains.max(axis=1).mean())


def main():
    primary = predictor("primary")
    radii = np.stack([-success(predictor(label),"physical",.10)[0]
                      for label in ("primary","heldout")])
    save("noise_information_radii", [
        dict(k=k,primary=radii[0,k],heldout=radii[1,k],w=.10/scale,
             feasible=int(.10 <= scale*CFG["max_noise_kick"]))
        for k,scale in enumerate(primary.scale)])
    cases = {"all_steps":radii,
             "unit_cap":radii[:,.10 <= primary.scale*CFG["max_noise_kick"]],
             # Synthetic payoff control only: exchange two existing thresholds.
             "swapped_control":np.stack([radii[0,[11,19]],radii[0,[19,11]]])}
    rows = []
    for setting,table in cases.items():
        for q in np.linspace(.5,1,101):
            values = interval_values(table,q)
            rows.append(dict(setting=setting,accuracy=q,**values,
                             cue_increment_after_z=values["z_and_cue"]-values["z_only"]))
    save("noise_information",rows)


if __name__=="__main__":
    main()

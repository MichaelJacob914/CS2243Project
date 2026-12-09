"""Display repository training timesteps beside the reverse sampler step index."""
import numpy as np

def top_training_axis(ax, times, ticks=None):
    """Add top-axis labels of training index t at selected discrete input steps.

    This is a training-time index, not elapsed physical time.
    """
    if ticks is None:
        ticks = [0, 5, 11, 15, 19] if len(times)==20 else sorted(set([0,len(times)//2,len(times)-1]))
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    top.set_xticks(ticks)
    top.set_xticklabels([str(int(times[j])) for j in ticks], fontsize=7)
    top.set_xlabel('Diffusion training index t (noisy \u2192 clean)', fontsize=8, labelpad=3)
    top.tick_params(axis='x', length=3, pad=2)
    return top

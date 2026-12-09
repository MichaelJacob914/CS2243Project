"""Post-run computational accounting from the actual manifests/curves."""
import csv
import json
from train import ROOT


def account():
    rows=[]
    for path in sorted((ROOT/"runs").glob("*/final.json")):
        d=json.loads(path.read_text())
        with (path.parent/"curve.csv").open() as f:
            curves=list(csv.DictReader(f))
        n=int(curves[-1]["n"])
        updates=int(curves[-1]["updates"])
        k=d["k"]
        evaluation_sets=len(curves)+3
        evaluation_examples=32768*evaluation_sets
        # On the execution volume the directory birth and the final report write
        # bracket the entire job, including final transfer banks and checkpoint IO.
        # Do not infer batch-wall from summing overlapping individual wall times.
        stat=path.parent.stat()
        creation=getattr(stat,"st_birthtime",None)
        execution_wall=(path.stat().st_mtime-creation) if creation is not None else None
        rows.append(dict(seed=d["seed"],k=k,arm=d["arm"],bound=d["bound"],mode=d["mode"],
                         horizon=n,ratio=d["ratio"],queries=n,
                         held_out_and_curve_reward_calls=2*evaluation_examples,
                         replay_updates=updates,
                         actor_forward_batches=n-1024+updates+evaluation_sets,
                         action_twin_forward_batches=2*updates,noise_twin_forward_batches=2*updates,
                         actor_backward_batches=updates,action_critic_backward_batches=updates,
                         noise_critic_backward_batches=updates,temperature_backward_batches=updates,
                         warm_base_paths=1024,warm_base_equivalent_levels=20*1024,
                         sample_suffixes_train_and_distill=(n-1024)+256*updates,
                         sample_suffixes_evaluation=2*evaluation_examples,
                         equivalent_suffix_levels_train_distill=(20-k)*((n-1024)+256*updates),
                         actual_lookup_batches=(n-1024)+updates+2*evaluation_sets,
                         cached_train_prefixes=n,cached_eval_prefixes=4*32768,
                         tabulated_route_inputs=98305,
                         training_sec=d["training_sec"],setup_sec=d["setup_sec"],
                         curve_eval_sec=d["evaluation_sec"],wall_through_last_checkpoint=d["wall_sec"],
                         wall_including_untouched_banks_from_original_ntfs=execution_wall))
    if rows:
        with (ROOT/"compute_accounting.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    account()

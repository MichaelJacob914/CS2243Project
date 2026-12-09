"""Three prospective reward-only cells; unmodified C learner, task and actuator."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import torch
from study_d import (BATCH,CELLS,HORIZON,REFERENCE,SEEDS,WARM,Decoder,Learner,
                     ObservedReplay,checkpoint,collector,configure,contexts,evaluate,
                     location,make_contexts,masks,success,write_log)


def split_metrics(metrics):
    cells=np.array(metrics["by_task"]).reshape(2,2,2)
    return {"J":metrics["J"],"easy":float(cells[:,0].mean()),"hard":float(cells[:,1].mean()),
            "saturation":metrics["saturation"],"rms_vertex":metrics["rms_vertex"]}


def run(seed,cell):
    assert cell in ("corner","enriched","both")
    root=location(seed,cell)
    root.mkdir(exist_ok=True,parents=True)
    final=root/"final.json"
    if final.exists():
        return json.loads(final.read_text())
    configure(seed)
    begin=time.perf_counter()
    dec=Decoder(6,"cpu")
    model=Learner("cpu")
    obs=contexts(seed)
    prep=dec.prepare(obs)
    eval_obs=make_contexts(SEEDS["curves"],4096,balanced=True)
    eval_pre=dec.prepare(eval_obs)
    actions=torch.zeros(HORIZON,2)
    rewards=torch.zeros(HORIZON)
    y=rewards.numpy()
    warm=obs[:WARM,-2:].double().numpy()
    actions[:WARM]=torch.as_tensor(np.column_stack((dec.grid.route(warm[:,0],0,20),
                                        dec.grid.suffix_e[0]*warm[:,1])),dtype=torch.float32)
    hard,task_ids=masks(obs)
    source,corner=collector(seed,obs,cell in ("corner","both"))
    replay=ObservedReplay(task_ids,seed)
    visits=np.zeros((3,HORIZON),np.int32)
    priority=cell in ("enriched","both")
    rows=[]
    training_sec=eval_sec=previous_wall=0.
    setup=time.perf_counter()-begin
    start=0
    latest=root/"latest.pt"
    if latest.exists():
        saved=torch.load(latest,weights_only=True)
        model.restore(saved["learner"])
        start=saved["n"]+WARM
        actions[:saved["n"]]=saved["actions"]
        rewards[:saved["n"]]=saved["rewards"]
        visits[:]=saved["visits"].numpy()
        for i in range(saved["n"]):
            replay.see(i,y[i])
        replay.rng.bit_generator.state=saved["priority_rng"]
        torch.set_rng_state(saved["rng"])
        rows=saved["rows"]
        training_sec=rows[-1]["training_sec"]
        eval_sec=rows[-1]["eval_sec"]
        previous_wall=saved["elapsed"]
    for n in range(start,HORIZON+1,WARM):
        tick=time.perf_counter()
        if n==WARM:
            rewards[:WARM]=success(obs[:WARM],actions[:WARM])
            for i in range(WARM):
                replay.see(i,y[i])
        if n>WARM:
            for i in range(n-WARM,n):
                with torch.no_grad():
                    actor_w=model.actor(obs[i:i+1])[0]
                    w=corner[i:i+1] if source[i]==2 else actor_w
                    actions[i:i+1]=dec.decode(prep[i:i+1],w)
                    rewards[i:i+1]=success(obs[i:i+1],actions[i:i+1])
                replay.see(i,y[i])
                actor_ix=torch.randint(i+1,(BATCH,))
                distill_ix=torch.randint(i+1,(BATCH,))
                ai=actor_ix.numpy()
                qi=replay.enrich(ai) if priority else ai
                qa_ix=torch.from_numpy(qi)
                np.add.at(visits[0],qi,1)
                np.add.at(visits[1],ai,1)
                np.add.at(visits[2],distill_ix.numpy(),1)
                # Separate QA's (task,executed action,label) batch from the
                # actor/temperature state batch. No success labels to QW.
                model.update(obs[qa_ix,:5],obs[actor_ix],actions[qa_ix],rewards[qa_ix],
                             obs[distill_ix],obs[distill_ix,:5],prep[distill_ix],dec)
        training_sec+=time.perf_counter()-tick
        tick=time.perf_counter()
        metric=split_metrics(evaluate(model,dec,eval_obs,eval_pre,eval_obs))
        eval_sec+=time.perf_counter()-tick
        hard_ix=hard[:n]
        pos=hard_ix & (y[:n]>0)
        rows.append(dict(seed=seed,cell=cell,n=n,updates=model.updates,**metric,
                         training_sec=training_sec,eval_sec=eval_sec,setup_sec=setup,
                         training_rewards=n,actor_proposals=max(0,n-WARM),
                         extra_corner_proposals=int((source[:n]==2).sum()),distill_proposals=BATCH*model.updates,
                         diagnostic_reward_calls=(n//WARM+1)*2*len(eval_obs),
                         collected_hard=int(hard_ix.sum()),collected_hard_positive=int(pos.sum()),
                         qa_hard_draws=int(visits[0,:n][hard_ix].sum()),
                         qa_hard_pos_draws=int(visits[0,:n][pos].sum()),
                         actor_hard_pos_draws=int(visits[1,:n][pos].sum()),
                         distill_hard_pos_draws=int(visits[2,:n][pos].sum())))
        write_log(root/"curve.csv",rows)
        if n and n%8192==0:
            checkpoint(latest,dict(n=n,learner=model.checkpoint(),actions=actions[:n].clone(),
                                   rewards=rewards[:n].clone(),source=torch.tensor(source),
                                   visits=torch.from_numpy(visits.copy()),rng=torch.get_rng_state(),
                                   priority_rng=replay.rng.bit_generator.state,rows=rows,
                                   elapsed=previous_wall+time.perf_counter()-begin))
    final_scores={}
    for name,s in (("original",SEEDS["final"]),("new",REFERENCE)):
        bank=make_contexts(s,4096,balanced=True)
        final_scores[name]=split_metrics(evaluate(model,dec,bank,dec.prepare(bank),bank))
    result=dict(seed=seed,cell=cell,training_labels=HORIZON,updates=model.updates,
                actor_proposals=HORIZON-WARM,corner_proposals=int((source==2).sum()),
                distill_proposals=model.updates*BATCH,final_reward_calls=4*32768,
                seconds=previous_wall+time.perf_counter()-begin,final=final_scores)
    tmp=final.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2))
    os.replace(tmp,final)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    configs=[(s,c) for s in SEEDS["training"] for c in CELLS[1:]]
    with ProcessPoolExecutor(args.workers) as pool:
        pending=[pool.submit(run,*config) for config in configs]
        for f in as_completed(pending):
            r=f.result()
            print(r["seed"],r["cell"],r["seconds"],flush=True)

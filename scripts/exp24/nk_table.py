"""exp24: best select step per N (and the gain at every k) for avoid_guidance.py run directories (base in the same dir).
    python scripts/exp24/nk_table.py RUN_DIR [RUN_DIR ...]"""
import csv,sys,collections
for d in sys.argv[1:]:
    rows=collections.defaultdict(dict)
    for r in csv.DictReader(open(d+"/episodes.csv")): rows[r["condition"]][r["episode"]]=r
    if "base" not in rows: print(d,"no base"); continue
    b=rows["base"]; bt=sum(int(r["target_mode"]) for r in b.values())/len(b)
    print(d.split("aligned/")[-1].split("avoid/")[-1],"base",round(bt,3))
    for n in (2,4,8,16):
        cs=[(k,sum(int(r["target_mode"]) for r in rows[f"b{k}:{n}"].values())/len(rows[f"b{k}:{n}"])-bt,sum(int(r["collided"]) for r in rows[f"b{k}:{n}"].values())/len(rows[f"b{k}:{n}"])) for k in range(8) if f"b{k}:{n}" in rows]
        if cs:
            kb=max(cs,key=lambda c:c[1]); print(" N=%-2d best k%d %+.2f/%.2f |"%(n,*kb)," ".join("%+.2f"%c[1] for c in cs))

"""Designability of steered FrameDiff backbones: does the protein field's own quality test accept them?

Our validity test (validity_renoise.py) asks the diffusion model whether it keeps an edit. That is a question about
the generative model, not about proteins. This script asks the question the protein design field asks of any
generated backbone, with the field's standard pipeline and threshold:

  backbone -> ProteinMPNN designs sequences for it -> ESMFold folds each sequence -> how close is the fold to the
  backbone we started from?

  scTM      self-consistency TM-score, best over the designed sequences of a backbone (field threshold: > 0.5)
  scRMSD    self-consistency CA RMSD after superposition, best over the designed sequences (threshold: < 2 A)
  designable share of backbones above / below those thresholds

A steered backbone can satisfy the target feature, be kept by the diffusion model, and still be undesignable: no
sequence folds to it. That is the failure mode geometric checks (CA spacing, clashes) cannot see.

The backbones are NOT regenerated: the steering runs cached their frames, and the cached coordinates reproduce the
published hit values exactly, so this reads them off disk. Each cached arm is <cache>/<name>.npz with q (B, L, 4)
unit quaternions and x (B, L, 3) CA positions in Angstrom, written by validity_renoise.py.

ProteinMPNN is the copy vendored in the upstream clone; the fold-back is HuggingFace transformers
EsmForProteinFolding (facebook/esmfold_v1), which carries its own openfold port and so needs nothing built
against the clone's openfold. fd.py is not modified: psi_and_frames below repeats its feature construction
verbatim and reads one extra key (the psi torsion) out of the same network output.

Run:  python -I geometry_framediff/designability.py --fd-root <clone> --cache <igso3> --arms-dir <validity run dir> \
          --out <workdir> --results results/geometry_framediff --arms base,helix_030_040_s100
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch

import fd as FD
import observables as OB
from xdomain import common as C

# arm name -> how it is described in the paper/report
LABEL = {
    "base": "unsteered",
    "helix_030_040_s100": "helix, window 30-40, strength 100 (at the decision point)",
    "helix_030_040_s300": "helix, window 30-40, strength 300 (at the decision point, strong)",
    "helix_090_100_s10": "helix, window 90-100, strength 10 (after the decision point)",
    "helix_000_100_s30": "helix, every step, strength 30 (the field default)",
}
IDEAL = {"N_CA": 1.459, "CA_C": 1.525, "CA_CA": 3.80}       # Angstrom, for the unit/reconstruction guard


def psi_and_frames(m: "FD.FrameDiff", q: torch.Tensor, x: torch.Tensor, t: float):
    """The psi torsion and clean frames the upstream backbone reconstruction needs.

    The feature dict is built exactly as fd.FrameDiff.predict builds it (same keys, same self-conditioning
    argument), so this is the same network call; it only reads out["psi"] as well, which predict discards.
    Self-conditioning is the sample's own CA positions, which is what the last sampling step fed in.
    """
    B, L = x.shape[:2]
    dev = x.device
    tt = torch.full((B,), float(t), device=dev, dtype=torch.float32)
    ones = torch.ones((B, L), device=dev)
    feats = {"res_mask": ones, "fixed_mask": torch.zeros_like(ones), "t": tt,
             "seq_idx": torch.arange(1, L + 1, device=dev)[None].expand(B, L),
             "rigids_t": torch.cat([q, x], dim=-1), "sc_ca_t": x,
             "torsion_angles_sin_cos": torch.zeros((B, L, 7, 2), device=dev)}
    node, edge = m.net.embedding_layer(seq_idx=feats["seq_idx"], t=tt, fixed_mask=feats["fixed_mask"],
                                       self_conditioning_ca=x)
    out = m.net.score_model(node, edge, feats)
    return out["psi"].float(), out["final_rigids"]


def atom37_from_frames(m: "FD.FrameDiff", q: np.ndarray, x: np.ndarray, batch: int = 25):
    """Full backbone atoms (N, CA, C, O) for cached frames, through upstream's own reconstruction.

    The frames on disk are the sample; only psi has to come from the network. Upstream's score_network calls
    all_atom.compute_backbone(final_rigids, psi) with no rescaling, so translations are Angstrom here too.
    """
    from data import all_atom                                    # upstream, importable after FrameDiff.__init__
    pos, mask = [], []
    for i in range(0, len(x), batch):
        qb = torch.from_numpy(q[i:i + batch]).float().to(m.device)
        xb = torch.from_numpy(x[i:i + batch]).float().to(m.device)
        with torch.no_grad():
            psi, _ = psi_and_frames(m, qb, xb, FD.MIN_T)
            rig = m.ru.Rigid(m.ru.Rotation(quats=qb, normalize_quats=True), xb)
            a37, m37, _, _ = all_atom.compute_backbone(rig, psi)
        pos.append(a37.cpu().numpy())
        mask.append(m37.cpu().numpy())
    return np.concatenate(pos), np.concatenate(mask)


def check_geometry(a37: np.ndarray, ca: np.ndarray) -> dict:
    """Guard on the reconstruction: bond lengths must be physical and CA must match the cached trace.

    A unit mix-up between Angstrom and the model's scaled coordinates would show up here as a 10x error, and a
    wrong frame convention as a broken N-CA-C geometry, before anything is handed to ProteinMPNN.
    """
    n, caa, c = a37[:, :, 0], a37[:, :, 1], a37[:, :, 2]
    d = {"N_CA": float(np.linalg.norm(caa - n, axis=-1).mean()),
         "CA_C": float(np.linalg.norm(c - caa, axis=-1).mean()),
         "CA_CA": float(np.linalg.norm(caa[:, 1:] - caa[:, :-1], axis=-1).mean()),
         "CA_vs_cache": float(np.abs(caa - ca).max())}
    bad = [k for k, v in IDEAL.items() if abs(d[k] - v) > 0.15]
    if bad or d["CA_vs_cache"] > 1e-3:
        raise RuntimeError(f"backbone reconstruction failed: {d} (off: {bad})")
    return d


def write_pdbs(fd_root: str, a37: np.ndarray, m37: np.ndarray, pdb_dir: str):
    from analysis import utils as au                             # upstream's PDB writer
    os.makedirs(pdb_dir, exist_ok=True)
    paths = []
    for i in range(len(a37)):
        p = os.path.join(pdb_dir, f"sample_{i:03d}.pdb")
        au.write_prot_to_pdb(a37[i] * m37[i][..., None], p, no_indexing=True, overwrite=True)
        paths.append(p)
    return paths


def run_mpnn(pmpnn_dir: str, pdb_dir: str, n_seq: int, device_id: int | None) -> str:
    """ProteinMPNN over every PDB in pdb_dir at once. Same invocation as upstream's run_self_consistency."""
    jsonl = os.path.join(pdb_dir, "parsed_pdbs.jsonl")
    subprocess.run([sys.executable, f"{pmpnn_dir}/helper_scripts/parse_multiple_chains.py",
                    f"--input_path={pdb_dir}", f"--output_path={jsonl}"], check=True)
    args = [sys.executable, f"{pmpnn_dir}/protein_mpnn_run.py", "--out_folder", pdb_dir, "--jsonl_path", jsonl,
            "--num_seq_per_target", str(n_seq), "--sampling_temp", "0.1", "--seed", "38", "--batch_size", "1"]
    if device_id is not None:
        args += ["--device", str(device_id)]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return os.path.join(pdb_dir, "seqs")


def read_designs(seq_dir: str, n_pdb: int) -> list[list[str]]:
    """The designed sequences per backbone. ProteinMPNN's first fasta record is the input sequence, so it is
    dropped; what remains are the num_seq_per_target designs."""
    from biotite.sequence.io import fasta
    out = []
    for i in range(n_pdb):
        f = os.path.join(seq_dir, f"sample_{i:03d}.fa")
        recs = list(fasta.FastaFile.read(f).items())
        out.append([str(s).replace("/", "") for _, s in recs[1:]])
    return out


class Folder:
    """ESMFold fold-back. The language model runs in half precision and the trunk is chunked, the configuration
    HuggingFace documents for long sequences; the structure module stays in float32."""

    def __init__(self, device: str, chunk: int = 64):
        from transformers import AutoTokenizer, EsmForProteinFolding
        self.tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        mdl.esm = mdl.esm.half()
        mdl.trunk.set_chunk_size(chunk)
        self.m = mdl.to(device).eval()
        self.device = device

    def ca(self, seqs: list[str]) -> np.ndarray:
        """CA coordinates (n, L, 3) of the folded sequences, read back from the model's own PDB output so that no
        atom ordering has to be assumed."""
        enc = self.tok(seqs, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = self.m(**{k: v.to(self.device) for k, v in enc.items()})
        res = []
        for s in self.m.output_to_pdb(out):
            xyz = [[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                   for l in s.splitlines() if l.startswith("ATOM") and l[12:16] == " CA "]
            res.append(np.array(xyz, dtype=np.float64))
        return np.stack(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--arms-dir", required=True, help="directory holding the cached <arm>.npz frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--arms", default=",".join(LABEL))
    ap.add_argument("--n", type=int, default=100, help="backbones per arm")
    ap.add_argument("--n-seq", type=int, default=8, help="ProteinMPNN sequences per backbone")
    ap.add_argument("--fold-batch", type=int, default=4)
    ap.add_argument("--name", default="designability")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t00 = time.time()
    m = FD.FrameDiff(a.fd_root, a.cache, dev)
    pmpnn = os.path.join(a.fd_root, "ProteinMPNN")
    res_path = os.path.join(a.results, a.name + ".json")
    rows = json.load(open(res_path))["rows"] if os.path.exists(res_path) else []
    done = {r["arm"] for r in rows}
    folder = None

    for arm in a.arms.split(","):
        if arm in done:
            print(f"[design] {arm}: already in {res_path}, skipped", flush=True)
            continue
        t0 = time.time()
        npz = np.load(os.path.join(a.arms_dir, f"{arm}.npz"))
        q, x = npz["q"][:a.n], npz["x"][:a.n]
        a37, m37 = atom37_from_frames(m, q, x)
        geom = check_geometry(a37, x)
        pdb_dir = os.path.join(a.out, arm)
        paths = write_pdbs(a.fd_root, a37, m37, pdb_dir)
        print(f"[design] {arm}: {len(paths)} backbones written, bond lengths "
              f"N-CA {geom['N_CA']:.3f}, CA-C {geom['CA_C']:.3f}, CA-CA {geom['CA_CA']:.2f} A", flush=True)

        seq_dir = run_mpnn(pmpnn, pdb_dir, a.n_seq, 0 if dev == "cuda" else None)
        designs = read_designs(seq_dir, len(paths))
        print(f"[design] {arm}: ProteinMPNN gave {len(designs[0])} sequences per backbone "
              f"({time.time() - t0:.0f} s)", flush=True)

        if folder is None:
            folder = Folder(dev)
        ca_ref = x.astype(np.float64)
        tm, rmsd = np.full((len(paths), a.n_seq), np.nan), np.full((len(paths), a.n_seq), np.nan)
        for i, seqs in enumerate(designs):
            for j0 in range(0, len(seqs), a.fold_batch):
                sl = seqs[j0:j0 + a.fold_batch]
                folded = folder.ca(sl)
                ref = np.repeat(ca_ref[i][None], len(sl), 0)
                tm[i, j0:j0 + len(sl)] = OB.tm_score(folded, ref)
                rmsd[i, j0:j0 + len(sl)] = OB.kabsch_rmsd(folded, ref)
            if (i + 1) % 20 == 0:
                print(f"[design] {arm}: folded {i + 1}/{len(designs)} backbones "
                      f"({time.time() - t0:.0f} s)", flush=True)

        sctm, scrmsd = np.nanmax(tm, axis=1), np.nanmin(rmsd, axis=1)
        row = {"arm": arm, "label": LABEL.get(arm, arm), "n": int(len(paths)), "n_seq": int(a.n_seq),
               "sctm": float(np.nanmean(sctm)), "sctm_sem": float(np.nanstd(sctm) / np.sqrt(len(sctm))),
               "sctm_median": float(np.nanmedian(sctm)),
               "scrmsd": float(np.nanmean(scrmsd)), "scrmsd_median": float(np.nanmedian(scrmsd)),
               "designable_tm0.5": float(np.nanmean(sctm > 0.5)),
               "designable_rmsd2": float(np.nanmean(scrmsd < 2.0)),
               "geometry": geom, "seconds": round(time.time() - t0, 1),
               "sctm_per_sample": [round(float(v), 4) for v in sctm],
               "scrmsd_per_sample": [round(float(v), 3) for v in scrmsd]}
        rows.append(row)
        print(f"[design] {arm}: scTM {row['sctm']:.3f} +- {row['sctm_sem']:.3f} (median {row['sctm_median']:.3f}), "
              f"scRMSD {row['scrmsd']:.2f} A, designable {row['designable_tm0.5']:.0%} (scTM > 0.5) / "
              f"{row['designable_rmsd2']:.0%} (scRMSD < 2 A)  [{time.time() - t0:.0f} s]", flush=True)
        C.save_json(res_path, {"domain": "FrameDiff backbones", "n_seq": a.n_seq, "arms_dir": a.arms_dir,
                               "fold_back": "transformers EsmForProteinFolding facebook/esmfold_v1",
                               "mpnn": "upstream clone ProteinMPNN, sampling_temp 0.1, seed 38",
                               "rows": rows, "definition": __doc__.split("Run:")[0].strip(),
                               "seconds": round(time.time() - t00, 1)})
    print("DESIGNABILITY_OK", res_path, flush=True)


if __name__ == "__main__":
    main()

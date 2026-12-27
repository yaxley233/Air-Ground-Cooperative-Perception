"""Pool held-out labelled native returns using the two deployed checkpoints on CPU.

Use the local project runtime + recorded data. No training, re-splitting or model selection.
"""

import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import run_fullpoint_semantics as runner

ROOT = Path(os.environ.get("FUSION_ASSETS", Path.cwd() / "assets")).resolve()
OUTPUT = Path(os.environ.get("FUSION_RESULTS", Path.cwd() / "outputs"))
NATIVE = ROOT / "fullpoint/e2e"
CFG = runner.load(ROOT / "fullpoint/config.json")
RECORDS = runner.load(NATIVE / "prepared.json")["rows"]
WEIGHTS = {
    "fullpoint/e2e/heads/full/uav.pt": "444e89b27c45fdc6cbb9d1934cc5cfa43efb93a0a7ce7ffb38001125ce803f2e",
    "semantic_navigation/current_v2/heads/full/ugv.pt": "20ab23295cc8a1b9dbd86f8715bd8a3ef3a5feae4272b1205ab6415bc3f5ca76",
}
torch.set_num_threads(1)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(checkpoint, expected):
    source = Path(checkpoint).stem
    assert digest(ROOT / checkpoint) == expected
    model = runner.load_semantic_checkpoint(ROOT / checkpoint, device="cpu")
    selected = [r for r in RECORDS if r["source"] == source]
    index = runner.load((ROOT / checkpoint).parents[2] / "prepared.json")["rows"]
    assert [
        (r["pair_id"], r["split"], r["full_sha256"])
        for r in index
        if r["source"] == source
    ] == [(r["pair_id"], r["split"], r["full_sha256"]) for r in selected]
    assert len(selected) == len(set(r["pair_id"] for r in selected)) == 1024
    sessions = {}
    cm = np.zeros((24, 24), np.int64)
    bindings = hashlib.sha256()
    for i, r in enumerate(selected):
        split = r["split"]
        assert split == (
            "validation" if r["session"] == CFG["validation_session"] else "train"
        )
        entry = sessions.setdefault(
            r["session"], dict(split=split, frames=0, returns=0, labels=0)
        )
        tt = runner.path_for(NATIVE, r, "targets")
        yy = runner.read(tt)
        y = yy["labels_3d"]
        assert len(y) == r["points"] and y.max() < 24
        entry["frames"] += 1
        entry["returns"] += len(y)
        entry["labels"] += int((y > 0).sum())
        vals = [r["pair_id"], split, digest(tt), r["full_sha256"]]
        if split == "validation":
            x = Path(r["full_input"])
            patch = runner.feature_path(CFG, r)
            assert digest(x) == r["full_sha256"]
            vals.append(digest(patch))
            f = runner.read(x)
            assert np.array_equal(f["ray_index"], yy["ray_index"])
            with torch.inference_mode():
                logits = model(
                    *runner.frame_args(
                        f, runner.read(patch)["patch"], model=model, device="cpu"
                    )
                )
                assert logits.shape == (len(y), 24) and torch.isfinite(logits).all()
                pred = logits.argmax(1).numpy()
            cm += runner.matrix(y, pred, y > 0)
        bindings.update(("\t".join(vals) + "\n").encode())
        if (i + 1) % 200 == 0:
            print(source, i + 1, "views", cm.sum(), "scored returns", flush=True)
    assert cm.sum() == sessions[CFG["validation_session"]]["labels"]
    total = cm.sum(1)
    union = total + cm.sum(0) - cm.diagonal()
    present = total > 0
    result = dict(
        checkpoint=expected,
        sessions=sessions,
        train_labels=sum(
            r["labels"] for r in sessions.values() if r["split"] == "train"
        ),
        validation_labels=int(cm.sum()),
        correct=int(cm.trace()),
        accuracy=float(cm.trace() / cm.sum()),
        represented_classes=int(present.sum()),
        miou=float((cm.diagonal()[present] / union[present]).mean()),
        confusion=cm.tolist(),
        input_list_hash=bindings.hexdigest(),
    )
    print(
        source,
        {k: v for k, v in result.items() if k not in ("confusion", "input_list_hash")},
    )
    return result


if __name__ == "__main__":
    out = {Path(k).stem: score(k, h) for k, h in WEIGHTS.items()}
    out["software"] = {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
    }
    out["hashes"] = {
        p.name: digest(p)
        for p in [
            Path(__file__),
            Path(runner.__file__),
            NATIVE / "prepared.json",
            ROOT / "fullpoint/config.json",
        ]
    }
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "semantic_validation.json").write_text(json.dumps(out, indent=2) + "\n")

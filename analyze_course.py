"""Audit saved scores without loading a model. Use --input for a fresh local run."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def validate_run(run):
    """Recompute each curated case by article identity before discarding private metadata."""
    matrix = np.asarray(run["pairwise_cosine"], dtype=float)
    ids, checks = run["gallery_ids"], run["cases"]
    assert len(ids) == len(set(ids)) == len(checks) == 10
    assert len({case["case_id"] for case in checks}) == 10
    assert "agree with teacher FP32 reference" in run["teacher_check"][0]
    assert "Passed 10/10" in run["teacher_check"][-1]
    assert float(run["teacher_check"][1].split("=")[-1]) == run["symmetric_loss"]
    assert 0 <= run["symmetric_loss"] < float("inf")
    directions = {"image_to_text": matrix, "text_to_image": matrix.T}
    counts = {k:0 for k in directions}
    for case in checks:
        way, idx = case["direction"], case["query_index"]
        assert 0 <= idx < len(ids)
        assert ids[int(np.argmax(directions[way][idx]))] == case["expected_article_id"]
        assert any(line.startswith(case["case_id"] + " PASS ") for line in run["teacher_check"])
        counts[way] += 1
    assert list(counts.values()) == [5,5]
    for name, scores in (("i2t", matrix), ("t2i", matrix.T)):
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.argmax(order==np.arange(len(ids))[:,None], axis=1) + 1
        assert run["diagonal_retrieval"][name] == dict(
            ranks=ranks.tolist(), hits1=int(sum(ranks==1)), hits3=int(sum(ranks<=3)))
    return {**{k:run[k] for k in ("versions","max_abs_errors","symmetric_loss",
                                   "pairwise_cosine","query_examples")},
            "teacher_cases_passed":counts}


def summarize(record):
    matrix = np.asarray(record["pairwise_cosine"], dtype=float)
    if matrix.shape != (10,10) or not np.all(np.abs(matrix)<=1.000001):
        raise ValueError("Expected 10 by 10 cosine similarities")
    result = {"paired_mean":float(np.diag(matrix).mean()),
              "other_mean":float(matrix[~np.eye(len(matrix),dtype=bool)].mean())}
    for name, scores in (("i2t",matrix),("t2i",matrix.T)):
        ranks = np.argsort(-scores,axis=1,kind="stable")
        winners = np.take_along_axis(scores,ranks[:,:2],axis=1)
        gaps = winners[:,0]-winners[:,1]
        result[name] = dict(hits1=int(sum(ranks[:,0]==np.arange(len(scores)))),
                            mean_margin=float(gaps.mean()),min_margin=float(gaps.min()),
                            closest_query=int(gaps.argmin())+1,
                            runner_up=int(ranks[gaps.argmin(),1])+1,
                            margins=gaps.tolist())
    result["phrases"] = {}
    for phrase, raw in record["query_examples"].items():
        v = np.asarray(raw, dtype=float)
        if v.shape!=(10,) or not np.all(np.abs(v)<=1.000001):
            raise ValueError("Expected ten scores per phrase")
        top = np.argsort(-v,kind="stable")[:3]
        result["phrases"][phrase] = dict(ids=(top+1).tolist(),scores=v[top].tolist(),
                                         margin=float(v[top[0]]-v[top[1]]))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all consistency checks are enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Local course_results.json from verify_course.py")
    parser.add_argument("--export",type=Path,help="Optional numerical record without source captions or article IDs")
    args = parser.parse_args()
    if args.input:
        data = validate_run(json.loads(args.input.read_text(encoding="utf-8")))
    else:
        data = json.loads((ROOT/"evidence/clip_scores.json").read_text(encoding="utf-8"))
    stats = summarize(data)
    if args.export:
        args.export.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(stats,indent=2,allow_nan=False))

"""Check exact original assets before running the untouched teacher entry point."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import hashlib
import contextlib
import io
import json
import sys
from pathlib import Path
from test import Test
import numpy as np

ROOT = Path(__file__).resolve().parent


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not __debug__:
        sys.exit("请关闭 Python -O 后运行，确保课程断言启用。")
    manifest = json.loads((ROOT/"assets.json").read_text(encoding="utf-8"))
    problems = []
    for name, sha in manifest.items():
        if name == "data.csv":
            continue  # Full metadata is not used by the teacher check.
        file = ROOT / name
        if not file.is_file():
            problems.append("缺少 " + name)
        elif digest(file) != sha:
            problems.append("与原始清单不一致 " + name)
    if problems:
        print(*problems, sep="\n")
        sys.exit("请从课程原包还原以上文件，再重试。")
    test = Test()
    assert len(test.demo["cases"]) == len(test.gallery) == 10
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        test.run()
    print(buf.getvalue())
    with np.load(ROOT/"demo_data/reference.npz", allow_pickle=False) as ref:
        errors = {k:float(np.max(abs(x-ref[k]))) for k,x in
                  [("image_embeddings",test.images),("text_embeddings",test.texts)]}
    scores = test.model.similarity(test.images, test.texts)
    result = {"teacher_check":buf.getvalue().splitlines(), "max_abs_errors":errors,
              "symmetric_loss":test.model.contrastive_loss(test.images,test.texts),
              "pairwise_cosine":scores.tolist(), "diagonal_retrieval":{}}
    # All 20 paired queries are measured separately from the ten assigned cases.
    for name, matrix in [("i2t",scores), ("t2i",scores.T)]:
        ranks = [1+int(np.flatnonzero(test.model.rank(row)==i)[0]) for i,row in enumerate(matrix)]
        result["diagonal_retrieval"][name] = {"ranks":ranks, "hits1":ranks.count(1),
                                               "hits3":sum(r<=3 for r in ranks)}
    # Store only the retrieval evidence needed for the final report.
    import platform
    from PIL import __version__ as pillow_version
    result["versions"] = {"python":platform.python_version(), "numpy":np.__version__, "pillow":pillow_version}
    result["gallery_ids"] = [row["article_id"] for row in test.gallery]
    result["cases"] = test.demo["cases"]
    result["query_examples"] = {}
    for phrase in ["a panda", "a vintage car", "a flock of birds"]:
        q = test.model.encode_text(phrase)
        result["query_examples"][phrase] = test.model.similarity(test.images,q)[:,0].tolist()
    out = ROOT/"evidence/course_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print("Saved", out)


if __name__ == "__main__":
    main()

"""Local, read-only retrieval API. Uploads are processed in memory."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from matplotlib.figure import Figure
from PIL import Image
from gallery import Gallery, ROOT

lock = Lock()


@asynccontextmanager
async def lifespan(app):
    # Fail loudly when CLIP was requested but the real assets are unavailable.
    default = "clip" if (ROOT / "openclip.npz").is_file() else "control"
    path = os.getenv("GALLERY_JSON")
    app.state.gallery = Gallery(os.getenv("MODE", default), Path(path).resolve() if path else None)
    if os.getenv("P5_INTERVIEW") == "1":
        g = app.state.gallery
        if g.mode != "clip" or g.images.shape != (10, 512):
            raise RuntimeError("面试模式需要完整的十对课程图文和双塔权重")
        # Exercise both live encoders, including the image upload path, before opening a tab.
        for row, expected in [(g.search(text="a panda")[0], 7),
                              (g.search(raw=g.records[7][0].read_bytes())[0], 7)]:
            if row["id"] != expected:
                raise RuntimeError("双向检索自检未通过，请检查课程数据或清空 .cache 重试")
        print("双向检索自检通过，正在打开浏览器。", flush=True)
    yield


app = FastAPI(title="图文检索实验室", lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/info")
def info():
    g = app.state.gallery
    return dict(mode=g.mode, count=len(g.records), dim=g.images.shape[1])


@app.get("/image/{index}")
def picture(index: int):
    g = app.state.gallery
    if not 0 <= index < len(g.records):
        raise HTTPException(404, "找不到图片")
    data = g.records[index][0]
    return FileResponse(data) if isinstance(data, Path) else Response(data, media_type="image/png")


def chart(rows, k):
    """Plot all candidates in original ID order, so two different searches align."""
    ordered = sorted(rows, key=lambda row: row["id"])
    best = {r["id"] for r in rows[:k]}
    fig = Figure(figsize=(8.6, 2.15), dpi=125, layout="constrained")
    ax = fig.subplots()
    ax.bar(range(len(rows)), [r["score"] for r in ordered], width=.68,
           color=["#006d69" if r["id"] in best else "#c6dada" for r in ordered])
    step = max(1, (len(rows) + 19)//20)
    ticks = list(range(0, len(rows), step))
    ax.set_xticks(ticks, [f"{i+1:02}" for i in ticks])
    ax.axhline(0, lw=.8, color="#9bb3b1")
    ax.set_ylim(min(0, rows[-1]["score"]-.04), max(.05, rows[0]["score"]*1.12))
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#476666", length=0, labelsize=9)
    ax.yaxis.grid(color="#eaf0ef")
    ax.set_axisbelow(True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.post("/api/search")
def search(text: str = Form(""), photo: UploadFile = File(None), k: int = Form(3)):
    text = text.strip()
    if bool(text) == (photo is not None) or not 1 <= k <= 20 or len(text) > 500:
        raise HTTPException(422, "请提交一段文字或一张图片，返回数为 1 到 20。")
    g = app.state.gallery
    raw = None
    if photo is not None:
        raw = photo.file.read(8*1024*1024+1)
        if len(raw) > 8*1024*1024:
            raise HTTPException(413, "图片超过 8 MB")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in {"JPEG", "PNG", "WEBP"} or im.width*im.height > 12000000:
                    raise HTTPException(422, "仅支持 1200 万像素以内的 JPEG、PNG 和 WebP")
                im.verify()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise HTTPException(422, "无法读取图片")
    try:
        with lock:
            rows = g.search(text, raw)
            return dict(items=rows[:k], chart=chart(rows, k), mode=g.mode)
    except (ValueError, OSError) as e:
        raise HTTPException(422, str(e)) from e

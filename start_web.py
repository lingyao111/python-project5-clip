"""Windows/macOS local launcher. No uploading, no changes to the student's P4 files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE/"assets.json").read_text(encoding="utf-8"))
FILES = [k for k in MANIFEST if k == "openclip.npz" or k.startswith("demo_data/") and k.endswith((".jpg", "cases.json"))]
CACHE = HERE/".course"
ENV = HERE/"web_env"


def valid(root):
    """Stream checksum verification so memory use stays low on laptops."""
    for name in FILES:
        f = root/name
        if not f.is_file():
            return False
        h = hashlib.sha256()
        with f.open("rb") as src:
            for block in iter(lambda: src.read(1024*1024), b""):
                h.update(block)
        if h.hexdigest() != MANIFEST[name]:
            return False
    return True


def import_course(source):
    if source.is_dir() or source.name.lower()=="openclip.npz":
        folder = source if source.is_dir() else source.parent
        if valid(folder):
            return folder
        raise ValueError("请选 P4 双塔 openclip.npz，旁边须有原版 demo_data 和十张图。")
    if not zipfile.is_zipfile(source):
        raise ValueError("请选择 P4 完整 ZIP，或先解压并选中里面的 openclip.npz。")
    # Only allow the named course assets. No Python code from the ZIP is executed.
    with zipfile.ZipFile(source) as z:
        entries = {i.filename.replace(chr(92), "/"): i for i in z.infolist()}
        roots = [k[:-len("openclip.npz")] for k in entries if k.split("/")[-1] == "openclip.npz"]
        prefix = next((p for p in roots if all(p+k in entries for k in FILES)), None)
        if prefix is None:
            raise ValueError("需要含 openclip.npz 和 demo_data 的完整 P4 包。嵌套 ZIP 请先解压。")
        for name in FILES:
            meta = entries[prefix+name]
            if meta.file_size > (613030292 if name == "openclip.npz" else 2*1024*1024):
                raise ValueError("文件大小异常 " + name)
            dest = CACHE/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(meta) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024*1024)
    if not valid(CACHE):
        raise ValueError("文件校验失败，请重新选择课程发放的完整 P4 包。")
    return CACHE


def choose_course():
    if len(sys.argv)>1:
        return import_course(Path(sys.argv[1]).expanduser().resolve())
    pointer = CACHE/"folder.txt"
    choices = [HERE, HERE.parent, CACHE]
    if pointer.is_file():
        choices.insert(0, Path(pointer.read_text(encoding="utf-8")))
    for root in choices:
        if valid(root):
            return root
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        choice = filedialog.askopenfilename(parent=root, title="选择课程 P4 完整 ZIP 或解压后的 openclip.npz",
            filetypes=[("P4 ZIP or weights","*.zip *.npz"),("All files","*")])
        root.destroy()
    except Exception:
        choice = input("请把完整 P4 ZIP 或 openclip.npz 拖到这里再按回车 > ").strip().strip('"')
    if not choice:
        sys.exit("已取消。")
    return import_course(Path(choice).expanduser().resolve())


def prepare():
    if sys.version_info < (3, 10):
        raise RuntimeError("请用 Python 3.10 或更高版本运行，建议用之前验收成功的 3.13。")
    exe = ENV/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    check = "import fastapi, uvicorn, multipart, matplotlib, numpy; from PIL import Image; assert Image.Resampling.BICUBIC"
    for py in dict.fromkeys([exe, Path(sys.executable)]):
        if py.is_file() and not subprocess.run([str(py),"-c",check],capture_output=True).returncode:
            return str(py)
    print("首次启动需要联网，正在给本项目单独安装 Web 依赖。",flush=True)
    if not exe.exists():
        subprocess.run([sys.executable,"-m","venv",str(ENV)],check=True)
    subprocess.run([str(exe),"-m","pip","install","-r",str(HERE/"requirements-web.txt")],check=True)
    return str(exe)


def serve():
    import uvicorn
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1",8000))
    except OSError:
        sock.bind(("127.0.0.1",0))
    url = "http://127.0.0.1:%s/" % sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config("app:app", log_level="warning", access_log=False))

    def open_after_start():
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not server.should_exit:
            time.sleep(.35)
            if not server.started:
                continue
            print("本机网址  "+url+"   保留此窗口，结束时按 Ctrl+C。",flush=True)
            with client.open(url+"api/info", timeout=10) as response:
                if json.load(response)==dict(mode="clip",count=10,dim=512):
                    webbrowser.open(url)
            return
    threading.Thread(target=open_after_start,daemon=True).start()
    try:
        server.run(sockets=[sock])
        if not server.started:
            raise RuntimeError("未能启动，请查看上方报错。")
    finally:
        sock.close()


def main():
    os.chdir(HERE)
    print("1/3  正在核对 P4 权重与十张原图。首次启动请选择课程原包。",flush=True)
    course = choose_course()
    CACHE.mkdir(exist_ok=True)
    (CACHE/"folder.txt").write_text(str(course), encoding="utf-8")
    print("2/3  检查 Web 服务依赖。",flush=True)
    py = prepare()
    env = dict(os.environ, MODE="clip", P5_COURSE=str(course), P5_INTERVIEW="1",
               GALLERY_JSON="", OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", PYTHONUTF8="1")
    print("3/3  加载模型并验证文搜图和图搜文，首次建库请稍候。",flush=True)
    if Path(py).absolute()==Path(sys.executable).absolute():
        os.environ.update(env)
        serve()
    else:
        subprocess.run([py, "-B", str(Path(__file__).resolve()), "--serve"], env=env, check=True)


if __name__=="__main__":
    try:
        if sys.argv[1:] == ["--serve"] and os.getenv("P5_INTERVIEW") == "1":
            serve()
        else:
            main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("启动未完成。",exc)
        sys.exit(1)

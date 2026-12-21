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
import tempfile
import time
import urllib.request
import webbrowser
import zipfile

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE/"assets.json").read_text(encoding="utf-8"))
FILES = [k for k in MANIFEST if k == "openclip.npz" or k.startswith("demo_data/") and k.endswith((".jpg", "cases.json"))]
CACHE = HERE/".course"
ENV = HERE/"web_env"


# Only contents whose digest agrees with the course manifest can enter the cache.
# Names and directory layout inside a ZIP are never used as destination paths.
def inspect_files(root):
    missing=[]
    for name in FILES:
        f=root/name
        if not f.is_file():
            missing.append(name)
            continue
        h=hashlib.sha256()
        with f.open("rb") as src:
            for block in iter(lambda:src.read(1024*1024),b""):
                h.update(block)
        if h.hexdigest()!=MANIFEST[name]:
            missing.append(name)
    return missing


def valid(root):
    return not inspect_files(root)


def missing_message(missing):
    parts=[]
    if "openclip.npz" in missing:
        parts.append("缺少或未通过校验的 P4 权重 openclip.npz（613,030,292 字节）")
    if "demo_data/cases.json" in missing:
        parts.append("缺少或未通过校验的 demo_data/cases.json")
    photos=[p for p in missing if p.endswith(".jpg")]
    if photos:
        parts.append(f"缺少或未通过校验的原图 {len(photos)}/10，例如 {photos[0]}")
    return "\n".join(parts)


def import_course(source):
    """Accept a P4 directory, a renamed NPZ, or ZIPs with up to two nested layers."""
    source=Path(source).resolve()
    if not source.exists():
        raise ValueError("找不到选中的文件，请先将课程包保存到本机。")
    if source.is_dir() or source.suffix.lower() in (".npz",".json"):
        folder=source if source.is_dir() else source.parent
        if folder.name.lower()=="demo_data":
            folder=folder.parent
        if valid(folder):
            return folder
    CACHE.mkdir(parents=True,exist_ok=True)
    missing=set(inspect_files(CACHE))
    expected={MANIFEST[n]:n for n in missing}
    notes=[]
    budget=[3*1024**3,30]
    def accept(stream,limit):
        # Temporary files are local and replaced atomically only after validation.
        h=hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=CACHE,delete=False) as tmp:
            scratch=Path(tmp.name)
        try:
            with scratch.open("wb") as dst:
                for chunk in iter(lambda:stream.read(1048576),b""):
                    limit-=len(chunk)
                    if limit<0:
                        return
                    h.update(chunk)
                    dst.write(chunk)
            name=expected.get(h.hexdigest())
            if name in missing:
                dest=CACHE/name
                dest.parent.mkdir(exist_ok=True,parents=True)
                os.replace(scratch,dest)
                missing.remove(name)
                if name=="openclip.npz":
                    print("已确认 P4 双塔权重。",flush=True)
        finally:
            scratch.unlink(missing_ok=True)

    def allowed(filename,size):
        base=filename.lower().replace(chr(92),"/").split("/")[-1]
        if base.endswith(".npz"):
            return "openclip.npz" in missing and size<=613030292 and (
                base.startswith("openclip") or size==613030292)
        return size<=2*1024**2 and (base.endswith((".jpg",".jpeg")) or
              (base.startswith("cases") and base.endswith(".json")))

    def scan_zip(handle,depth=0):
        with zipfile.ZipFile(handle) as z:
            inner=[]
            for obj in z.infolist():
                if not missing:
                    return
                if obj.is_dir() or obj.flag_bits&1:
                    continue
                if obj.filename.lower().endswith(".zip"):
                    inner.append(obj)
                elif allowed(obj.filename,obj.file_size) and obj.file_size<=budget[0]:
                    budget[0]-=obj.file_size
                    with z.open(obj) as src:
                        accept(src,obj.file_size)
            if depth>=2:
                return
            for obj in sorted(inner,key=lambda x:("p4" not in x.filename.lower(),-x.file_size)):
                if not missing or budget[1]<=0:
                    return
                if obj.file_size>min(budget[0],1024**3):
                    continue
                budget[0]-=obj.file_size
                budget[1]-=1
                print("正在检查内层 ZIP",Path(obj.filename).name,flush=True)
                with tempfile.TemporaryFile(dir=CACHE) as tmp:
                    with z.open(obj) as src:
                        shutil.copyfileobj(src,tmp,1024*1024)
                    tmp.seek(0)
                    if zipfile.is_zipfile(tmp):
                        scan_zip(tmp,depth+1)

    if source.is_file() and source.suffix.lower()==".zip":
        if not zipfile.is_zipfile(source):
            raise ValueError("无法打开 ZIP，请先解压课程包，再选 openclip.npz。")
        with zipfile.ZipFile(source) as check:
            names={f.replace(chr(92),"/").split("/")[-1].lower() for f in check.namelist()}
            if ("start_web.py" in names or "start.cmd" in names) and not any(
                    f.endswith((".npz",".zip")) for f in names):
                notes.append("刚才选择的是启动工具包。请改选老师发的 P4 原包。")
        scan_zip(source)
    elif source.is_dir() or source.suffix.lower() in (".npz",".json",".jpg",".jpeg"):
        # Inspect only explicitly chosen paths and their immediate course resources.
        if source.is_dir():
            files=source.rglob("*")
        else:
            root=source.parent
            if root.name.lower()=="images":
                root=root.parent
            if root.name.lower()=="demo_data":
                root=root.parent
            files=[source,root/"openclip.npz",root/"demo_data/cases.json",
                   *sorted((root/"demo_data/images").glob("*.jpg"))]
        for f in files:
            if not missing:
                break
            if f.is_file() and allowed(f.name,f.stat().st_size):
                with f.open("rb") as stream:
                    accept(stream,f.stat().st_size)
    else:
        raise ValueError("请选择完整课程 ZIP、解压后的 openclip.npz 或 demo_data 里的 cases.json。")
    if missing:
        raise ValueError("\n".join(notes+[missing_message(sorted(missing)),
                "已匹配的文件会保留。请选择上次验收成功的 P4 包，可继续补选。"]))
    return CACHE


def pick(message=""):
    try:
        from tkinter import Tk, filedialog, messagebox
        root=Tk()
        root.withdraw()
        root.attributes("-topmost",True)
        try:
            if message and not messagebox.askretrycancel("还缺课程文件",message,parent=root):
                return ""
            return filedialog.askopenfilename(parent=root,
                title="选上次跑出 10/10 的课程包或 openclip.npz，勿选 WebApp 启动包",
                filetypes=[("P4 course","*.zip *.npz *.json"),("All files","*")])
        finally:
            root.destroy()
    except Exception:
        return input("把 P4 原包或 openclip.npz 拖到这里再回车，直接回车退出 > ").strip().strip('"')


def choose_course():
    pointer=CACHE/"folder.txt"
    if len(sys.argv)==1:
        roots=[HERE,HERE.parent,CACHE]
        if pointer.is_file():
            roots.insert(0,Path(pointer.read_text(encoding="utf-8")))
        for root in dict.fromkeys(roots):
            if (root/"openclip.npz").is_file() and valid(root):
                return root
    pending=list(sys.argv[1:])
    msg=""
    while True:
        choice=pending.pop(0) if pending else pick(msg)
        if not choice:
            sys.exit("已取消。")
        try:
            return import_course(Path(choice).expanduser().resolve())
        except (ValueError,zipfile.BadZipFile,NotImplementedError,OSError) as e:
            msg=str(e)
            print(msg,flush=True)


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
    print("1/3  正在核对 P4 权重与十张原图。请选择上次验收通过的 P4 原始 ZIP 或 openclip.npz，请勿选择 WebApp 安装包。",flush=True)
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

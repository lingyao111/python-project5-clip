# 图文双向检索 · NumPy OpenCLIP + FastAPI

输入一句英文，在图库里找图片。上传一张照片，在候选描述中找最相似的一句。返回前 K 项，并用 Matplotlib 画出所有候选的余弦相似度。图片和描述来自同一条图库记录，系统不会生成新的描述。

**复现范围**　课程权重和十案例材料需从教师发放的 P4 学生包本地还原。没有权重时，网页清楚标记为七维几何对照实验，只能检索受控图形。本仓库提供完整的模型计算代码，未附带教师权重、新闻图片、原始 CSV 或预存的教师向量。下方课程验收数据来自原始权重的本地运行。面试启动器会严格检查原包，缺少课程资料时直接提示。

## 面试演示 · 先启动 Web App

Windows 用户解压后双击 **Start.cmd**，也可运行 `python -B start_web.py`。选择原始 P4 ZIP 或旁边有 demo_data 的 openclip.npz。请勿选择刚下载的 WebApp 启动包。支持内嵌最多两层 ZIP 和分别选择课程权重与图库。原包中若另有多个很大的压缩包，建议先解压再选 openclip.npz。首次缺少依赖时会联网创建项目专用环境。启动器会校验权重和十张图，执行文搜图、图搜文自检，通过后自动打开本地页面。默认端口 8000，如已占用会另选端口。请保留终端窗口。

1. 确认页顶显示 **OpenCLIP ViT-B/32 · 实时编码 · 10 项 / 512 维**。
2. 输入 a panda 查找 08 号熊猫。点击首张图片反查描述，再试本地上传。
3. 点击“自动演示”可连续运行五次查询。“录制演示”需要浏览器支持标签页录制，用户主动选择当前标签页后才会开始，视频保存在电脑本地。
4. 操作细节和讲稿见 [面试演示.txt](面试演示.txt)。本地服务仅监听 127.0.0.1。

## 课程验收结果

教师 FP32 对照通过，指定案例 **10/10**（文搜图 5/5、图搜文 5/5）。图像与文本嵌入相对参考向量的最大绝对误差分别为 4.126 × 10⁻⁷ 和 2.757 × 10⁻⁷，对称损失为 1.2922 × 10⁻⁵。此次课程验收使用 Python 3.13.5、NumPy 2.4.6、Pillow 12.2.0。

同一组十条记录按行、列分别检索，各有 10/10 个配对排在首位。两个方向的最小领先分差分别为 0.0962（图搜文）、0.0989（文搜图）。教师案例是其中的子集。以上结果仅描述十条演示记录。

| 额外英文查询 | Top-1 图库编号 | 首位得分 | 次位得分 | 分差 |
| --- | ---: | ---: | ---: | ---: |
| a panda | 08 | 0.7133 | 0.5523 | 0.1610 |
| a vintage car | 07 | 0.6900 | 0.5396 | 0.1504 |
| a flock of birds | 05 | 0.7046 | 0.6085 | 0.0961 |

图库编号从 01 开始，分差按未舍入分数计算。[保存的分数](evidence/clip_scores.json) 仅含数值、运行版本和三个查询短语。无需权重即可用 `python -B analyze_course.py` 复算排名、分差及配对均值。重新运行模型需要按第 2 节恢复课程文件。

## 1. 手动启动开发环境

建议 Python 3.11 或 3.12。以下命令均在包含 app.py 的目录运行。建议建立虚拟环境以隔离依赖。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS 或 Linux 改用 source .venv/bin/activate
python -m pip install -r requirements-check.txt
python -B -m unittest discover -s tests -v
python -B -m uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器打开 <http://127.0.0.1:8000/>，按 Ctrl+C 停止服务。只运行网页可安装 requirements-web.txt。只运行原课程脚本可安装 requirements.txt。

- **未放权重**时，首次查询为 blue triangle，首项应为图库 09、得分 1.0000。选「图搜文」后点「使用图库示例」，应得到 blue square。展开「浏览图库」可选择其他图片。只支持浅底单色图形和红、黄、蓝、绿与圆、方、三角的中英文组合。
- **已放权重**时，默认加载 CLIP。首次启动对全库编码，后续复用本地 .cache/index.npz。用 a panda 查询，再从图库选图反查文字。界面应显示 OpenCLIP、图库大小和 512 维。缺图或缺清单会报错，绝不会拿几何结果代替。环境变量 MODE 可显式指定 clip 或 control。
- 课堂本地演示仅监听 127.0.0.1。图片保留在内存中处理，支持 JPEG、PNG、WebP，限制 8 MB 和 1200 万像素。K 可选 1、3、5、10。相似度可以为负，分值不表示概率。

## 2. 使用课程包验收

1. 从原版 P4 学生包复制完整的 openclip.npz（613,030,292 字节，含两塔和 BPE）及整个 demo_data 目录到 app.py 同级。保留 demo_data/cases.json、reference.npz、images/ 等相对位置。不能使用 P1 单塔权重。不要用原始学生包中的三个未完成文件覆盖本实现。
2. 运行以下命令。首条命令按 assets.json 核对权重、案例、参考数组与十张图片的 SHA-256，再调用未改动的 Test.run()。成功时才生成 evidence/course_results.json。第二条命令是原版检查，可独立运行。
   
```bash
python -B verify_course.py
python -B analyze_course.py --input evidence/course_results.json
python -B test.py --check
python -B test.py --text "a panda" --output results
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

教师脚本依次检查 BPE token 完全相等、图文向量与 FP32 参考接近（rtol=5e-4，atol=5e-5）、对称损失有限且非负、十个指定案例的首项 ID。额外脚本输出完整余弦矩阵和两个方向各十条对角配对的排名。十个精选案例和这二十次检索的统计口径不同，两者都不能代表全量准确率。请使用默认 Python 断言，勿加 -O。

### 自建图库

在 local_gallery/ 放入有权使用的图片及 gallery.json。每一项使用相对于该目录的路径和非空英文描述。PowerShell 中先运行 `$env:GALLERY_JSON="local_gallery/gallery.json"`，Linux/macOS 用 `export GALLERY_JSON=local_gallery/gallery.json`，再启动有权重的服务。切换回默认图库时清除此环境变量并重启。

```json
{"gallery":[{"image":"lake.jpg","text":"a quiet lake at sunset"},{"image":"bike.jpg","text":"a bicycle on a road"}]}
```

权重、模型代码、图片字节、文字或记录顺序发生变化会重建索引。若缓存文件损坏可删除 .cache 后重启。图库由服务端管理，上传仅用于检索。

## 3. 可复现实验和证据

| 命令 | 输入和已保存结果 |
| --- | --- |
| `python -B -m unittest discover -s tests -v` | 34 项本地测试（含 7 项启动器测试），见 [测试记录](evidence/tests.txt) |
| `python -B numerical_check.py` | 固定种子 2026，双塔各 12 层，FP32 与独立 FP64 计算对照，见 [误差](evidence/numerical.json) |
| `python -B control.py` | 12 个图文对、两种几何判别方法、四种角度，见 [逐条名次](evidence/control.json) |
| `python -B audit.py data.csv` | 需要课程根目录的原始 CSV，见 [元数据摘要](evidence/audit.json) |

本地单元测试和几何对照的环境为 Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、FastAPI 0.141.1、Matplotlib 3.10.8。数值对照另需 SciPy，建议至少 2 GB 可用内存。不同 CPU 的矩阵乘法会有微小舍入差异。随机权重只驻留内存，未经过训练，无法评估语义质量。原包 CHECKS.json 仅描述发包状态。

## 4. 实现与排错

| 模块 | 核心计算 | 常见错误与检查 |
| --- | --- | --- |
| image_encoder.py · TODO 01–06 | 224² 图像分为 49 块，加入 CLS 后长度 50，宽 768，12 头 | 分块须先交换轴。各头只转置 K 的末两维。先归一化再执行子层，两次残差分别相加 |
| text_encoder.py · TODO 07 | 77 个词元，宽 512，8 头，收集第一个 EOT | 不读取最后的填充位。屏蔽未来位置，投影矩阵按输入、输出排列 |
| clip.py · TODO 08–09 | 归一化向量点积，按行、列分别计算交叉熵并取平均 | 搜索排序不乘温度。损失先减行最大值，批量为一时应为零 |
| gallery.py、app.py、web/ | JSON 图库、缓存、API、上传、排序、全库柱状图 | 分数相同时保留原顺序。深绿色代表前 K 个记录，图的横轴固定为原始行号 |
| control.py | 四种颜色与三种形状独立编码，图像由像素测量，文字由词表解析 | 规则仅适用于受控分布。透明背景、遮挡以及多物体会破坏假设 |

课程原有预处理、helpers.py、test.py 和 requirements.txt 保持原样。三个待补文件保留原 Step 说明，其余为扩展。授课材料来源为深圳大学 Python 程序设计 P4 学生包与《04-Final-Multimodal-Retrieval》。报告中的红色表示本项目新增或补全的逻辑。公开分享前遵守课程关于源代码与数据的使用规定。

运行 `python -B figures.py` 可用保存的分数重绘报告所用的结构图、相似度矩阵和短语检索图，另输出两张几何对照图，均保存在 figs/。如需按新结果重绘，可先执行 `python -B analyze_course.py --input evidence/course_results.json --export evidence/clip_scores.json`，这会更新本地分数文件。

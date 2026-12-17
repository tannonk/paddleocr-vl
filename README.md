# PaddleOCR-VL-1.8 multi-page PDF

Runs [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) on a single PDF.
It uses the built-in `restructure_pages` step (cross-page table merging, heading re-levelling, page concatenation).
The code follows the examples on the model card.

**Layout**
- Server: vLLM hosting the 0.9B PaddleOCR-VL-1.8 model (GPU, port 8118).
- Client: does layout detection, calls the server, and rebuilds the document.

The server and the client use two separate conda envs. The server brings its own PyTorch,
which must not mix with the client's `paddlepaddle-gpu`.

Target: Linux x86-64, NVIDIA L4 (24 GB), conda.

## 1. Start the model server
```bash
nvidia-smi                                    # check: the driver is visible

conda create -n paddleocr-vl-server python=3.12 pip -y
conda activate paddleocr-vl-server
python -m pip install -U "paddleocr[doc-parser]>=3.8.0,<3.9.0"
paddleocr install_genai_server_deps vllm      # installs vllm==0.19.0 and torch==2.10.0 (several GB)
```
Start the server from this folder (it reads `vllm_config.yaml`):
```bash
paddleocr genai_server \
  --model_name PaddleOCR-VL-1.8-0.9B \
  --host 0.0.0.0 --port 8118 \
  --backend vllm \
  --backend_config vllm_config.yaml
```
Leave it running in its own terminal, or run it in the background:
```bash
nohup paddleocr genai_server --model_name PaddleOCR-VL-1.8-0.9B --host 0.0.0.0 --port 8118 \
  --backend vllm --backend_config vllm_config.yaml > server.log 2>&1 &
```
Wait for "Application startup complete" (the first start downloads the model). Then check:
```bash
curl http://localhost:8118/v1/models          # should list PaddleOCR-VL-1.8-0.9B
```
Stop it with `Ctrl+C`, or `pkill -f "paddleocr genai_server"` if it runs in the background.

## 2. Create the client environment
```bash
conda env create -f environment.yml
conda activate paddleocr-vl
python -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
python -m pip install -U "paddleocr[doc-parser]>=3.8.0,<3.9.0"
```
Do not install `paddlepaddle` (CPU) alongside `paddlepaddle-gpu`.

## 3. Run
```bash
python ocr_pdf.py path/to/document.pdf                  # one PDF
python ocr_pdf.py path/to/folder                        # all *.pdf directly in the folder
python ocr_pdf.py path/to/folder --settings settings/with_footers.yaml
```
Flags: `-o DIR` (output folder, default `outputs`), `--settings FILE`, `--force`, `-v/--verbose`.

- The models load once per command, not once per PDF.
- A PDF that already has output is skipped. Use `--force` to process it again
  (also needed after you edit a settings file without renaming it).
- A PDF that fails is logged with its error and the others continue. At the end the script lists the failed
  files and exits with code 1.
- Logging uses loguru at INFO level. `-v` adds DEBUG lines from this script. The PaddleOCR log lines are separate and not changed by `-v`.

Output in `outputs/<settings>/<name>/` (`<settings>` is `default`, or the name of the `--settings` file):
- `<name>.md` / `<name>_res.json`: reconstructed, single-document result
- `pages/`: raw page-level markdown, before reconstruction (diff against the main file to see what reconstruction changed)
- `settings.yaml`: the settings this run used

The first run downloads the layout model and the post-processing models used by
`restructure_pages` (internet needed once).

## Settings
Options live in [settings/default.yaml](settings/default.yaml). It has three sections.
`ocr_pdf.py` passes each one, unchanged, to one call:

| Section | Passed to |
|---|---|
| `pipeline` | `PaddleOCRVL(...)` |
| `predict` | `pipeline.predict(...)` |
| `restructure_pages` | `pipeline.restructure_pages(...)` |

Any option of these three calls works, with no code change (see the
[model card](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) for examples).
To list the valid names:
```bash
python -c "import inspect; from paddleocr import PaddleOCRVL as P; print(inspect.signature(P.predict))"
```
Option names are checked against these signatures when the script starts (`ocr_config.py`).
A typo stops the script before any model loads.
A key you leave out uses the library default
(`paddlex/configs/pipelines/PaddleOCR-VL-1.8.yaml` in the env's `site-packages`).

To try other options, make a new file that lists only the changes
(see [settings/with_footers.yaml](settings/with_footers.yaml)) and run with `--settings`.
Each settings file gets its own output folder, so you can compare runs:
```bash
diff -r outputs/default/document outputs/with_footers/document
```
Running again with the same settings file name overwrites that run. Use a new file name to keep both.

## Troubleshooting
- **Connection refused**: the server is not ready yet. Check `server.log` or the server terminal.
- **CUDA out of memory**: lower `gpu-memory-utilization` in `vllm_config.yaml` (e.g. 0.3), then restart the server.
- **`no space left on device` during install**: the install needs several GB. If `/tmp` is small, set
  `TMPDIR` to a folder on a big local disk and add `--no-cache-dir` to `pip`. Conda envs must be on a local disk, not a network drive.

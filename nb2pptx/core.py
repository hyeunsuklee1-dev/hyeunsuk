"""NotebookLM PDF -> 편집 가능한 PPTX 변환 핵심 로직 (OCR, 글자 지우기, PPTX 생성)."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# PaddleOCR 모델 저장소 설정 (회사망 등에서 접속 점검이 실패하는 문제 대응)
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "bos")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

SLIDE_W_PT = 960.0  # 16:9 슬라이드 폭 13.333in = 960pt
DROP_SCORE = 0.5    # 이 미만은 잡음으로 버림
LOW_SCORE = 0.8     # 이 미만은 기본으로 지우지 않고 상자도 만들지 않음
CHECK_SCORE = 0.9   # 이 미만은 '확인' 표시
PAD = 4             # 지우기 마스크 여유(px)
INK_EM = 0.92       # 한글 실제 글자 높이 / 글꼴 크기 (나눔고딕 측정값)
BOLD_PT = 16.0      # 이 크기 이상은 굵게로 추정
ALIGNS = ["왼쪽", "가운데", "오른쪽"]
HEADERS = ["ID", "텍스트 (↵ = 줄바꿈)", "크기pt", "굵게", "색", "정렬", "신뢰도", "확인", "지움", "상자"]
DATATYPES = ["number", "str", "number", "bool", "str", "str", "number", "str", "bool", "bool"]


# ---------------------------------------------------------------- 모델 (처음 쓸 때만 불러옴)
_OCR = None
_LAMA = None
LAST_WARN = ""  # 화면에 알릴 경고 (예: LaMa를 못 불러와 opencv로 대신함)


def get_ocr():
    global _OCR
    if _OCR is None:
        from paddleocr import PaddleOCR
        _OCR = PaddleOCR(
            lang="korean",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            text_det_limit_type="max",
            text_det_limit_side_len=1600,
        )
    return _OCR


def get_lama():
    global _LAMA
    if _LAMA is None:
        from simple_lama_inpainting import SimpleLama
        _LAMA = SimpleLama()
    return _LAMA


# ---------------------------------------------------------------- 저장/불러오기
def imread(p) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, im) -> None:
    ok, buf = cv2.imencode(Path(p).suffix, im)
    if ok:
        buf.tofile(str(p))


def load_project(folder) -> dict:
    return json.loads((Path(folder) / "project.json").read_text(encoding="utf-8"))


def save_project(folder, proj: dict) -> None:
    (Path(folder) / "project.json").write_text(json.dumps(proj, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- PDF -> 페이지 이미지
def pdf_to_images(pdf_path) -> list[np.ndarray]:
    import pymupdf
    out = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            im = None
            infos = page.get_image_info(xrefs=True)
            pa = page.rect.width * page.rect.height
            big = [i for i in infos if i.get("xref") and
                   (i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) > 0.9 * pa]
            if len(infos) == 1 and big:  # NotebookLM: 페이지 전체가 이미지 한 장
                data = doc.extract_image(big[0]["xref"])
                im = cv2.imdecode(np.frombuffer(data["image"], np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                im = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3), cv2.COLOR_RGB2BGR)
            out.append(im)
    return out


# ---------------------------------------------------------------- OCR
def run_ocr(im: np.ndarray) -> list[dict]:
    big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    r = get_ocr().predict(big)[0]
    items = []
    for t, s, b in zip(r["rec_texts"], r["rec_scores"], np.asarray(r["rec_boxes"]).tolist()):
        t = t.strip()
        if not t or s < DROP_SCORE:
            continue
        items.append({"text": t, "score": float(s), "bbox": [int(round(v / 2)) for v in b]})
    return items


def _h(b):
    return b[3] - b[1]


def _merge_words(items: list[dict]) -> list[dict]:
    """같은 줄에 나뉘어 잡힌 단어 박스를 한 줄로 합침 (줄 찾기 -> 가로 간격으로 나누기)."""
    rows: list[list[dict]] = []
    for it in sorted(items, key=lambda i: (i["bbox"][1] + i["bbox"][3]) / 2):
        b = it["bbox"]
        for row in rows:
            rb = [min(x["bbox"][1] for x in row), max(x["bbox"][3] for x in row)]
            ov = min(b[3], rb[1]) - max(b[1], rb[0])
            hmin, hmax = min(_h(b), rb[1] - rb[0]), max(_h(b), rb[1] - rb[0])
            if ov > 0.6 * hmin and hmax / max(hmin, 1) < 1.45:
                row.append(it)
                break
        else:
            rows.append([it])
    out = []
    for row in rows:
        row.sort(key=lambda x: x["bbox"][0])
        segs = [[row[0]]]
        for it in row[1:]:
            prev = segs[-1]
            gap = it["bbox"][0] - max(x["bbox"][2] for x in prev)
            if gap < 0.9 * max(_h(it["bbox"]), _h(prev[-1]["bbox"])):
                prev.append(it)
            else:
                segs.append([it])
        for ln in segs:
            out.append({
                "text": " ".join(x["text"] for x in ln),
                "score": min(x["score"] for x in ln),
                "bbox": [min(x["bbox"][0] for x in ln), min(x["bbox"][1] for x in ln),
                         max(x["bbox"][2] for x in ln), max(x["bbox"][3] for x in ln)],
            })
    return out


def _style(im: np.ndarray, b) -> tuple[str, int]:
    """글자 색(#RRGGBB)과 실제 글자 높이(px, 잉크가 있는 행 범위)를 추정."""
    x1, y1, x2, y2 = b
    h, w = im.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    crop = im[y1:y2, x1:x2].astype(np.int32)
    if crop.size == 0:
        return "#000000", max(y2 - y1, 1)
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.sqrt(((crop - bg) ** 2).sum(axis=2))
    ink = dist > max(60.0, float(np.percentile(dist, 60)))
    if ink.sum() < 10:
        return "#000000", max(y2 - y1, 1)
    strong = dist >= np.percentile(dist[ink], 50)
    col = np.median(crop[ink & strong], axis=0)
    color = "#{:02X}{:02X}{:02X}".format(int(col[2]), int(col[1]), int(col[0]))
    rows = np.where(ink.sum(axis=1) > max(1, 0.01 * ink.shape[1]))[0]
    inkh = int(rows[-1] - rows[0] + 1) if len(rows) else (y2 - y1)
    return color, inkh


def _size_pt(ink_px: float, img_w: int, text: str = "", box_w: float = 0) -> float:
    """글꼴 크기(pt) 추정: 글자 높이 기준과 줄 폭 기준 중 작은 값 (넘침 방지)."""
    by_h = ink_px / INK_EM
    est = by_h
    fp = _font_path("맑은 고딕", False)
    if text and box_w > 0 and fp:
        w100 = ImageFont.truetype(fp, 100).getlength(text)
        if w100 > 0:
            est = min(by_h, box_w / (w100 / 100))
    return round(est * SLIDE_W_PT / img_w, 1)


def _group_lines(lines: list[dict]) -> list[list[dict]]:
    """위아래로 이어지는 비슷한 크기·정렬의 줄을 한 블록으로 묶음."""
    lines = sorted(lines, key=lambda l: (l["bbox"][1], l["bbox"][0]))
    groups: list[list[dict]] = []
    for ln in lines:
        b = ln["bbox"]
        for g in groups:
            last = g[-1]
            lb = last["bbox"]
            smin, smax = min(ln["size"], last["size"]), max(ln["size"], last["size"])
            hmax = max(_h(b), _h(lb))
            vgap = b[1] - lb[3]
            ov = min(b[2], lb[2]) - max(b[0], lb[0])
            cdiff = abs((b[0] + b[2]) / 2 - (lb[0] + lb[2]) / 2)
            ldiff = abs(b[0] - lb[0])
            if (-0.3 * hmax < vgap < 0.7 * hmax and smax / max(smin, 0.1) < 1.2
                    and ov > 0 and (cdiff < 0.5 * hmax or ldiff < 0.5 * hmax)):
                g.append(ln)
                break
        else:
            groups.append([ln])
    return groups


def _align(lines: list[dict]) -> str:
    if len(lines) < 2:
        return "왼쪽"
    bs = np.array([l["bbox"] for l in lines], float)
    sd = [np.std(bs[:, 0]), np.std((bs[:, 0] + bs[:, 2]) / 2), np.std(bs[:, 2])]
    return ALIGNS[int(np.argmin(sd))]


def _is_watermark(text: str, b, w: int, h: int) -> bool:
    return bool(re.search(r"note\s*book|gemini", text, re.I)) and b[0] > 0.7 * w and b[1] > 0.85 * h


def make_blocks(im: np.ndarray, items: list[dict], keep_wm: bool) -> list[dict]:
    h, w = im.shape[:2]
    lines = _merge_words(items)
    for ln in lines:
        ln["color"], inkh = _style(im, ln["bbox"])
        ln["size"] = _size_pt(inkh, w, ln["text"], ln["bbox"][2] - ln["bbox"][0])
        ln["bold"] = ln["size"] >= BOLD_PT  # 저해상도라 획 두께로는 구분이 어려워 크기로 추정
    blocks = []
    for i, g in enumerate(sorted(_group_lines(lines), key=lambda g: (g[0]["bbox"][1], g[0]["bbox"][0])), 1):
        bb = [min(l["bbox"][0] for l in g), min(l["bbox"][1] for l in g),
              max(l["bbox"][2] for l in g), max(l["bbox"][3] for l in g)]
        score = min(l["score"] for l in g)
        text = "\n".join(l["text"] for l in g)
        wm = _is_watermark(text, bb, w, h)
        ok = score >= LOW_SCORE
        blocks.append({
            "id": i,
            "text": text,
            "lines": [{"text": l["text"], "bbox": l["bbox"], "size": l["size"], "bold": l["bold"]} for l in g],
            "bbox": bb,
            "size": g[0]["size"],
            "bold": g[0]["bold"],
            "color": g[0]["color"],
            "align": _align(g),
            "score": round(score, 3),
            "erase": (not keep_wm) if wm else ok,
            "box": ok and not wm,
            "watermark": wm,
        })
    if not keep_wm and not any(b["watermark"] for b in blocks):
        # OCR이 로고를 못 찾았으면 NotebookLM 로고 자리(오른쪽 아래)를 지움
        blocks.append({
            "id": len(blocks) + 1, "text": "(로고 자리)", "bbox": _wm_box(w, h),
            "lines": [{"text": "(로고 자리)", "bbox": _wm_box(w, h), "size": 7.0, "bold": False}],
            "size": 7.0, "bold": False, "color": "#808080", "align": "왼쪽", "score": 0.0,
            "erase": True, "box": False, "watermark": True,
        })
    return blocks


def _wm_box(w: int, h: int) -> list[int]:
    """NotebookLM 로고 위치 (1376x768 기준 약 x 1260~1372, y 740~764)."""
    return [int(w * 0.915), int(h * 0.963), int(w * 0.997), int(h * 0.995)]


# ---------------------------------------------------------------- 글자 지우기
def make_mask(shape, blocks) -> np.ndarray:
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for b in blocks:
        if not b["erase"]:
            continue
        for ln in b["lines"]:
            x1, y1, x2, y2 = ln["bbox"]
            p = PAD
            if b.get("watermark"):  # 로고 아이콘까지 지우도록 넉넉하게
                p = PAD + 2
                x1 -= int(1.5 * (y2 - y1))
            m[max(y1 - p, 0):min(y2 + p, h), max(x1 - p, 0):min(x2 + p, w)] = 255
    return m


def erase_text(im: np.ndarray, blocks, method: str) -> np.ndarray:
    m = make_mask(im.shape, blocks)
    if not m.any():
        return im.copy()
    global LAST_WARN
    if method == "lama":
        try:
            lama = get_lama()
        except Exception as e:  # torch / simple-lama 미설치 등
            LAST_WARN = f"LaMa를 불러오지 못해 opencv로 지웠습니다: {e}"
            return cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
        h, w = im.shape[:2]
        out = lama(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), Image.fromarray(m))
        out = cv2.cvtColor(np.array(out)[:h, :w], cv2.COLOR_RGB2BGR)
        keep = m == 0  # 지우지 않은 곳은 원본 그대로
        out[keep] = im[keep]
        return out
    return cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)


# ---------------------------------------------------------------- 프로젝트 만들기
def create_project(pdf_path, work_root, settings: dict, progress=None) -> str:
    stem = re.sub(r"[^\w가-힣-]+", "_", Path(pdf_path).stem)[:40] or "pdf"
    folder = Path(work_root) / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    (folder / "orig").mkdir(parents=True, exist_ok=True)
    (folder / "bg").mkdir(exist_ok=True)
    pages = pdf_to_images(pdf_path)
    proj = {"source": Path(pdf_path).name, "settings": settings, "pages": []}
    for n, im in enumerate(pages, 1):
        if progress:
            progress((n - 1) / len(pages), desc=f"{n}/{len(pages)}쪽 글자 인식 중")
        imwrite(folder / "orig" / f"p{n:03d}.png", im)
        items = run_ocr(im)
        blocks = make_blocks(im, items, settings.get("keep_wm", False))
        if progress:
            progress((n - 0.5) / len(pages), desc=f"{n}/{len(pages)}쪽 글자 지우는 중")
        imwrite(folder / "bg" / f"p{n:03d}.png", erase_text(im, blocks, settings.get("method", "opencv")))
        proj["pages"].append({"w": im.shape[1], "h": im.shape[0], "blocks": blocks, "ocr": items})
        save_project(folder, proj)
    return str(folder)


def rerender_page(folder, page: int, method: str) -> None:
    proj = load_project(folder)
    im = imread(Path(folder) / "orig" / f"p{page:03d}.png")
    imwrite(Path(folder) / "bg" / f"p{page:03d}.png", erase_text(im, proj["pages"][page - 1]["blocks"], method))


# ---------------------------------------------------------------- 표 <-> 블록
def blocks_to_rows(blocks) -> list[list]:
    rows = []
    for b in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        rows.append([b["id"], b["text"].replace("\n", "↵"), b["size"], b["bold"], b["color"], b["align"],
                     b["score"], "⚠ 확인" if b["score"] < CHECK_SCORE else "", b["erase"], b["box"]])
    return rows


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "y", "yes", "o", "v", "✓")
    return bool(v)


def _resplit_lines(b: dict) -> None:
    """텍스트 줄 수가 바뀌면 줄 위치를 블록 높이에 맞게 다시 나눔."""
    texts = b["text"].split("\n")
    if len(texts) == len(b["lines"]):
        for ln, t in zip(b["lines"], texts):
            ln["text"] = t
        return
    old = b["lines"]
    x1, y1, x2, y2 = b["bbox"]
    n = len(texts)
    step = (y2 - y1) / n
    b["lines"] = []
    for k, t in enumerate(texts):
        src = old[k]["bbox"] if k < len(old) else None
        lx1, lx2 = (src[0], src[2]) if src else (x1, x2)
        ref = old[min(k, len(old) - 1)] if old else {}
        b["lines"].append({"text": t, "bbox": [lx1, int(y1 + k * step), lx2, int(y1 + (k + 1) * step)],
                           "size": ref.get("size", b["size"]), "bold": ref.get("bold", b["bold"])})


def apply_rows(blocks: list[dict], rows) -> list[dict]:
    by_id = {b["id"]: b for b in blocks}
    for r in rows:
        try:
            bid = int(float(r[0]))
        except (TypeError, ValueError):
            continue
        b = by_id.get(bid)
        if b is None:
            continue
        b["text"] = str(r[1] or "").replace("↵", "\n")
        _resplit_lines(b)
        try:
            new = max(1.0, float(r[2]))
            if abs(new - b["size"]) > 0.05:  # 크기를 바꾸면 줄마다 같은 비율로 바꿈
                k = new / b["size"]
                for ln in b["lines"]:
                    ln["size"] = round(ln.get("size", b["size"]) * k, 1)
                b["size"] = new
        except (TypeError, ValueError):
            pass
        bold = _truthy(r[3])
        if bold != b["bold"]:  # 굵게를 바꾸면 모든 줄에 적용
            for ln in b["lines"]:
                ln["bold"] = bold
            b["bold"] = bold
        c = str(r[4] or "").strip()
        if re.fullmatch(r"#?[0-9A-Fa-f]{6}", c):
            b["color"] = "#" + c.lstrip("#").upper()
        if str(r[5]).strip() in ALIGNS:
            b["align"] = str(r[5]).strip()
        b["erase"] = _truthy(r[8])
        b["box"] = _truthy(r[9])
    return blocks


def parse_ids(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", s or "")]


def delete_blocks(blocks, ids) -> list[dict]:
    return [b for b in blocks if b["id"] not in ids]


def merge_blocks(blocks, ids) -> list[dict]:
    sel = sorted([b for b in blocks if b["id"] in ids], key=lambda b: (b["bbox"][1], b["bbox"][0]))
    if len(sel) < 2:
        return blocks
    first = sel[0]
    first["lines"] = [ln for b in sel for ln in b["lines"]]
    first["text"] = "\n".join(b["text"] for b in sel)
    first["bbox"] = [min(b["bbox"][0] for b in sel), min(b["bbox"][1] for b in sel),
                     max(b["bbox"][2] for b in sel), max(b["bbox"][3] for b in sel)]
    first["score"] = min(b["score"] for b in sel)
    first["align"] = _align(first["lines"]) if len(first["lines"]) > 1 else first["align"]
    first["erase"] = any(b["erase"] for b in sel)
    first["box"] = any(b["box"] for b in sel)
    drop = {b["id"] for b in sel[1:]}
    return [b for b in blocks if b["id"] not in drop]


def split_blocks(blocks, ids, img_w: int) -> list[dict]:
    out = []
    nid = max([b["id"] for b in blocks], default=0) + 1
    for b in blocks:
        if b["id"] not in ids or len(b["lines"]) < 2:
            out.append(b)
            continue
        for k, ln in enumerate(b["lines"]):
            nb = dict(b)
            nb["id"] = b["id"] if k == 0 else nid
            nid += 0 if k == 0 else 1
            nb["lines"] = [ln]
            nb["text"] = ln["text"]
            nb["bbox"] = list(ln["bbox"])
            nb["size"] = ln.get("size", b["size"])
            nb["bold"] = ln.get("bold", b["bold"])
            nb["align"] = "왼쪽"
            out.append(nb)
    return out


# ---------------------------------------------------------------- 미리보기 그림
_FONT_FILES = {
    "맑은 고딕": ["malgun.ttf", "malgunbd.ttf"],
    "나눔고딕": ["NanumGothic.ttf", "NanumGothicBold.ttf"],
    "굴림": ["gulim.ttc", "gulim.ttc"],
    "돋움": ["gulim.ttc", "gulim.ttc"],
    "바탕": ["batang.ttc", "batang.ttc"],
}
_FALLBACK = ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
             "/System/Library/Fonts/AppleSDGothicNeo.ttc"]


def _font_path(name: str, bold: bool) -> str | None:
    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
            Path("/usr/share/fonts/truetype/nanum")]
    files = _FONT_FILES.get(name, [])
    for f in ([files[1]] if bold and files else []) + files[:1]:
        for d in dirs:
            if (d / f).exists():
                return str(d / f)
    for f in _FALLBACK:
        if Path(f).exists():
            return f
    return None


def draw_ids(im: np.ndarray, blocks) -> np.ndarray:
    out = im.copy()
    for b in blocks:
        x1, y1, x2, y2 = b["bbox"]
        col = (0, 160, 0) if b["score"] >= CHECK_SCORE else (0, 140, 255) if b["score"] >= LOW_SCORE else (0, 0, 220)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        lbl = str(b["id"])
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(y1 - th - 8, 0)), (x1 + tw + 8, max(y1, th + 8)), col, -1)
        cv2.putText(out, lbl, (x1 + 4, max(y1 - 4, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


LINE_H = 1.33  # 맑은 고딕 한 줄 높이 / 글꼴 크기 (PowerPoint '한 줄' 간격 기준)


def _line_sizes(b: dict) -> list[tuple[float, bool]]:
    texts = b["text"].split("\n")
    out = []
    for k in range(len(texts)):
        ln = b["lines"][k] if k < len(b["lines"]) else {}
        out.append((float(ln.get("size", b["size"])), bool(ln.get("bold", b["bold"]))))
    return out


def _layout(b: dict, img_w: int) -> dict:
    """텍스트 상자 위치(px)와 줄 간격(px) — PPTX와 미리보기가 같은 값을 씀."""
    x1, y1, x2, y2 = b["bbox"]
    px_per_pt = img_w / SLIDE_W_PT
    sizes = _line_sizes(b)
    n = len(sizes)
    lb = b["lines"][:n] or [{"bbox": b["bbox"]}]
    centers = [(l["bbox"][1] + l["bbox"][3]) / 2 for l in lb]
    if n > 1 and len(centers) == n:
        pitch = (centers[-1] - centers[0]) / (n - 1)
    else:
        pitch = LINE_H * sizes[0][0] * px_per_pt
    first_h = pitch if n > 1 else LINE_H * sizes[0][0] * px_per_pt
    top = centers[0] - first_h / 2
    extra = 0.15 * (x2 - x1) + 6  # 글꼴 폭 차이로 넘치지 않게 여유
    if b["align"] == "가운데":
        x1, x2 = x1 - extra / 2, x2 + extra / 2
    elif b["align"] == "오른쪽":
        x1 -= extra
    else:
        x2 += extra
    x1, x2 = max(x1, 0), min(x2, img_w)
    return {"x": x1, "y": top, "w": x2 - x1, "h": first_h + pitch * (n - 1),
            "pitch": pitch, "c0": centers[0], "sizes": sizes}


def preview(bg: np.ndarray, blocks, font_name: str) -> np.ndarray:
    """PPTX 결과를 흉내 낸 근사 미리보기."""
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    img_w = bg.shape[1]
    px_per_pt = img_w / SLIDE_W_PT
    regular = _font_path(font_name, False)
    for b in blocks:
        if not b["box"] or not b["text"].strip():
            continue
        L = _layout(b, img_w)
        for k, t in enumerate(b["text"].split("\n")):
            size_pt, bold = L["sizes"][k]
            fp = _font_path(font_name, bold)
            font = ImageFont.truetype(fp, max(int(size_pt * px_per_pt), 6)) if fp else ImageFont.load_default()
            cy = L["c0"] + k * L["pitch"]
            if b["align"] == "가운데":
                xy, anchor = (L["x"] + L["w"] / 2, cy), "mm"
            elif b["align"] == "오른쪽":
                xy, anchor = (L["x"] + L["w"], cy), "rm"
            else:
                xy, anchor = (L["x"], cy), "lm"
            fake_bold = bold and fp == regular  # 굵은 글꼴 파일이 없으면 테두리로 흉내
            d.text(xy, t, font=font, fill=b["color"], anchor=anchor,
                   stroke_width=1 if fake_bold else 0, stroke_fill=b["color"])
    return np.array(img)


# ---------------------------------------------------------------- PPTX 만들기
def build_pptx(folder, font_name: str, hidden_layer: bool) -> str:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Emu, Pt

    folder = Path(folder)
    proj = load_project(folder)
    prs = Presentation()
    p0 = proj["pages"][0]
    prs.slide_width = Emu(12192000)
    prs.slide_height = Emu(int(12192000 * p0["h"] / p0["w"]))
    layout = prs.slide_layouts[6]
    al = {"왼쪽": PP_ALIGN.LEFT, "가운데": PP_ALIGN.CENTER, "오른쪽": PP_ALIGN.RIGHT}

    for n, pg in enumerate(proj["pages"], 1):
        s = prs.slides.add_slide(layout)
        emu = prs.slide_width / pg["w"]  # px -> EMU
        if hidden_layer:
            pic = s.shapes.add_picture(str(folder / "orig" / f"p{n:03d}.png"), 0, 0, prs.slide_width, prs.slide_height)
            pic.name = "원본 (숨김)"
            pic._element.nvPicPr.cNvPr.set("hidden", "1")
        bgp = s.shapes.add_picture(str(folder / "bg" / f"p{n:03d}.png"), 0, 0, prs.slide_width, prs.slide_height)
        bgp.name = "배경 (글자 지움)"
        for b in sorted(pg["blocks"], key=lambda b: (b["bbox"][1], b["bbox"][0])):
            if not b["box"] or not b["text"].strip():
                continue
            L = _layout(b, pg["w"])
            tb = s.shapes.add_textbox(Emu(int(L["x"] * emu)), Emu(int(L["y"] * emu)),
                                      Emu(int(L["w"] * emu)), Emu(int(L["h"] * emu)))
            tb.name = f"텍스트 {b['id']}"
            tf = tb.text_frame
            tf.word_wrap = False
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.TOP
            lines = b["text"].split("\n")
            for k, t in enumerate(lines):
                size_pt, bold = L["sizes"][k]
                para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                para.alignment = al.get(b["align"], PP_ALIGN.LEFT)
                para.line_spacing = Pt(L["pitch"] * SLIDE_W_PT / pg["w"])  # 줄 간격 고정
                r = para.add_run()
                r.text = t
                f = r.font
                f.size = Pt(size_pt)
                f.bold = bold
                f.name = font_name
                f.color.rgb = RGBColor.from_string(b["color"].lstrip("#"))
                rPr = r._r.get_or_add_rPr()
                for tag in ("a:ea", "a:cs"):  # 한글 글꼴 지정
                    el = rPr.find(qn(tag))
                    if el is None:
                        el = rPr.makeelement(qn(tag), {})
                        rPr.append(el)
                    el.set("typeface", font_name)
    out = folder / (Path(proj["source"]).stem + "_편집가능.pptx")
    prs.save(str(out))
    return str(out)

"""NotebookLM PDF -> 편집 가능한 PPTX (Gradio 화면). 모든 처리는 이 컴퓨터에서만 실행됩니다."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import gradio as gr

import core

APP_DIR = Path(__file__).resolve().parent
WORK_ROOT = APP_DIR / "ui_work"
FONTS = ["맑은 고딕", "나눔고딕", "굴림", "돋움", "바탕"]
METHODS = [("opencv (빠름)", "opencv"), ("lama (깨끗함)", "lama")]


# ---------------------------------------------------------------- 공통
def _check_folder(folder: str) -> Path:
    p = Path((folder or "").strip().strip('"'))
    if not (p / "project.json").exists():
        raise gr.Error("작업 폴더를 찾을 수 없습니다. 먼저 '변환 시작'을 누르거나 올바른 폴더 경로를 넣어 주세요.")
    return p


def _rows(df) -> list[list]:
    if df is None:
        return []
    if hasattr(df, "values"):
        return df.values.tolist()
    return list(df)


def _view(folder: Path, page: int, font: str):
    proj = core.load_project(folder)
    page = max(1, min(int(page or 1), len(proj["pages"])))
    blocks = proj["pages"][page - 1]["blocks"]
    orig = core.imread(folder / "orig" / f"p{page:03d}.png")
    bg = core.imread(folder / "bg" / f"p{page:03d}.png")
    return (core.draw_ids(orig, blocks),
            cv2.cvtColor(bg, cv2.COLOR_BGR2RGB),
            core.preview(bg, blocks, font),
            core.blocks_to_rows(blocks))


def _rerender(folder: Path, page: int, method: str) -> None:
    core.rerender_page(folder, page, method)
    if core.LAST_WARN:
        gr.Warning(core.LAST_WARN)
        core.LAST_WARN = ""


def _edit(folder, page, df, method, font, op=None, ids_text=""):
    """표 수정 내용을 반영하고(op가 있으면 삭제/병합/분리도 실행) 글자를 다시 지움."""
    folder = _check_folder(folder)
    page = int(page or 1)
    proj = core.load_project(folder)
    pg = proj["pages"][page - 1]
    blocks = core.apply_rows(pg["blocks"], _rows(df))
    if op:
        ids = core.parse_ids(ids_text)
        if not ids:
            raise gr.Error("블록 ID를 입력해 주세요. 예: 3 또는 3,4")
        missing = [i for i in ids if i not in {b["id"] for b in blocks}]
        if missing:
            raise gr.Error(f"없는 블록 ID입니다: {missing}")
        if op == "delete":
            blocks = core.delete_blocks(blocks, ids)
        elif op == "merge":
            if len(ids) < 2:
                raise gr.Error("병합하려면 ID를 2개 이상 입력해 주세요. 예: 3,4")
            blocks = core.merge_blocks(blocks, ids)
        elif op == "split":
            blocks = core.split_blocks(blocks, ids, pg["w"])
    pg["blocks"] = blocks
    core.save_project(folder, proj)
    _rerender(folder, page, method)
    return _view(folder, page, font)


# ---------------------------------------------------------------- 이벤트
def on_convert(pdf, font, method, keep_wm, hidden, progress=gr.Progress()):
    if not pdf:
        raise gr.Error("NotebookLM PDF 파일을 먼저 올려 주세요.")
    progress(0, desc="모델 준비 중 (처음 실행은 오래 걸립니다)")
    folder = Path(core.create_project(pdf, WORK_ROOT, {"method": method, "keep_wm": keep_wm, "font": font,
                                                       "hidden": hidden}, progress))
    if core.LAST_WARN:
        gr.Warning(core.LAST_WARN)
        core.LAST_WARN = ""
    n = len(core.load_project(folder)["pages"])
    gr.Info(f"{n}쪽 변환을 마쳤습니다. 빨간·주황 상자와 '⚠ 확인' 줄을 먼저 확인해 주세요.")
    return (str(folder), gr.update(minimum=1, maximum=max(n, 2), value=1, interactive=n > 1),
            *_view(folder, 1, font), None)


def on_open(folder, font):
    folder = _check_folder(folder)
    n = len(core.load_project(folder)["pages"])
    return (str(folder), gr.update(minimum=1, maximum=max(n, 2), value=1, interactive=n > 1),
            *_view(folder, 1, font), None)


def on_page(folder, page, font):
    if not folder or not (Path(folder.strip().strip('"')) / "project.json").exists():
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return _view(Path(folder.strip().strip('"')), page, font)


def on_apply(folder, page, df, method, font):
    return _edit(folder, page, df, method, font)


def on_delete(folder, page, df, ids, method, font):
    return _edit(folder, page, df, method, font, "delete", ids)


def on_merge(folder, page, df, ids, method, font):
    return _edit(folder, page, df, method, font, "merge", ids)


def on_split(folder, page, df, ids, method, font):
    return _edit(folder, page, df, method, font, "split", ids)


def on_build(folder, page, df, method, font, hidden):
    folder = _check_folder(folder)
    # 지금 보고 있는 쪽에서 '변경 적용'을 누르지 않은 수정도 반영
    proj = core.load_project(folder)
    pg = proj["pages"][int(page or 1) - 1]
    before = [dict(b) for b in pg["blocks"]]
    pg["blocks"] = core.apply_rows(pg["blocks"], _rows(df))
    core.save_project(folder, proj)
    if [(b["erase"]) for b in before] != [(b["erase"]) for b in pg["blocks"]]:
        _rerender(folder, int(page or 1), method)
    out = core.build_pptx(folder, font, hidden)
    gr.Info("PPTX 파일을 만들었습니다. 아래에서 내려받으세요.")
    return out


# ---------------------------------------------------------------- 화면
CSS = """
.note {font-size: 0.9em; opacity: 0.8}
footer {display: none !important}
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="NotebookLM PDF → 편집 가능한 PPTX") as demo:
        gr.Markdown("## NotebookLM PDF → 편집 가능한 PPTX\n"
                    "PDF를 올려 변환한 뒤, 페이지별 인식 결과를 확인하고 고쳐서 PPTX로 내려받습니다. "
                    "빨간 줄 = 신뢰도 낮음(확인 필요). 모든 처리는 이 컴퓨터에서만!")
        with gr.Row(equal_height=True):
            pdf = gr.File(label="NotebookLM PDF", file_types=[".pdf"], type="filepath", scale=4)
            with gr.Column(scale=4):
                font = gr.Dropdown(FONTS, value="맑은 고딕", label="글꼴", allow_custom_value=True)
                method = gr.Radio(METHODS, value="lama", label="글자 지우기 방식")
                with gr.Row():
                    keep_wm = gr.Checkbox(value=False, label="워터마크(제미나이 로고) 유지")
                    hidden = gr.Checkbox(value=False, label="원본 숨김 레이어 추가")
            with gr.Column(scale=4):
                convert_btn = gr.Button("변환 시작", variant="primary", size="lg")
                folder = gr.Textbox(label="또는 기존 작업 폴더 열기", placeholder=str(WORK_ROOT / "..."))
                open_btn = gr.Button("폴더 열기")
                gr.Markdown("← 주황 버튼 = 주요 동작", elem_classes="note")

        page = gr.Slider(1, 2, value=1, step=1, label="페이지", interactive=False)
        with gr.Row():
            img_orig = gr.Image(label="원본 (블록 ID 표시)", interactive=False)
            img_bg = gr.Image(label="글자 지운 배경", interactive=False)
            img_prev = gr.Image(label="최종 미리보기 (근사)", interactive=False)

        table = gr.Dataframe(headers=core.HEADERS, datatype=core.DATATYPES, interactive=True,
                             label="텍스트 블록 — 셀을 직접 고친 뒤 '변경 적용'", wrap=True,
                             static_columns=[0, 6, 7], column_widths=["5%", "35%", "8%", "7%", "9%", "8%",
                                                                       "8%", "8%", "6%", "6%"])
        gr.Markdown("정렬: 왼쪽 / 가운데 / 오른쪽 · 색: #RRGGBB · 지움: 원본 글자를 배경에서 지움 · "
                    "상자: PPT에 편집 가능한 텍스트 상자를 만듦", elem_classes="note")
        with gr.Row(equal_height=True):
            apply_btn = gr.Button("변경 적용", variant="primary")
            ids = gr.Textbox(label="블록 ID", placeholder="예: 3 또는 3,4")
            del_btn = gr.Button("삭제 (원본 글자 유지)")
            merge_btn = gr.Button("병합")
            split_btn = gr.Button("줄 단위 분리")
        with gr.Row():
            build_btn = gr.Button("PPTX 다운로드 파일 만들기", variant="primary", size="lg")
            out_file = gr.File(label="PPTX", interactive=False)

        views = [img_orig, img_bg, img_prev, table]
        convert_btn.click(on_convert, [pdf, font, method, keep_wm, hidden], [folder, page, *views, out_file])
        open_btn.click(on_open, [folder, font], [folder, page, *views, out_file])
        page.change(on_page, [folder, page, font], views)
        font.change(on_page, [folder, page, font], views)
        apply_btn.click(on_apply, [folder, page, table, method, font], views)
        del_btn.click(on_delete, [folder, page, table, ids, method, font], views)
        merge_btn.click(on_merge, [folder, page, table, ids, method, font], views)
        split_btn.click(on_split, [folder, page, table, ids, method, font], views)
        build_btn.click(on_build, [folder, page, table, method, font, hidden], out_file)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    WORK_ROOT.mkdir(exist_ok=True)
    build_ui().queue().launch(
        server_name="127.0.0.1", server_port=a.port, inbrowser=not a.no_browser,
        footer_links=["settings"], allowed_paths=[str(WORK_ROOT)],
        theme=gr.themes.Soft(primary_hue="orange"), css=CSS,
    )


if __name__ == "__main__":
    main()

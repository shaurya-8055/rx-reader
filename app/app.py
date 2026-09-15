import os
from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.extract.llamacpp import extract_llamacpp
from rxreader.pipeline import run_pipeline
from rxreader.rules import load_interactions, load_no_substitute

BANNER = "Demo only. Not medical advice. Every order is checked by a pharmacist."
COLUMNS = ["Medicine", "Matched product", "Dose", "Duration (days)", "Status", "Flags", "Cheaper substitute"]
ROOT = Path(__file__).resolve().parent.parent
_cache: dict = {}


def get_tau() -> float:
    # unset: tau is not tuned yet, so every line goes to review and nothing is auto
    raw = os.environ.get("RX_TAU")
    return float(raw) if raw else float("inf")


def _state():
    if not _cache:
        path = Path(os.environ.get("RX_CATALOG", ROOT / "tests" / "fixtures" / "catalog.csv"))
        rules = ROOT / "data" / "rules"
        _cache["catalog"] = Catalog(load_catalog(path))
        _cache["rules"] = (load_interactions(rules / "interactions.csv"), load_no_substitute(rules / "no_substitute.csv"))
    return _cache


def handle(image_path, extract=extract_llamacpp, catalog=None, tau=None) -> list[list]:
    """Run one upload through extract + pipeline; always deletes the uploaded file."""
    path = Path(image_path)
    try:
        st = _state() if catalog is None else None
        res = run_pipeline(
            extract(path),
            catalog or st["catalog"],
            st["rules"][0] if st else [],
            st["rules"][1] if st else set(),
            get_tau() if tau is None else tau,
            resolver=lambda *a: (None, 0.0),  # no agent in the demo: needs_agent lines go to review
        )
    finally:
        path.unlink(missing_ok=True)
    return [
        [
            l.extracted.drug,
            l.product.name if l.product else "",
            l.extracted.dose_pattern or "",
            l.extracted.duration_days if l.extracted.duration_days is not None else "",
            l.status,
            ", ".join(f.code for f in l.flags),
            f"{l.substitute.name} ₹{l.substitute.selling_price_paise / 100:.2f}" if l.substitute else "",
        ]
        for l in res.lines
    ]


def build_ui():
    import gradio as gr

    with gr.Blocks(delete_cache=(3600, 3600)) as ui:
        gr.Markdown(f"**{BANNER}**")
        img = gr.Image(type="filepath", label="Prescription photo")
        table = gr.Dataframe(headers=COLUMNS, interactive=False)
        gr.Button("Read prescription").click(handle, img, table)
    return ui


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860)

"""HTML renderer for markdown reports."""
from __future__ import annotations
import pathlib, uuid
from typing import Any

async def render_html(markdown_path: str, title: str = "") -> dict[str, Any]:
    try:
        md_content = pathlib.Path(markdown_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"artifact_id": "", "path": ""}

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>{title or 'Research Report'}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 900px; margin: 40px auto; padding: 0 20px; line-height: 1.7; }}
  h1 {{ border-bottom: 2px solid #333; }} h2 {{ color: #444; }}
  code {{ background: #f4f4f4; padding: 2px 4px; }}
</style></head><body>
<pre style="white-space:pre-wrap">{md_content}</pre>
</body></html>"""

    artifact_id = str(uuid.uuid4())[:8]
    path = pathlib.Path("artifacts") / f"report_{artifact_id}.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return {"artifact_id": artifact_id, "path": str(path)}

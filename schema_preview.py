import json
import os
import re
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parent
TABLE = "interior_renovation_qa"
PORT = 8765


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_settings():
    settings = {}
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"^\s*(?:export\s+)?(SUPABASE_URL|SUPABASE_SECRET_KEY)\s*=\s*(.+)$", line)
            if match:
                name, value = match.groups()
                settings[name] = re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("\"'")
    return tuple(os.environ.get(name, settings.get(name, "")) for name in ("SUPABASE_URL", "SUPABASE_SECRET_KEY"))


def read_live_columns():
    url, key = read_settings()
    if not url or not key:
        raise ValueError("請在 .env 設定 SUPABASE_URL 和 SUPABASE_SECRET_KEY。")

    try:
        endpoint = urlsplit(url)
        valid_url = (
            endpoint.scheme == "https" and endpoint.hostname and endpoint.username is None
            and endpoint.path in ("", "/") and not endpoint.query and not endpoint.fragment
        )
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValueError("SUPABASE_URL 必須是專案的 HTTPS 網址。")

    headers = {"apikey": key, "Accept": "application/openapi+json", "Accept-Profile": "public"}
    if key.count(".") == 2:
        headers["Authorization"] = f"Bearer {key}"

    try:
        request = Request(url.rstrip("/") + "/rest/v1/", headers=headers)
        with build_opener(NoRedirect()).open(request, timeout=8) as response:
            document = json.load(response)
    except HTTPError as error:
        raise ValueError(f"Supabase Data API 回傳 HTTP {error.code}。請確認專案設定與 API 存取權限。") from None
    except (URLError, OSError):
        raise ValueError("目前無法連線到 Supabase。請確認網路及專案網址後重新整理。") from None
    except ValueError:
        raise ValueError("Supabase Data API 未回傳可讀取的 OpenAPI 文件。") from None

    if not isinstance(document, dict):
        raise ValueError("Supabase Data API 未回傳可讀取的 OpenAPI 文件。")
    definition = document.get("definitions", {}).get(TABLE, {})
    properties = definition.get("properties", {})
    if not properties:
        raise ValueError("Data API 沒有列出此表。請確認已匯入資料表，並已授予 service_role 讀取權限。")

    required = definition.get("required", [])
    return [
        (name, field.get("format") or field.get("type") or "未提供", name in required,
         "<pk/>" in (field.get("description") or ""))
        for name, field in properties.items()
    ]


def read_local_columns():
    with (ROOT / "supabase_qa.sql").open(encoding="utf-8") as sql:
        for line in sql:
            if line.strip() == f"create table if not exists public.{TABLE} (":
                break
        columns = []
        for line in sql:
            if line.strip() == ");":
                break
            name, data_type, *constraints = line.strip().rstrip(",").split()
            constraint = " ".join(constraints).lower()
            primary_key = "primary key" in constraint
            columns.append((name, data_type, primary_key or "not null" in constraint, primary_key))
    return columns


def render_page(columns, source, notice):
    is_live = source == "Supabase Data API"
    status = "已讀取遠端結構" if is_live else "本機 SQL 定義"
    rows = "".join(
        f"<tr><th scope='row'><code>{escape(name)}</code></th><td><code>{escape(data_type)}</code></td>"
        f"<td>{'必填' if required else '—'}</td><td>{'是' if primary_key else '—'}</td></tr>"
        for name, data_type, required, primary_key in columns
    )
    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>資料表結構 · {TABLE}</title>
<style>
  :root {{ color: #192d29; background: #eef3f0; font: 16px/1.6 system-ui, sans-serif; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; }}
  main {{ width: min(56rem, calc(100% - 2rem)); margin: clamp(2rem, 9vw, 6rem) auto; }}
  header {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }}
  h1 {{ font-size: clamp(1.7rem, 5vw, 2.6rem); line-height: 1.2; margin: 0; }}
  a {{ padding: .55rem .9rem; border: 1px solid #a6bdb4; border-radius: .5rem; color: #154e3c; }}
  a:hover {{ background: #ddeae3; }}
  .name {{ display: block; margin: .4rem 0 1.4rem; overflow-wrap: anywhere; color: #356459; }}
  section {{ background: #fff; border: 1px solid #cbd9d2; border-radius: .8rem; overflow: hidden; }}
  .summary {{ padding: 1rem 1.2rem; }}
  .status {{ display: inline-block; border-radius: .35rem; padding: .15rem .55rem; background: #f8ecd4; color: #694c13; }}
  .live {{ background: #d9ede2; color: #16523b; }}
  p {{ margin: .5rem 0 0; color: #48625a; }}
  .scroller {{ overflow-x: auto; }}
  table {{ width: 100%; text-align: left; border-collapse: collapse; }}
  th, td {{ padding: .85rem 1.2rem; border-top: 1px solid #e1e9e4; white-space: nowrap; }}
  thead {{ background: #f5f8f6; }}
  tbody th {{ font-weight: 600; }}
  @media (max-width: 32rem) {{ th, td {{ padding-inline: .75rem; }} }}
</style>
</head>
<body>
<main>
  <header><h1>資料表結構</h1><a href="/">重新整理</a></header>
  <code class="name">public.{TABLE}</code>
  <section aria-label="資料表欄位">
    <div class="summary">
      <strong class="status {'live' if is_live else ''}">{status}</strong>
      <p>來源：{escape(source)} · {len(columns)} 個欄位</p>
      <p>{escape(notice)}</p>
    </div>
    <div class="scroller">
      <table aria-label="欄位與型別">
        <thead><tr><th scope="col">欄位</th><th scope="col">型別</th><th scope="col">必填</th><th scope="col">主鍵</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  </section>
</main>
</body>
</html>""".encode("utf-8")


class PreviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}:
            self.send_error(403)
            return
        if self.path != "/":
            self.send_error(404)
            return

        try:
            columns = read_live_columns()
            source = "Supabase Data API"
            notice = "型別與限制依 API 提供的欄位資訊顯示。"
        except ValueError as error:
            columns = read_local_columns()
            source = "supabase_qa.sql"
            notice = str(error)

        page = render_page(columns, source, notice)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    print(f"Schema preview: http://127.0.0.1:{PORT}/", flush=True)
    with ThreadingHTTPServer(("127.0.0.1", PORT), PreviewHandler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

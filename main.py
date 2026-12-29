import csv
import json
from html import escape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

import numpy as np
import streamlit as st
from fastembed import TextEmbedding

from schema_preview import NoRedirect, read_settings


MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DIMENSIONS = 512
MIN_SIMILARITY = 0.67
TABLE = "interior_renovation_qa"
ROOT = Path(__file__).resolve().parent
EXAMPLE_QUESTIONS = (
    ("預算規劃", "裝修費用通常怎麼計算？"),
    ("開工準備", "裝修前應該先確認哪些需求？"),
    ("工程驗收", "驗收「浴室排水」要怎麼檢查？"),
)


class LookupErrorMessage(Exception):
    """An error message safe to show in the chat interface."""


@st.cache_resource(show_spinner=False)
def load_model():
    # Reuse the model cache used to build qa_512.csv when available.
    existing_cache = ROOT / ".venv" / ".fastembed_cache"
    options = {"cache_dir": str(existing_cache)} if existing_cache.is_dir() else {}
    try:
        return TextEmbedding(MODEL_NAME, threads=2, **options)
    except Exception as error:
        raise LookupErrorMessage("無法載入向量模型。首次使用時請確認網路可下載模型，或確認本機模型快取完整。") from error


def normalized_vector(value):
    # PostgREST can serialize a pgvector value as a JSON string.
    values = json.loads(value) if isinstance(value, str) else value
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 512-dimensional vector")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite nonzero vector norm")
    return vector / norm


@st.cache_data(ttl=300, show_spinner=False)
def load_knowledge_base():
    url, key = read_settings()
    if not url or not key:
        raise LookupErrorMessage("請先在 .env 設定 SUPABASE_URL 和 SUPABASE_SECRET_KEY，再重新啟動應用程式。")
    try:
        endpoint = urlsplit(url)
        valid_url = (
            endpoint.scheme == "https" and endpoint.hostname and endpoint.username is None
            and endpoint.path in ("", "/") and not endpoint.query and not endpoint.fragment
        )
    except ValueError:
        valid_url = False
    if not valid_url:
        raise LookupErrorMessage("SUPABASE_URL 必須是專案的 HTTPS 網址。")

    headers = {"apikey": key, "Accept": "application/json", "Accept-Profile": "public"}
    if key.count(".") == 2:
        headers["Authorization"] = f"Bearer {key}"

    # Fetch rows in primary-key order. Advancing by ID also works if the API caps the page size.
    opener = build_opener(NoRedirect())
    params = {"select": "id,question,answer,embedding", "order": "id.asc", "limit": 500}
    records, vectors = [], []
    last_id = None
    while True:
        try:
            request = Request(f"{url.rstrip('/')}/rest/v1/{TABLE}?{urlencode(params)}", headers=headers)
            with opener.open(request, timeout=12) as response:
                rows = json.load(response)
        except HTTPError as error:
            raise LookupErrorMessage(
                f"Supabase 回傳 HTTP {error.code}。請確認資料表已匯入，並檢查 API 金鑰與 service_role 讀取權限。"
            ) from error
        except (URLError, OSError) as error:
            raise LookupErrorMessage("目前無法連線到 Supabase，請稍後再送出查詢。") from error
        except ValueError as error:
            raise LookupErrorMessage("Supabase 回傳的資料格式無法讀取。") from error

        if not isinstance(rows, list):
            raise LookupErrorMessage("Supabase 回傳的問答格式不正確。")
        if not rows:
            break
        for row in rows:
            try:
                row_id = row["id"]
                question, answer = row["question"], row["answer"]
                if type(row_id) is not int or (last_id is not None and row_id <= last_id):
                    raise ValueError("Expected rows in ascending primary-key order")
                if not isinstance(question, str) or not isinstance(answer, str):
                    raise ValueError("Expected question and answer text")
                vectors.append(normalized_vector(row["embedding"]))
            except (KeyError, TypeError, ValueError) as error:
                raise LookupErrorMessage("問答資料或向量格式有誤。請確認資料表有完整的 512 維向量。") from error
            records.append((row_id, question, answer))
            last_id = row_id
        params["id"] = f"gt.{last_id}"

    if not records:
        raise LookupErrorMessage("資料表目前沒有可查詢的問答，請確認 CSV 已匯入且伺服器具有讀取權限。")
    return records, np.stack(vectors)


@st.cache_data(ttl=300, show_spinner=False)
def load_local_knowledge_base():
    # The CSV is the original source of the imported Supabase rows.
    try:
        with (ROOT / "qa_512.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError("Empty CSV")
        records = [(int(row["id"]), row["question"], row["answer"]) for row in rows]
        vectors = np.stack([normalized_vector(row["embedding"]) for row in rows])
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        raise LookupErrorMessage("本機 qa_512.csv 也無法讀取。") from error
    return records, vectors


def find_answer(question):
    model = load_model()
    try:
        query_vector = normalized_vector(next(model.query_embed(question)))
    except Exception as error:
        raise LookupErrorMessage("無法將問題轉成 512 維向量，請重新送出查詢。") from error

    source_name = "Supabase 知識庫"
    note = ""
    try:
        records, matrix = load_knowledge_base()
    except LookupErrorMessage as remote_error:
        try:
            records, matrix = load_local_knowledge_base()
        except LookupErrorMessage as local_error:
            raise LookupErrorMessage(f"{remote_error} {local_error}") from local_error
        source_name = "本機知識庫"
        note = f"已改用本機 qa_512.csv。{remote_error}"

    # Both sides are unit vectors, so the dot product is cosine similarity.
    scores = matrix @ query_vector
    index = int(np.argmax(scores))
    if scores[index] < MIN_SIMILARITY:
        return {
            "role": "assistant",
            "text": "知識庫裡沒有找到足夠相關的問答。可以補上房屋類型、施工項目或遇到的狀況，再試一次。",
            "note": note,
        }
    row_id, source_question, answer = records[index]
    return {
        "role": "assistant", "text": answer, "source": f"{source_name} #{row_id} · {source_question}", "note": note,
    }


PAGE_STYLE = """
<style>
  .stApp {background: #f1f5f4; color: #163c39;}
  [data-testid="stHeader"] {background: transparent;}
  .stMainBlockContainer {max-width: 72rem; padding-top: 2.4rem; padding-bottom: 2.4rem;}
  .qa-hero {position: relative; overflow: hidden; isolation: isolate; padding: 2.5rem 2.8rem;
    border-radius: 1.3rem; background: linear-gradient(112deg, #0a3336, #145c56); color: #f2fffc;}
  .qa-hero::after {content: ""; position: absolute; z-index: -1; width: 19rem; height: 19rem;
    right: 1rem; top: -4rem; transform: rotate(-22deg); opacity: .40;
    background: repeating-radial-gradient(circle at center, transparent 0 15px, #8ddac5 16px 17px);
    mask-image: linear-gradient(90deg, transparent, black 48%);}
  .qa-hero h1 {margin: 0; padding: 0; color: #fff; font: 740 clamp(1.7rem, 4vw, 2.8rem)/1.25 system-ui, sans-serif;}
  .qa-hero p {margin: .9rem 0 0; max-width: 32rem; color: #d6eee7; line-height: 1.65;}
  .qa-panel-title {font: 720 1.2rem/1.4 system-ui, sans-serif; color: #153d38; margin: .55rem 0 .15rem;}
  .st-key-conversation {border: 1px solid #d5e4df; border-radius: .95rem; background: #fff;}
  .qa-message {display: flex; gap: .65rem; align-items: flex-start; margin: .3rem 0;}
  .qa-user {flex-direction: row-reverse;}
  .qa-avatar {display: grid; place-items: center; flex: 0 0 2.15rem; height: 2.15rem; border-radius: .65rem;
    font: 700 .75rem/1 system-ui, sans-serif; background: #dbeee6; color: #176055;}
  .qa-user .qa-avatar {background: #f2eae0; color: #65482b;}
  .qa-bubble {min-width: 0; max-width: min(86%, 42rem); padding: .7rem .95rem; border-radius: .25rem .9rem .9rem;
    background: #edf5f1; color: #173d36; overflow-wrap: anywhere;}
  .qa-user .qa-bubble {background: #176052; color: #fff; border-radius: .9rem .25rem .9rem .9rem;}
  .qa-bubble strong {display: block; font-size: .78rem; margin-bottom: .25rem;}
  .qa-bubble p {margin: 0; line-height: 1.65; white-space: pre-wrap;}
  .qa-bubble small {display: block; margin-top: .55rem; padding-top: .5rem; border-top: 1px solid #cbded6;
    color: #375f53; line-height: 1.5;}
  .st-key-search_form {background: #fff; border: 1px solid #d5e4df; border-radius: .9rem;}
  .st-key-search_form label {color: #193e39;}
  .st-key-search_form [data-baseweb="input"] {background: #f6f9f7; border-color: #bbcfc6;}
  .st-key-search_form input {color: #193e39; -webkit-text-fill-color: #193e39;}
  .st-key-search_form input::placeholder {-webkit-text-fill-color: #57746a;}
  .st-key-search_form button {background: #176052; border: 1px solid #176052; color: #fff; font-weight: 700;}
  .st-key-search_form button:hover {background: #0a4239; border-color: #0a4239; color: #fff;}
  .st-key-examples {padding: .85rem 1rem 1rem; background: #e6f0eb; border-radius: .95rem;}
  .st-key-examples button {justify-content: flex-start; text-align: left; background: #fff; color: #1b4840;
    border-color: #cddfd6; min-height: 2.8rem;}
  .st-key-examples button:hover {background: #f4faf7; border-color: #629486; color: #15584c;}
  .qa-reminder {margin-top: .55rem; padding: .8rem 1rem; border-left: 3px solid #619084;
    color: #385b52; background: #e7efeb; border-radius: .25rem .65rem .65rem .25rem;}
  .qa-reminder p {margin: .15rem 0 0; line-height: 1.55;}
  @media (max-width: 640px) {
    .stMainBlockContainer {padding-top: 1.65rem;}
    .qa-hero {padding: 1.6rem 1.25rem;}
    .qa-hero::after {right: -9rem; opacity: .22;}
  }
</style>
"""


def render_message(message):
    user = message["role"] == "user"
    label = "你" if user else "裝修客服"
    details = [escape(message[key]) for key in ("source", "note") if message.get(key)]
    source = '<small>' + '<br>'.join(details) + '</small>' if details else ""
    # Escape text from users and Supabase before placing it in the chat markup.
    st.html(
        f'<article class="qa-message {"qa-user" if user else ""}">'
        f'<span class="qa-avatar" aria-hidden="true">{"你" if user else "AI"}</span>'
        f'<div class="qa-bubble"><strong>{label}</strong><p>{escape(message["text"])}</p>{source}</div></article>'
    )


def set_example(question):
    st.session_state["question"] = question


def main():
    st.set_page_config(page_title="AI 線上客服系統", layout="wide")
    st.html(PAGE_STYLE)
    st.html(
        '<header class="qa-hero"><h1>AI 線上客服系統</h1>'
        '<p>輸入室內裝修問題，從問答知識庫查找預算、施工與驗收的相關資訊。</p></header>'
    )

    # Keep each browser session's conversation separate across Streamlit reruns.
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "text": "你好！你想了解哪一項室內裝修問題？可以直接輸入，或選用一個範例。"}
        ]

    chat, examples = st.columns([2.6, 1], gap="medium")
    with chat:
        st.html('<h2 class="qa-panel-title">客服對話</h2>')
        conversation = st.container(height=360, border=True, key="conversation", autoscroll=True)
        with conversation:
            for message in st.session_state.messages:
                render_message(message)

        with st.form("search_form", clear_on_submit=True):
            question = st.text_input("你的問題", placeholder="例如：老屋翻新前要準備什麼？", max_chars=300, key="question")
            submitted = st.form_submit_button("送出查詢", type="primary")
        if submitted:
            question = question.strip()
            if not question:
                st.warning("請先輸入想查詢的問題。")
            else:
                user_message = {"role": "user", "text": question}
                st.session_state.messages.append(user_message)
                with conversation:
                    render_message(user_message)
                    with st.spinner("正在比對知識庫…"):
                        try:
                            reply = find_answer(question)
                        except LookupErrorMessage as error:
                            reply = {"role": "assistant", "text": str(error)}
                    st.session_state.messages.append(reply)
                    render_message(reply)

    with examples, st.container(key="examples"):
        st.html('<h2 class="qa-panel-title">範例問題</h2>')
        for topic, question in EXAMPLE_QUESTIONS:
            st.button(f"{topic} · {question}", width="stretch", on_click=set_example, args=(question,))

    st.html(
        '<aside class="qa-reminder" aria-label="使用提醒"><strong>使用提醒</strong>'
        '<p>此模型僅供教學展示。回覆來自裝修問答知識庫，實際施工與報價請向專業人員確認。</p></aside>'
    )


if __name__ == "__main__":
    main()

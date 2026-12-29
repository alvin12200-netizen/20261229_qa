# AI 線上客服系統

這是用 Streamlit 製作的室內裝修問答頁面。使用者可以輸入問題或選用範例，送出後會在對話氣泡中看到最相關的知識庫答案，以及該答案對應的問答編號與原始問題。

## 本機啟動

以下命令使用 Windows PowerShell。專案已經有 `.venv` 時，從安裝指令開始即可。已在 Python 3.13 驗證。

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

確認 `main.py` 同目錄的 `.env` 包含以下兩個設定。已有 `.env` 時可沿用原本的值。金鑰由 Streamlit 伺服器讀取，請勿提交到版本庫。

```dotenv
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=sb_secret_your_key
```

Supabase 須有 `public.interior_renovation_qa`，並包含 `id`、`question`、`answer` 和 `embedding`。如果尚未匯入，可依序在 SQL Editor 執行 `supabase_sql_editor/` 內的 `01` 到 `04`。本程式沿用 `schema_preview.py` 的連線設定讀取方式。若 Supabase 回傳權限錯誤、連線失敗或沒有資料，頁面會改用同目錄的 `qa_512.csv` 並標示來源。

如果 Supabase 回傳 HTTP `403` 和 PostgreSQL `42501`，在 Supabase SQL Editor 執行以下指令，授予伺服器所用的 `service_role` 讀取這四個欄位的權限。

```sql
grant select (id, question, answer, embedding)
on table public.interior_renovation_qa to service_role;
```

```powershell
.venv\Scripts\python.exe -m streamlit run main.py --server.address 127.0.0.1
```

開啟 <http://127.0.0.1:8501>。可輸入「裝修費用通常怎麼計算？」並按 **送出查詢**，確認答案下方出現 `知識庫 #1`。重新整理頁面會開始新的對話。

## 查詢流程

1. 用 FastEmbed 在本機執行 `BAAI/bge-small-zh-v1.5`，將每個問題轉成 512 維向量。若已有 `.venv/.fastembed_cache`，程式會沿用該目錄。首次缺少模型時，需要網路下載模型。
2. 透過 Supabase Data API 分頁讀取現有問答與向量，在 Streamlit 伺服器端快取 5 分鐘。使用者輸入的問題與查詢向量留在 Streamlit 伺服器端。
3. 以餘弦相似度比對查詢向量與資料表向量，返回分數最高的原始答案。最高分低於 `0.67` 時，頁面會請使用者補充問題。這是展示用的相似度門檻。

## 常見問題

- **載入模型失敗**。確認首次啟動可下載模型，或確認既有模型快取可讀取。
- **資料表無法讀取**。確認 `.env` 指向已匯入問答的專案，並檢查金鑰與資料表讀取權限。
- **更新 Supabase 後仍看到舊答案**。資料最多快取 5 分鐘，可重新啟動 Streamlit 立即載入新資料。

此模型僅供教學展示。實際施工與報價請向專業人員確認。

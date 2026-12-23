# Qwen3-8B KV Cache 壓縮

這是 NYCU KV Cache Compression Hackathon（2026/12/11–12/13）的解法與實驗紀錄。

題目要把 Qwen3-8B 長文 prefill 之後的 KV cache 壓成 bytes，再還原回去。評分規則：
- 線上 performance 必須 **≥ 95**（以未壓縮為 100）。
- 在這個前提下，**壓縮率越高越好**。
- 評分機是 query-agnostic：壓縮時看不到問題，問題在解壓縮之後才給。

## 最終成績

| 繳交 | 壓縮率 | performance | 平均保留 token 比例 | 每題時間 |
| --- | --- | --- | --- | --- |
| **sub38（#1452）** | **250.15×** | **98.76** ✅ | 79.49% | 3.04 s |

最終版程式是 [`solution/compress.py`](solution/compress.py)，所有參數都已固定在檔案裡。

## 方法

整條流程只在**壓縮端**用模型，解壓縮端不呼叫模型。

1. **挑 token**：用 KVzip 式的 query-agnostic 重要度幫每個（層, kv-head, token）打分數，再做全域 top-k。一般長文保留約 20%。
2. **補償 token**：每個（層, head）用一個合成 token 代表被丟掉的位置，數量 = 丟掉數 × 0.3。
3. **依文章格式調整保留量**：
   - **模板 KV**：共用的文章前綴在解壓縮時重算，不存。
   - **針句**：只保留在 KVzip 分數最高的 50% 個（層, kv-head）。
   - **清單改寫**：清單改寫成「KEY: VALUE」再 prefill，保留 22%。
   - 開頭 24 個 token（任務說明）一律保留。
4. **量化**：
   - K 先去掉 RoPE，再做每 head 的 PCA。
   - K / V 用每層一組的步長做純量量化，平均約 1.0 bit / 元素（K ≈ 0.6，V ≈ 1.4）。
5. **跨層預測**：用上一層已還原的 V 預測這層 V，再用這層 V 預測 K，只編殘差。這是閉迴路，誤差不會累積；預測矩陣存在 `assets.pt`。
6. **熵編碼**：參數化機率模型的 rANS，保留位置表用二元 rANS，外層再包一層 lzma。

## 線上繳交紀錄（節錄）

| 繳交 | 方法 | 壓縮率 / perf |
| --- | --- | --- |
| sub2 | 全部保留，只做量化 + 熵編碼 | 9.73× / 98.29 ✅ |
| sub3 | KVzip 保留 25% | 43.91× / 99.66 ✅ |
| #504 | 保留 20% + 跨層預測 | 76.12× / 97.89 ✅ |
| #616 | 依文章格式保留 + 補償 | 173.43× / 96.26 ✅ |
| #1141 sub25 | 單一 key 命中題保留 0% + 無損打包 | 196.49× / 96.26 ✅ |
| sub35 | + 開頭 24 token 強制保留 | 201.29× / 97.92 ✅ |
| **#1452 sub38** | **+ 模板 KV + 針句只留 50% head + 清單改寫 22%** | **250.15× / 98.76 ✅** |
| #1473 sub42 | sub38 + 問答保留 18% + 問答 K 步長 ×2 | 306.14× / 81.52 ❌ |
| sub46 | sub38 + 問答保留 18%（K 不動）+ 清單 20% | 沒過門檻 |

完整的數據和分析在 [`docs/RESULTS.md`](docs/RESULTS.md) 和 [`docs/notes/PROGRESS_1213.md`](docs/notes/PROGRESS_1213.md)。

## 學到的事

- **刪 token 是壓縮率的主要來源，也是主要的失分來源。** 量化和熵編碼做到後來，無損的部分只剩 2–3% 可以擠。
- **線上問答對 K 的精度非常敏感。** sub42 只把問答的 K 步長放粗 ×2，線上就從 98.76 掉到 81.52；本地的 RULER、LongBench、擾動資料完全看不出來。
- **先確認評分流程每一步看到什麼。** 第一版依問題挑 token，線上只拿 10.92，因為評分機在壓縮之後才給問題。
- **調參只用 dev**，另外留一份沒碰過的 holdout 和分布外資料，交之前再驗證。

## 目錄

| 路徑 | 內容 |
| --- | --- |
| `solution/compress.py` | 最終繳交版（sub38），參數固定 |
| `solution/compress_dev_v59.py` | 開發版，可以用 `KVC_*` 環境變數調整參數 |
| `kvh/` | 實驗工具：評分 harness、precheck、calibration（產生 `assets.pt`）、rANS、各種觀察和探測腳本 |
| `scripts/` | 建版 / 驗證腳本（`build_sub.sh`、`validate_sub.sh`）、每版的參數設定（`E_*.env`）、各版的 patch |
| `docs/METHODS.md` | 有效 / 無效方法總表 |
| `docs/RESULTS.md` | 詳細實驗數據 |
| `docs/notes/` | 比賽期間的進度紀錄、狀態、瓶頸分析 |

## 沒有放進來的東西

- **模型權重**：Qwen3-8B，請從 Hugging Face 下載。
- **資料**：RULER / LongBench 測試資料（`data/`）。
- **`assets.pt`**（約 89 MB）：存 PCA 基底、預測矩陣和補償向量。可以用 `kvh/calibrate.py` 在 calibration 資料上重新產生。
- 壓縮後的 blob 和實驗快取。

## 環境

- 1× NVIDIA A6000（48 GB）。
- PyTorch + transformers；`scripts/setup.sh` 是環境安裝腳本。
- 每題壓縮 + 解壓縮約 3 秒，峰值顯存約 23 GB。

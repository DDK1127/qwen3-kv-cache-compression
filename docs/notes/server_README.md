# KV Cache 壓縮黑客松（Qwen3-8B）實驗紀錄

這個目錄對應 lab server（A6000）上的 `~/kv-hackathon`，由 `publish.sh` 同步。只包含程式碼、設定和小型結果檔；模型、RULER 資料（`data/`）、壓縮後的 blob 和 `assets.pt` 都沒有放進來（`assets.pt` 可用 `kvh/calibrate.py` 重新產生）。

詳細的實驗數據和分析在 [`RESULTS.md`](RESULTS.md)；有效 / 無效方法的快速總表、排程中的實驗和參考論文在 [`METHODS.md`](METHODS.md)。

**兩條開發線（12/12 起分開）**

| 分支 | 內容 |
| --- | --- |
| `kv-hackathon`（本分支） | **一般方法**：不看文章格式，任何長文都適用。目前是 `subs/v17` |
| `kv-struct` | **激進版**：依 RULER 文章格式保留答案句，其餘幾乎全丟（線上 #611 173.43×）。說明見該分支的 `STRUCT.md` |

## 比賽重點

- **壓縮率** = Σ 原始 bf16 KV bytes ÷ Σ `torch.save(compress() 的輸出)` bytes。
- **Performance** = 100 × Σ 壓縮後得分 ÷ Σ 未壓縮得分。≥95 才進排名，再依壓縮率排序；決賽另加隱藏測資，低於 60 會被扣分。
- **評分流程不給問題（query-agnostic）**：`compress()` 只看得到 chat 前綴加文章；問題和 assistant 開頭要到 `decompress()` 之後才餵進模型。在 compress 階段用到問題的方法一定會崩（見 sub1）。
- 限制：每題 60 秒（含 prefill、observe_prefill、compress、序列化、decompress、decode）；RTX 5090 32 GB，模型約佔 16.4 GB；decompress 不可呼叫模型；hook 必須在 compress 結束前移除；`self` 除了 `self.model` 不可引用權重；per-head mask `[1,8,L]` 不計入大小。超時、OOM、執行錯誤都算一次失敗的繳交。

## 繳交紀錄

| 版本 | 方法 | 本機結果 | 線上結果 |
| --- | --- | --- | --- |
| sub1（v2） | 依 prompt 尾端（誤以為是問題）+ lookahead 挑 token；K/V 4-bit | 問題在後只有 4.5 | 186.85× / **10.92** ❌ |
| sub2（v5） | 保留全部 token；轉換編碼 + rANS，步長 2.0 | holdout 10.03× / 98.3 | 9.73× / 98.29 |
| sub3（v8h，`subs/cand_safe25`） | KVzip 保留 25% + 每層 safe 步長 + 防護機制 | holdout 46.1× / 101.3；final 46.07× / 96.6 | **43.91× / 99.66** |
| sub4 = A（v11，`subs/sub4_mid25a6`） | KVzip 保留 25% + 每層 mid 步長 + 動態保留量 | holdout 約 62.8× / 97.1；final 62.5× / 92.3 | **56.11× / 98.24** |
| sub5 = E（v11，`subs/sub4_s725a6`） | KVzip 保留 25% + 每層 s7 步長 + 動態保留量 | holdout 約 58× / 97.8；final 56.9× / 97.8 | 51.11× / 98.49 |
| sub6 候選（v11，`subs/sub6_midev25a6`） | KVzip 保留 25% + **刪 token 下量的** mid 步長 + 動態保留量 | holdout 68.9× / 98.9 | 預估約 61.5× |
| #486（`subs/sub7_midev23a6`） | KVzip 保留 23% + mid_ev 步長（V 較粗）+ 動態保留量 | holdout 96.3 | 66.60× / **86.89** ❌ |
| **#504**（隊友 v13，`subs/jyun_v13_kmvs20`） | KVzip 保留 20% + kmvs 步長（K mid / V safe）+ 跨層預測 + 二元 rANS 遮罩 | holdout-70 77.2× / 95.0 | **76.12× / 97.89**（一般方法目前最佳） |
| #510（隊友 v13，`subs/jyun_v13_kmvs18`） | 同上，保留 18% | holdout-70 85.2× / 93.8 | 84.03× / **92.06** ❌ |
| sub8 候選（v14，`subs/sub8_cand`） | kmvs20 + 逐維度預測開關（PGATE） | holdout-70 77.7× / 94.9 | — |
| #611（激進版 sub9，`kv-struct` 分支） | kmvs20 + 補償 0.3 + 格式感知保留 | holdout-70 136.3× / 98.4 | **173.43× / 94.59**（差 0.41） |
| sub11 候選（v18，`subs/sub11_cand`） | KVzip 保留 15% + kmvs + 補償 0.3 + **事實探針強制保留 2%**（一般方法） | dev 98.6× / 嚴格 97.0；holdout-70 97.0× / 96.0 | #820：95.77× / **90.58** ❌（holdout 高估 5.4） |

- 線上 30 題沒有重複性文章（niah_single_1、vt），動態保留量在線上不起作用（保留比例一直是 25.04%）。含動態保留量的版本：線上 ≈ holdout × 0.893 ≈ final × 0.90。
- 線上 performance 大致跟 holdout 差不多（±1.5），比我們的 final 驗證集寬鬆。
- **保留比例低於 20% 或 V 變粗時，線上掉得比 holdout 多**（#486：holdout 96.3 → 線上 86.89；#510：93.8 → 92.06）。現在的門檻是 holdout-70 ≥ 95.5–96，且 V 不比 kmvs 粗。
- 一般方法的線上壓縮率 ≈ holdout-70 × 0.986。
- **保留 15–18% 時 holdout 的 perf 很不穩**（同 70 題：15% 96.0、16% 95.0、17% 94.5、18% 92.8；臨界題會因為量化誤差抄錯 UUID 或答案來回跳），sub11 線上掉到 90.58。一般版保留比例低於 20% 時，holdout 要留更大的安全邊際。

## 方法

1. **固定前綴不存**：`<|im_start|>user\n` 3 個 token 的 KV 在 `__init__` 預先算好。
2. **轉換**：key 先去掉 RoPE，依 RoPE 配對的 query 能量加權；value 用 o_proj 的 M^{1/2} 加權（M = Σ_g W_o,gᵀ W_o,g）。之後投影到每層每個 head 的固定 PCA 基底（只用 wikitext-2 train 校正）。
3. **量化**：四捨五入（不用死區，死區會讓 performance 崩到 60–80）。
4. **熵編碼**：靜態 rANS，Triton 在 GPU 上執行；每個（層、K/V、head、PCA 維度）一條資料流。
5. **KVzip 挑 token（v6 起）**：compress 時讓模型「重述文章」，以重述時每個 KV 得到的最大 attention 當重要度；跨層、跨 head 全域排序，保留 `KVC_KEEP` 比例，sink 一律保留。全程只用文章。
6. **兩層精度（v7 起）**：排名在 `KVC_KEEP` 之後的 `KVC_LO` 比例不刪，改用 `KVC_LOMUL` 倍步長保存。
7. **每層步長（KVTC 式）**：`kvh/observe_sens.py` 實際量化每一層的 K 或 V、量端到端 KL；`kvh/alloc.py` 依 rate–distortion 分配步長，產生 `runs/steps_{safe,s7,mid,eq,agg}.pt`（總失真分別是統一步長 2 的 0.6 / 0.7 / 0.8 / 1.0 / 1.4 倍）。
   - **刪 token 下量測**（`observe_sens.py --keep 0.25`）：量測時套用 KVzip 25% 的保留遮罩，位元率只算保留的 token，產生 `runs/steps_*_ev.pt`。同樣 performance 下比原本的表壓縮率高約 19%。
8. **v8h 防護**：KVzip 有 30 秒預算，超時或 OOM 時退回保留全部；`__init__` 做 rANS 自我測試；編碼器對每條資料流搜尋最佳尺度參數（無損，+2–5%）。
9. **v10**：兩參數機率模型（中心機率 p0 + Laplace 尾巴，無損 +2–3%）；`KVC_STEPS2` 逐分量步長；動態保留量 `KVC_ADAPT_TAU`（KVzip 分數普遍很低的重複性文章自動少留，最低 3%）。
10. **v11**：兩層精度時，位置表合併成三值表再用 rANS 編碼（無損 +2.3%）；Compactor 式 key leverage 加權 `KVC_LEV`（實驗中）。
11. **凍結**：`kvh/make_sub.py` 把環境變數設定寫死成常數、移除本機專用的分數快取，產生要上傳的 `compress.py`。
12. **v13 / v14（隊友 v13 合併）**：跨層預測 `KVC_PRED`（上一層已還原的 V 經低秩矩陣預測這層 V，再用這層 V 預測 K，只編殘差；閉迴路，矩陣在 `assets.pt`）、二元 rANS 遮罩 `KVC_RMASK`、依長度調整保留比例 `KVC_KEEP_SLOPE`、逐維度預測開關 `KVC_PGATE`。kmvs 步長表（K mid / V safe）是目前的基準。
13. **v15（暫停）**：Attention Matching，用最小平方重算保留的 V、用重複 key 補注意力總量。量化後重算的 V 出現極端值，暫停。
14. **v17（一般版，目前）**：v14 加上
    - **補償 token**（`KVC_COMP`）：每（層, head）把被刪 token 的 K/V 平均存成一個 fp16 向量，還原時複製「被刪數量 × COMP」份，補回 softmax 分母裡被刪部分的注意力總量。holdout-70：kmvs20 77.2× / 95.0 → 補償 0.3：76.6× / 98.4。
    - **分段補償**（`KVC_COMP_SEG`）：每約 N 個 token 一段，各存一個平均，避免 RoPE 後的 key 在整篇平均時把位置資訊抵消（待測）。
    - **上一層 K 預測**（`KVC_KK`，`kvh/fit_kk.py` 在自己的校正文字上閉迴路擬合，assets 98.0 MiB）：dev 位元只省 1.9%，先保留為選項。

## 資料切分（防過擬合）

| 名稱 | 題數 | 用途 |
| --- | --- | --- |
| quick | 26 | 快速冒煙測試 |
| dev | 56 | 調參數（12/11 下午起不再使用） |
| holdout | 82 | 篩選候選 |
| final | 54 | 只做繳交前確認（seed 90210，和其他組都不重疊） |
| calib | 27 | 只用來估每層敏感度（步長分配） |
| lb30 | 30 | LongBench-E（hotpotqa、multifieldqa_en，隊友整理），非 RULER 的分布外檢查；未壓縮只有 12/30 拿分，只當輔助 |

全部來自 [simonjegou/ruler](https://huggingface.co/datasets/simonjegou/ruler)（4k、8k、16k），依來源 id 互不重疊，長度 4000–16384 tokens。產生方式：`kvh/make_dev.py`、`kvh/make_holdout.py`、`kvh/make_calib.py`、`kvh/make_final.py`。

## 目前狀態（12/12 16:05）

- GPU 0 給隊友；我們的實驗在 **GPU 1**（`queue/runner.sh`，tmux `kvh`）。
- 一般版新方法：**事實探針強制保留**（v18，見 `RESULTS.md` §15）。問模型「What are the most important facts in the text above?」，把它回答時最注意的前 2% token 在所有 head 強制保留。dev 98.6× / 嚴格 97.0，holdout-70 部分結果 97.2× / 96.1（kmvs20 是 77.2× / 95.0）。
- `subs/sub11_cand` 已凍結並通過 precheck，待 holdout-70 跑完確認。
- 用 KVzip 分數集中度或文章 NLL 決定每題保留量行不通（分不開，或只是吃到 RULER 的填充文章）。正在測「事實密度」開關，關鍵是 LongBench 不能掉分。
- 排隊中：散文類能壓多低、LongBench 安全檢查、兩組一次只改一處的消融實驗。

## 繳交前檢查流程（12/11 23:20 起，12/12 更新門檻）

1. **holdout 70 題**：`kvh.sweep ... --skip_tasks niah_single_1,vt`。線上 30 題沒有重複性文章，所以這 70 題的壓縮率 × 0.98 ≈ 線上壓縮率（sub3、A、E 實測誤差 < 2%）；performance 目標 ≥ 95 左右，線上大致落在 holdout ±1.5。
2. **凍結**：`kvh.make_sub` 產生不讀環境變數的 `compress.py`。
3. **precheck**：`kvh.precheck subs/NAME 29`，用凍結檔案在 29 GB 上限下跑 4k / 8k / 16k 三題完整流程（上傳規則、語法、hook、權重引用、`torch.load(weights_only=True)`、decompress 不得呼叫模型、時間 ≤ 30 s、記憶體峰值 ≤ 27 GB）。
4. final 驗證集不再必跑：它比線上嚴格（A：final 92.3，線上 98.24），只在全新程式第一次上線前當參考。

## 在 server 上執行

- 環境：`setup.sh`（Python 3.13、與比賽相同版本的套件）。
- 嚴格評估（compress 和 decompress 分兩個 process，和評分機相同）：`python -m kvh.run_eval --sub subs/X --data data/final.jsonl --out runs/F_X --ref runs/refA_final`
- 多組設定掃描：`python -m kvh.sweep --sub subs/v11 --data data/holdout.jsonl --ref runs/refA_holdout --name NAME --cfg "tag:KVC_KEEP=0.25 KVC_STEPS=runs/steps_safe.pt"`（`--tasks a,b` 只跑指定題型）
- 凍結繳交版本：`python -m kvh.make_sub subs/v11 subs/NAME KVC_KEEP=0.25 KVC_STEPS=runs/steps_mid.pt KVC_ADAPT_TAU=0.006`
- 繳交前檢查（模擬評分機，限制 GPU 記憶體）：`python -m kvh.precheck subs/NAME 29`
- 分析：`kvh.summarize`（題型、長度、嚴格指標）、`kvh.boot`（30 題線上低於 95 的機率）、`kvh.preds2log`、`kvh.final_items`（逐題比較）、`kvh.check_identical`（兩版還原是否逐位元相同）、`kvh.size_breakdown`（位元組組成）。
- 佇列：`queue/`（GPU 0，tmux `kvh`）、`queue1/`（GPU 1，tmux `kvh1`）。把 `.sh` 放進 `pending/` 依檔名順序執行（en_US 排序會忽略標點，命名用 `4183_...` 這種純數字開頭）；輸出在 `logs/job_*.log`；暫停的工作放在 `hold/` 或 `parked/`。
- 合併逐題結果（例如非結構題目沿用舊的 run）：`python -m kvh.comb data/holdout.jsonl niah_single_1,vt logs/A.log:cfg logs/B.log:cfg`
- 壓縮品質快篩（KL、答案邊際、翻轉題數）：`python -m kvh.kl_eval --sub subs/v17 --data data/calib.jsonl --name NAME --cfg "tag:..."`
- 上一層 K 預測擬合：`python -m kvh.fit_kk --sub subs/v17 --out runs/assets_kk.pt --rank 32 64 --env "..."`

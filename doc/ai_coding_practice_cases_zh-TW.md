# AI Coding 自我練習：5 個 30 分鐘題目

搭配 [AI Coding 面試指南](ai_coding_interview_guide_zh-TW.md) 使用。每題都設計成 **30 分鐘內可完成**，只用標準函式庫 + 測試框架（Python 建議 `pytest`，其他語言自選）。

每題都埋了 **AI 很容易寫錯的地方**，列在每題最後的「做完再看」。先不要偷看，做完再對答案，看看你自己抓到了幾個。

---

## 練習規則

| 規則 | 原因 |
|---|---|
| 設 30 分鐘計時器，時間到就停 | 模擬面試壓力，練習收斂 |
| 錄螢幕 + 全程講出來（think aloud） | 回看時才知道自己在哪裡卡住 |
| 保留完整 AI 對話紀錄 | 檢討 prompt 品質 |
| 每完成一步就 `git commit` | 練習小步、可回溯 |
| 不准刪除或修改測試讓它通過 | 測試代表需求 |
| 結束後用 10 分鐘自評（見最後的自評表） | 練習的價值在檢討 |

建議時間分配：

| 階段 | 時間 |
|---|---|
| 讀題、寫下假設與邊界情況 | 3–5 分 |
| 先寫（或請 AI 寫）測試，並親自檢查 assertion | 5 分 |
| 小步實作 + 每步跑測試 | 15 分 |
| 自我 review、補邊界測試、寫下已知限制 | 5 分 |

---

## Case 1：Rate Limiter（限流器）

**難度**：★★☆　**主題**：演算法、時間處理、並行

### 需求

實作一個依 key（例如使用者 ID）限流的 rate limiter：

```python
class RateLimiter:
    def __init__(self, capacity: int, refill_rate: float, clock=None): ...
    def allow(self, key: str) -> bool: ...
```

- 使用 **token bucket**：每個 key 最多存 `capacity` 個 token，每秒補充 `refill_rate` 個。
- `allow()` 有 token 就扣 1 並回傳 `True`，否則回傳 `False`。
- 不同 key 之間互不影響。
- `clock` 可注入（用於測試），預設使用系統時間。
- 必須是 thread-safe。

### 驗收條件

- [ ] capacity=3 時，同一瞬間連續呼叫：前 3 次 True，第 4 次 False
- [ ] 等待 1 / refill_rate 秒後，可再通過 1 次
- [ ] 長時間閒置後，token 不會超過 capacity
- [ ] 兩個 key 各自計算
- [ ] 測試不使用 `time.sleep`（用假時鐘）
- [ ] 10 個 thread 同時呼叫 100 次，通過次數不超過預期

### 延伸（有時間再做）

- 改成 sliding window log，並比較兩者的記憶體與精確度取捨。
- 回傳「還要等幾秒」（`retry_after`）。

<details>
<summary><b>做完再看：AI 常見錯誤</b></summary>

1. **用 `time.time()` 而不是 `time.monotonic()`**：系統時間被校正（NTP）時會往回跳，導致 token 計算錯誤。
2. **補充 token 時沒有 `min(capacity, ...)`**：閒置很久後瞬間爆量。
3. **把 token 存成整數**：`refill_rate=0.5` 時，每次只過 1 秒會算出 0 個 token，永遠補不回來。應存浮點數或記錄上次補充時間。
4. **有 lock 但範圍不對**：只鎖了「建立 bucket」，沒有鎖「讀取 → 扣除」，造成 race condition。
5. **key 無限累積造成記憶體洩漏**：上線要考慮清除閒置 key（說出來即可，不一定要實作）。
6. **測試依賴 `sleep`**：測試又慢又不穩定。
</details>

---

## Case 2：Load Balancer（負載平衡器）

**難度**：★★☆　**主題**：演算法選擇、狀態管理、失敗處理

### 需求

```python
class LoadBalancer:
    def __init__(self, backends: list[str], strategy: str = "round_robin"): ...
    def pick(self) -> str: ...
    def mark_down(self, backend: str) -> None: ...
    def mark_up(self, backend: str) -> None: ...
    def add(self, backend: str, weight: int = 1) -> None: ...
    def remove(self, backend: str) -> None: ...
```

- 支援兩種策略：`round_robin`、`weighted_round_robin`。
- `mark_down` 的節點不會被選到；`mark_up` 後恢復。
- 可在執行期間新增 / 移除節點。
- 必須是 thread-safe。

### 驗收條件

- [ ] 3 個節點輪詢，6 次呼叫中每個節點剛好 2 次
- [ ] 權重 A=5、B=1、C=1：7 次呼叫中 A 5 次、B 與 C 各 1 次
- [ ] 加權輪詢的分佈要「平滑」（不能連續 5 次 A 再 B、C）
- [ ] 某節點 down 之後不會被選到，順序仍然合理
- [ ] 所有節點都 down 時，行為明確（例外或回傳 None，並寫進文件）
- [ ] 輪詢中途 `remove` 節點不會 IndexError

### 延伸

- 加入 `least_connections` 策略（需要 `release(backend)`）。
- 連續失敗 N 次自動 `mark_down`（被動健康檢查）。

<details>
<summary><b>做完再看：AI 常見錯誤</b></summary>

1. **加權輪詢用「重複展開清單」的做法**：`[A,A,A,A,A,B,C]` 會造成連續打同一台。應使用 smooth weighted round robin（nginx 演算法：每輪 current += weight，選最大者，再減去 total）。
2. **index 在移除節點後越界**：`self.i % len(backends)` 在 `len` 變小後跳過或重複節點，甚至 `len == 0` 時 `ZeroDivisionError`。
3. **全部 down 時無限迴圈**：為了跳過 down 節點寫 `while`，全部 down 時永遠找不到。
4. **權重 0 或負數沒有驗證**。
5. **`pick()` 沒有加鎖**：多 thread 下 index 遞增有 race condition。
6. **mark_down 不存在的節點時靜默忽略**：是否該報錯要做決定並說明。
</details>

---

## Case 3：LRU Cache + TTL

**難度**：★★☆　**主題**：資料結構、時間複雜度、過期策略

### 需求

```python
class LRUCache:
    def __init__(self, capacity: int, ttl_seconds: float | None = None, clock=None): ...
    def get(self, key): ...          # 不存在或過期回傳 None
    def put(self, key, value) -> None: ...
    def delete(self, key) -> bool: ...
    def __len__(self) -> int: ...
```

- `get` / `put` 都必須是 **O(1)**。
- 超過 capacity 時淘汰最久未使用的項目。
- 設定 TTL 時，過期的項目視為不存在。
- **不准**直接用 `functools.lru_cache`；可以用 `OrderedDict`，但要能說明它底層怎麼做到 O(1)。

### 驗收條件

- [ ] capacity=2：put(a), put(b), get(a), put(c) → b 被淘汰，a 還在
- [ ] put 已存在的 key 會更新值，**也算一次使用**
- [ ] TTL 到期後 `get` 回傳 None，`len` 不包含過期項目
- [ ] 值本身是 `None` 時，要能和「不存在」區分（請自行設計 API）
- [ ] capacity=0 的行為明確

### 延伸

- 不用 `OrderedDict`，手寫 hash map + 雙向鏈結串列。
- 加上 hit / miss 統計。

<details>
<summary><b>做完再看：AI 常見錯誤</b></summary>

1. **put 既有 key 時沒有移到最新**：更新值卻還是被當成最舊的淘汰。
2. **淘汰時沒考慮過期項目**：cache 滿了，裡面一半是過期資料，卻淘汰了未過期的項目。應先清掉過期的。
3. **`__len__` 包含過期項目**。
4. **用 `time.time()`** 而不是 monotonic clock（同 Case 1）。
5. **`get` 回傳 None 造成歧義**：存的值就是 None 時無法區分。可用 sentinel 或 `get(key, default)`。
6. **惰性過期的 `__len__` 變成 O(n)**：要能說出這個取捨。
7. **手寫鏈結串列時，刪除頭 / 尾節點沒有更新 head / tail 指標**。
</details>

---

## Case 4：N×N 井字遊戲（K 子連線）+ 電腦對手

**難度**：★★★　**主題**：遊戲邏輯、邊界檢查、搜尋演算法

### 需求

一個可在終端機遊玩的連線遊戲，**遊戲邏輯與 I/O 分離**：

```python
class Game:
    def __init__(self, n: int = 3, k: int = 3): ...   # n×n 棋盤，連成 k 子獲勝
    def move(self, row: int, col: int) -> None: ...   # 輪流下 X / O
    def winner(self) -> str | None: ...               # "X"、"O"、"draw" 或 None（未結束）
    def legal_moves(self) -> list[tuple[int, int]]: ...

def best_move(game: Game) -> tuple[int, int]: ...      # 電腦對手
```

- 非法落子（越界、已有棋子、遊戲已結束）要拋出明確的例外。
- 3×3 時，電腦對手必須**不會輸**（minimax）。
- 另寫一個簡單的 CLI 可以人對電腦。

### 驗收條件

- [ ] 橫、直、正對角、**反對角**都能判定獲勝
- [ ] n=5, k=4：不在主對角線上的斜線也能判定
- [ ] 棋盤下滿且無人獲勝 → "draw"
- [ ] 最後一步同時下滿又連線 → 判定為勝，不是平手
- [ ] 遊戲結束後再落子 → 例外
- [ ] 3×3 時電腦先手或後手，跑完所有對局都不會輸（可寫測試窮舉）
- [ ] 電腦有機會立刻獲勝時，會直接獲勝而不是拖延

### 延伸

- 加上 alpha-beta 剪枝，比較 4×4 的速度。
- 5×5 以上 minimax 太慢，說明你會怎麼處理（深度限制 + 評估函式）。

<details>
<summary><b>做完再看：AI 常見錯誤</b></summary>

1. **只檢查主對角線與反對角線**（`board[i][i]`、`board[i][n-1-i]`），在 n > k 時漏掉其他斜線。
2. **反對角方向的邊界檢查寫錯**，造成 IndexError 或 Python 負索引「繞回去」誤判獲勝（Python 特有陷阱：`board[-1]` 不會報錯）。
3. **先判斷平手再判斷勝負**：最後一步連線被誤判為平手。
4. **遊戲結束後仍允許落子**。
5. **minimax 不考慮深度**：能贏的時候不選最快獲勝的路徑（分數應加入深度，例如 `10 - depth`）。
6. **minimax 直接修改棋盤沒有還原**，或每層複製整個棋盤造成效能問題。
7. **CLI 與邏輯混在一起**，導致無法寫測試。
</details>

---

## Case 5：任務排程器（依賴關係 DAG 執行）

**難度**：★★★　**主題**：圖論、錯誤傳遞、確定性

### 需求

```python
class TaskRunner:
    def add_task(self, name: str, fn: Callable[[], Any], deps: list[str] = ()) -> None: ...
    def run(self) -> dict[str, TaskResult]: ...
```

- 依照依賴順序執行任務（依賴的任務先執行）。
- `TaskResult` 包含狀態：`success` / `failed` / `skipped`，以及結果或錯誤。
- 任務失敗時，**所有直接或間接依賴它的任務**標記為 `skipped`；不相關的任務照常執行。
- 偵測循環依賴與不存在的依賴，在執行前就報錯，且錯誤訊息要指出是哪些任務。
- 執行順序必須**確定性**（相同輸入永遠相同順序）。

### 驗收條件

- [ ] A → B → C 依序執行
- [ ] 菱形依賴（B、C 都依賴 A；D 依賴 B、C）：A 只執行一次，D 最後
- [ ] B 失敗 → D skipped，C 仍成功
- [ ] A ↔ B 循環 → 執行前報錯，訊息包含 A、B
- [ ] 依賴不存在的任務 → 執行前報錯
- [ ] 重複 `add_task` 同名任務的行為明確
- [ ] 一個任務失敗不會讓整個 `run()` 拋出例外

### 延伸

- 用 `concurrent.futures` 平行執行沒有依賴關係的任務。
- 加上每個任務的重試次數與 timeout。

<details>
<summary><b>做完再看：AI 常見錯誤</b></summary>

1. **用遞迴 DFS 卻沒有「拜訪中」狀態**：無法偵測循環，或把菱形依賴誤判為循環。
2. **菱形依賴中 A 被執行兩次**。
3. **只 skip 直接依賴者**，間接依賴者仍被執行。
4. **用 `set` 迭代導致順序不確定**：在不同執行之間順序改變。應排序或使用插入順序。
5. **失敗時直接 raise**，後面不相關的任務全部沒執行。
6. **循環錯誤訊息只說「有循環」**，沒有指出是哪幾個任務。
7. **平行版本中，依賴任務尚未完成就提交下游任務**。
</details>

---

## 題目總覽

| # | 題目 | 難度 | 主要考點 | 最容易被 AI 帶偏的地方 |
|---|---|---|---|---|
| 1 | Rate Limiter | ★★☆ | 時間、並行 | `time.time()`、整數 token、鎖的範圍 |
| 2 | Load Balancer | ★★☆ | 演算法、執行期狀態變動 | 不平滑的加權、移除節點後越界 |
| 3 | LRU + TTL | ★★☆ | 資料結構、O(1) | 更新不算使用、過期項目佔位 |
| 4 | N×N 連線遊戲 | ★★★ | 邊界、搜尋 | 斜線漏判、負索引、勝負與平手的順序 |
| 5 | DAG 任務排程 | ★★★ | 圖論、錯誤傳遞 | 循環偵測、間接 skip、順序不確定 |

建議練習順序：3 → 1 → 2 → 5 → 4。

---

## 自評表（每題做完填寫）

| 項目 | 自評（1–4） | 證據 / 備註 |
|---|---|---|
| 動手前有寫下假設與邊界情況 | | |
| Prompt 有 context、限制與驗收條件 | | |
| 每一個 diff 都有讀過 | | |
| 抓到幾個「AI 常見錯誤」？（___ / 6–7） | | |
| 有沒有 AI 錯了但我沒抓到的？ | | |
| 測試是自己檢查過的，不是盲目接受 | | |
| 30 分鐘內完成驗收條件？（___ / 總數） | | |
| 每一行程式碼都能解釋 | | |

**檢討三問**：
1. 哪一個 prompt 浪費最多時間？重寫一次會怎麼寫？
2. AI 錯誤是在哪個階段發現的？能不能更早發現（例如先寫測試）？
3. 如果面試官問「這段為什麼這樣寫」，哪一段你最心虛？

**換個方式再練一次**：同一題隔一週再做，這次**完全不看 AI 的第一版輸出就先寫好測試**，比較兩次的時間與抓錯數量。

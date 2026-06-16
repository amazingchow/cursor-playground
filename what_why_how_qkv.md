# 为什么 Q、K、V 的计算结果可以被缓存复用？

> 本文从注意力机制的数学原理出发，解释 LLM 推理（prefill / decode）中
> KV Cache 与 Prompt Caching 之所以成立的底层原因，并澄清一个常见误解：
> **真正被长期缓存复用的是 K 和 V，而不是 Q。**

---

## 0. TL;DR（先给结论）

1. 在 **decoder-only（因果）** 的 Transformer 中，由于 **因果掩码（causal mask）**，
   位置 `i` 的 token 只能"看见"位置 `≤ i` 的 token。
2. 由此可以用数学归纳法证明：**token `i` 在每一层的隐藏状态 `h_i`，一旦算出就不再变化**，
   无论后面再追加多少新 token。
3. 因为 `k_i = W_K · h_i`、`v_i = W_V · h_i` 只是 `h_i` 的线性投影，所以
   **`k_i`、`v_i` 也一旦算出就永久有效 → 可以缓存（KV Cache）**。
4. **`q_i` 不需要长期缓存**：它只在"轮到 token `i` 输出"那一步用一次，用完即弃。
   每个 decode step 只需要为**当前新 token**计算一个 `q`。
5. 因此本质上是 **用显存（存 K/V）换计算（省去对历史 token 的重复矩阵乘法）**。
6. Prompt Caching 是同一原理在"**跨请求复用公共前缀的 K/V**"上的延伸。

---

## 1. What：推理的两个阶段，到底缓存了什么？

LLM 自回归推理分两个阶段：

| 阶段 | 输入 | 计算特点 | 瓶颈 |
| --- | --- | --- | --- |
| **Prefill（预填充）** | 整个 prompt（`n` 个 token） | 一次性并行算完所有 token 的 Q/K/V 和注意力 | **计算密集**（compute-bound），大矩阵乘法 |
| **Decode（解码）** | 每次 1 个新 token | 自回归，逐 token 生成 | **访存密集**（memory-bound），需反复读历史 K/V |

被缓存的东西：

- **KV Cache**：把每一层、每个历史 token 的 **`k`、`v` 向量**存下来，
  decode 时直接读取，不再重算。
- **Prompt Caching**：把"公共前缀"（如固定的 system prompt）在 prefill 阶段算出的
  **K/V** 存下来，**跨请求**复用，省掉重复的 prefill 计算。

> 注意：两者缓存的都是 **K 和 V**。下文会解释为什么 Q 不在其列。

---

## 2. 数学回顾：注意力是怎么算的

在第 `l` 层，设输入隐藏状态为 `h_1, h_2, …, h_n`（每个 `h_i ∈ ℝ^d`）。
单头注意力（多头同理，按头拼接）：

```
q_i = W_Q · h_i        # Query
k_i = W_K · h_i        # Key
v_i = W_V · h_i        # Value
```

对位置 `i` 的 **因果注意力输出**：

```
                 exp( q_i · k_j / √d )
a_i = Σ_{j ≤ i}  ───────────────────────── · v_j
                 Σ_{m ≤ i} exp( q_i · k_m / √d )
```

写成更紧凑的形式：

```
a_i = softmax( q_i · [k_1, …, k_i]ᵀ / √d ) · [v_1, …, v_i]
```

**关键观察**：求和与 softmax 的范围是 `j ≤ i`（因果掩码屏蔽了所有 `j > i`）。
也就是说：

> `a_i` 只依赖于 `q_i` 以及 `{k_j, v_j : j ≤ i}`，
> **完全不依赖任何未来 token（`j > i`）**。

随后该层把 `a_i` 经过残差、归一化、FFN 得到下一层输入：

```
h_i^{(l+1)} = FFN( LayerNorm( a_i + h_i^{(l)} ) )   # 示意，省略细节
```

---

## 3. Why：为什么 K、V 算一次就能永久复用（数学证明）

核心命题：

> **命题**：在因果 Transformer 中，对固定位置 `i`，其在任意层 `l` 的隐藏状态
> `h_i^{(l)}` 与"序列后面是否追加了新 token"**无关**。

用对层数 `l` 做 **数学归纳法**证明。

**Base case（`l = 0`，嵌入层）**

```
h_i^{(0)} = Embedding(token_i) + PositionalEncoding(i)
```

它只取决于 token `i` 本身和它的位置 `i`，与后续追加的 token 无关。✔️

**归纳假设**

假设在第 `l` 层，对所有 `j ≤ i`，`h_j^{(l)}` 都与未来 token 无关。

**归纳步骤（推到第 `l+1` 层）**

- `q_i, k_j, v_j`（`j ≤ i`）都只是 `h_j^{(l)}`（`j ≤ i`）的线性投影 → 由假设，它们与未来 token 无关。
- 由第 2 节，`a_i` 只依赖 `q_i` 和 `{k_j, v_j : j ≤ i}`（因果掩码排除了 `j > i`）→ `a_i` 与未来 token 无关。
- 因此 `h_i^{(l+1)} = FFN(LayerNorm(a_i + h_i^{(l)}))` 也与未来 token 无关。✔️

由归纳法，命题对所有层成立。**∎**

**推论（这就是缓存能成立的根本原因）**

既然每层的 `h_i` 永久不变，而

```
k_i = W_K · h_i     v_i = W_V · h_i
```

是 `h_i` 的确定性线性函数，那么 **`k_i`、`v_i` 一旦在 token `i` 首次出现时算出，就永久有效**，
后续所有 decode step 都能直接复用 → 这正是 **KV Cache 的合法性来源**。

> 反例提示：如果是**双向注意力**（如 BERT 的 encoder，没有因果掩码），
> token `i` 会注意到未来 token，追加新 token 会改变 `h_i`，K/V 就**不能**这样缓存。
> 所以 KV Cache 是**因果（单向）注意力**特有的红利。

---

## 4. 那 Q 呢？为什么 Q 通常不被缓存复用

这是最容易混淆的点。逐字回答标题里的"为什么 Q、K、V 可缓存"——
严格来说 **Q 并不需要长期缓存**，原因不是"算不对"，而是"用不上"：

1. **使用次数不同**
   - `k_j, v_j`：在**每一个**后续 decode step 都会被新 token 的 query 用到
     （新 query 要和所有历史 key 做点积、对所有历史 value 加权）。→ 需要长期保留。
   - `q_i`：只在"生成 token `i` 的那一步"用一次，用来算 `a_i`、进而得到 token `i` 的输出。
     一旦 token `i` 的输出产生，标准自回归解码**再也不会回头重算 `a_i`**。→ 用完即弃。

2. **每步只需一个新 Q**
   在 decode step 生成第 `t+1` 个 token 时，只需要：
   - 计算 `q_{t+1}`（仅当前新 token 的 query）；
   - 复用缓存里的 `k_1…k_t, v_1…v_t`，再补算 `k_{t+1}, v_{t+1}` 并追加进 cache；
   - 计算 `a_{t+1} = softmax(q_{t+1} · [k_1…k_{t+1}]ᵀ / √d) · [v_1…v_{t+1}]`。

   历史 token 的 `q_1…q_t` 在这一步**完全不出现**，所以没有缓存它们的必要。

> 一句话：**K/V 是"被别人反复查询的字典"，必须留着；Q 是"一次性的查询动作"，问完就丢。**

---

## 5. How：KV Cache 在 decode 中如何运作 + 复杂度分析

**Prefill 阶段（处理 `n` 个 prompt token）**

```
对每一层 l：
    K^l = W_K · H^l      # 形状 [n, d]，一次性算出全部
    V^l = W_V · H^l      # 形状 [n, d]
    存入 cache：cache[l].K = K^l ; cache[l].V = V^l
```

**Decode 阶段（生成第 t+1 个 token）**

```
对每一层 l：
    q = W_Q · h_new                       # 仅 1 个新 query
    k_new = W_K · h_new ; v_new = W_V · h_new
    cache[l].K = concat(cache[l].K, k_new)   # 追加，O(1) 投影
    cache[l].V = concat(cache[l].V, v_new)
    a = softmax(q · cache[l].Kᵀ / √d) · cache[l].V
```

**复杂度对比（生成长度 `n`，隐藏维度 `d`）**

| | 无 KV Cache | 有 KV Cache |
| --- | --- | --- |
| 每步 K/V 投影 | 重算全部历史：`O(t·d²)` | 只算 1 个新 token：`O(d²)` |
| 生成 `n` 个 token 的 K/V 投影总量 | `O(n²·d²)` | `O(n·d²)` |
| 注意力打分 | `O(t·d)` / 步 | `O(t·d)` / 步（这部分省不掉） |

> KV Cache 把"投影计算量"从 **`O(n²·d²)` 降到 `O(n·d²)`**，
> 这是 decode 能从 compute-bound 变成 memory-bound 的关键。

---

## 6. Prompt Caching：同一原理的"跨请求"延伸

Prompt Caching 复用的是 **公共前缀** 的 K/V：

- 假设很多请求共享同一段 system prompt / few-shot 示例 `P`。
- 由第 3 节的命题：`P` 中每个 token 的 `h_i`（及 `k_i, v_i`）**只取决于 `P` 本身**，
  与后面用户拼接的不同内容无关（因果掩码保证前缀看不到后缀）。
- 因此 `P` 的 K/V 只需 prefill 一次，存起来，后续任何"以 `P` 为前缀"的请求都能直接加载，
  **跳过对 `P` 的重复 prefill 计算**，大幅降低首 token 延迟（TTFT）。

> 成立前提仍是"前缀必须逐字节完全一致"——因为只要前缀有一处不同，
> 后续 token 的 `h_i` 就会改变，缓存即失效。

---

## 7. 代价：用什么换了什么

| 维度 | 收益 | 代价 |
| --- | --- | --- |
| 计算 | 省去对历史 token 的重复矩阵乘法 | —— |
| 显存 | —— | 需常驻存储 K/V |

KV Cache 的显存占用（近似）：

```
显存 ≈ 2(K和V) × L(层数) × T(token数) × H_kv(KV头数) × d_head(头维度) × bytes(精度字节)
```

- 系数 `2` 来自要同时存 K 和 V。
- 随 **序列长度 `T` 线性增长**，长上下文场景下会成为显存主要消耗。
- 优化方向：
  - **MQA / GQA**：减少 KV 头数 `H_kv`，直接砍显存；
  - **量化**：用 FP8 / INT8 存 KV，降低 `bytes`；
  - **PagedAttention（vLLM）**：分页管理，减少碎片浪费；
  - **滑动窗口 / 稀疏**：只保留近窗口的 K/V。

---

## 8. 小结

- **What**：缓存的是每层、每个历史 token 的 **K 与 V**（Prompt Caching 缓存公共前缀的 K/V）。
- **Why**：因果掩码 ⇒（数学归纳可证）token `i` 各层隐藏状态 `h_i` 永久不变 ⇒
  其线性投影 `k_i, v_i` 永久有效，可缓存复用；而 `q_i` 是一次性查询，用完即弃，无需长期缓存。
- **How**：prefill 一次性算全量 K/V 入缓存；decode 每步只算新 token 的 Q/K/V 并追加，
  把投影计算量从 `O(n²d²)` 降到 `O(n·d²)`，代价是 K/V 常驻显存。

> **一句话本质**：自回归 + 因果掩码使历史表示"冻结"，于是
> **"昂贵但可复用的 K/V 计算"被一次性存盘，用显存换走了大量重复矩阵运算。**

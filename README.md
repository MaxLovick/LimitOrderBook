# LimitOrderBook

A single-file, zero-dependency limit order book written in C11, designed for flexible multi-agent reinforcement learning environments. It supports tick-offset price lookup, per-trader account tracking, FIFO and pro-rata matching, and dynamic memory allocation that grows and shrinks with live order book depth.

## API

Compile directly with any C11 compiler. No external libraries or build system required.

| Function | Purpose |
| --- | --- |
| `LimitOrderBook create_limit_order_book()` | Creates an empty order book (`tick_size = 1`; set `lob.tick_size` to change it). |
| `void add_order_to_limit_order_book(LimitOrderBook*, size_t trader_account_index, int8_t price_direction, int64_t price, uint64_t quantity)` | Adds a resting order (`LIMIT_ORDER_BOOK_BID` or `LIMIT_ORDER_BOOK_ASK`) to the limit order book for an account, creating the account on first use. |
| `void cancel_order_in_limit_order_book(LimitOrderBook*, size_t trader_account_index, size_t order_reference_index)` | Cancels the resting order at the given slot in the trader account's order reference array. |
| `uint64_t match_limit_order_book_order_using_time_price_priority(LimitOrderBook*, int8_t price_direction, int64_t limit_price, uint64_t quantity)` | Matches an incoming order against the specified resting side using FIFO time-price priority up to `limit_price`. Returns unfilled quantity. |
| `uint64_t match_limit_order_book_order_using_pro_rata(LimitOrderBook*, int8_t price_direction, int64_t limit_price, uint64_t quantity)` | Matches an incoming order proportionally across resting orders at each level, followed by a FIFO pass for rounding remainders. Returns unfilled quantity. |
| `uint64_t get_total_quantity_at_price_in_limit_order_book(LimitOrderBook*, int8_t price_direction, int64_t price)` | Returns the total resting quantity at a single price level. |
| `void shrink_limit_order_book(LimitOrderBook*)` | Trims both sides of the book down to their live price range and compacts each price level so there are no empty slots. |
| `void destroy_limit_order_book(LimitOrderBook*)` | Frees heap memory owned by the order book. |

## Speed Benchmarks

Most GPU-batched simulators (such as JAX-LOB) are built to step thousands of independent books in parallel, amortizing dispatch overhead across the batch. When an environment instead simulates tens to hundreds of agents interacting in a small number of books, there is little to batch and per-step latency dominates.

`LimitOrderBook` was benchmarked against [JAX-LOB](https://github.com/KangOxford/AlphaTrade) (`jaxV3` branch) on a single CPU core of an **Apple M4 Pro** (`Apple clang 16.0.0 -O2` vs. `JAX 0.12.1` CPU with single-thread pinning). Note that this is a single-core CPU comparison and is not the GPU-batched workload JAX-LOB is designed for.

Every scenario initializes both engines to the exact same book state before timing the operation:

| Scenario | Initial book state | Timed operation |
| --- | --- | --- |
| **add (existing level)** | 64 bids across 64 levels | Add 1 bid inside the active price range |
| **add (new level, book grows)** | 64 bids across 64 levels | Add 1 bid 100 ticks from best (forces side resize) |
| **deep add (1,024-level book)** | 1,024 bids across 1,024 levels | Add 1 bid inside the active price range |
| **add + cancel** | 64 bids across 64 levels | Add 1 bid, then cancel it |
| **FIFO match** | 100 one-lot asks at one price | 1-lot buy filling the front order |
| **FIFO sweep (100 orders)** | 100 one-lot asks at one price | 100-lot buy sweeping the entire level |
| **pro-rata** | 100 asks (10–99 lots) at one price | Buy for half the level's volume |

`LimitOrderBook` prefills 64 independent books so they remain warm in cache and reports the median across 7 isolated process runs. JAX-LOB is timed both sequentially (`B=1..1028`, plain loop of JIT-compiled calls) and vectorized (`jax.vmap` across `B` books). Units are nanoseconds per event (`add + cancel` = ns per pair; `FIFO sweep` = ns per resting order filled; `pro-rata` = ns per match call).

| Scenario | lob.c (ns) | JAX B=1 | JAX B=256 | JAX B=512 | JAX B=1028 | JAX vmap B=1 | JAX vmap B=256 | JAX vmap B=512 | JAX vmap B=1028 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **add (existing level)** | **9** | 71,868 (7,753x) | 113,896 (12,287x) | 110,508 (11,921x) | 112,697 (12,157x) | 75,819 (8,179x) | 5,964 (643x) | 5,437 (587x) | 4,391 (474x) |
| **add (new level, book grows)** | **268** | 62,865 (234x) | 116,690 (435x) | 112,957 (421x) | 106,767 (398x) | 65,427 (244x) | 5,923 (22x) | 5,456 (20x) | 4,447 (17x) |
| **deep add (1,024-level book)** | **48** | 267,633 (5,593x) | 187,108 (3,910x) | 190,095 (3,973x) | 189,677 (3,964x) | 231,125 (4,830x) | 110,762 (2,315x) | 85,686 (1,791x) | 83,839 (1,752x) |
| **add + cancel (per pair)** | **16** | 113,272 (6,877x) | 199,246 (12,098x) | 214,511 (13,024x) | 218,830 (13,287x) | 116,890 (7,097x) | 12,443 (756x) | 10,714 (651x) | 8,606 (523x) |
| **FIFO match (1 fills 1)** | **91** | 79,197 (871x) | 106,973 (1,176x) | 99,094 (1,090x) | 105,361 (1,158x) | 82,165 (903x) | 11,533 (127x) | 11,152 (123x) | 10,463 (115x) |
| **FIFO sweep of 100 (per order)** | **32** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| **pro-rata (per match call)** | **259** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

**Key takeaways:**
- **Single-book & sequential workloads:** `LimitOrderBook` runs **6,800x–13,300x faster** per event on `add` and `add + cancel`, and **~870x–1,180x faster** on `FIFO match`, avoiding JAX dispatch overhead and fixed-array scans.
- **Vectorized CPU (`vmap`):** Even at `vmap B=1028`, `LimitOrderBook` remains **17x–1,752x faster** across every tested operation (`474x` on `add`, `523x` on `add + cancel`, `115x` on `FIFO match`, and `1,752x` on `deep add`).
- **Book growth vs. steady state:** Growing the price array (`268 ns`) is the slowest add path because the side buffer resizes; JAX-LOB pays no resize cost because its array is pre-allocated up front, making this the closest row (`17x–22x` at `vmap`).
- **Multi-order sweeps & pro-rata:** JAX-LOB's matcher stops after filling a single resting order per incoming message and does not implement pro-rata matching, so those rows have no JAX-LOB equivalent. On a GPU, JAX-LOB's `vmap` columns scale across hardware parallelism, which is the regime it targets.

## Dynamic Memory Allocation & Why It Matters in Real Markets

`LimitOrderBook` stores each side as a dynamically resizing circular buffer of price buckets (indexed by tick offset from the best price), where each active level grows on demand and `shrink_limit_order_book` trims both sides back to their live price range after bursts.

By contrast, static array-based simulators like JAX-LOB must pre-allocate a fixed capacity per side (`N_orders × 6` slots) at compile time for every book in a batch:
- **No silent order loss:** If a fixed-capacity book fills up during a spike in activity, the next incoming order silently overwrites a resting order. Dynamic allocation never requires guessing a session peak in advance and never drops resting orders.
- **Matching real-world liquidity volatility:** Real order book depth is highly variable so sizing static arrays for worst-case peaks forces severe over-allocation across calm periods and quiet instruments:
  - **Intraday seasonality:** In U.S. equities (NYSE / NASDAQ TotalView-ITCH), order flow and book activity near the open and close routinely surge 2x–5x above midday lulls.
  - **Volatility & crisis depth collapses:** During stress regimes, visible liquidity vanishes rapidly—CME E-mini S&P 500 depth fell ~90% in March 2020 (and >98% during the May 2010 Flash Crash), interdealer U.S. Treasury depth on BrokerTec fell ~90% in March 2020, and post-FTX crypto depth dropped 18%–57% across major venues.
  - **Cross-sectional skew:** Across a multi-asset equity universe, mega-cap names (`AAPL`, `SPY`, `TSLA`) carry thousands to tens of thousands of simultaneous resting orders while small-caps hold dozens. Uniform fixed arrays sized for the deepest symbol waste the vast majority of memory across the rest of the universe.

### Current Memory Profile & Roadmap

Because each active price level currently allocates its own heap arrays, `LimitOrderBook` is lighter than fixed layouts on empty or sparse books (`0.1 KiB` empty vs. `6.0 KiB` for JAX-LOB at capacity 128 and `96.0 KiB` at capacity 2,048), while deep single-order-per-level books currently carry higher per-level overhead (`408.8 KiB` across 1,024 levels vs. `96.0 KiB` fixed).

### Planned improvements on the roadmap:
- Replace per-bucket heap arrays with a single contiguous, `uint32_t`-indexed intrusive order slab to cut per-level memory overhead by ~90% and eliminate linear account-reference scans at very high order counts.
- Add opening/closing auctions.
- Add a structured exchange event log.
- Add snapshot save/restore for warm-starting RL episodes.
- Add stylized facts to mimic what people see in real exchanges.

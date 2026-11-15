# CPU-side cost term, GH200 fit

Link bandwidth used (GH200 pinned H2D under GEMM, analyze.link_bandwidth): 341.5 GB/s

## Fitted parameters

- u = 17.15 us CPU dispatch per kernel launch; a = 0.119 (GPU time not overlapped)
- inputs from profile_16k (ours R=36): GPU ms/step {'ordinary': 10.207278000001232, 'speculative': 45.03639478571602}, launches/step {'ordinary': 2254.4444444444443, 'speculative': 2777.785714285714}
- all-resident step T_res: ordinary 39.9 ms, speculative 53.0 ms
- delta per offloaded layer (ms): ordinary 0.177, speculative 0.111
- pi, extra when R=0 (ms): ordinary 14.1, speculative -0.1
- eta, stock hbm DynamicCache overhead (ms/step): ordinary 13.2, speculative 40.6

T_res fit vs measured ours R=36 steps (ms):

| src             | mode        |   step_ms |   pred |
|:----------------|:------------|----------:|-------:|
| sweep_16k.jsonl | ordinary    |     39.73 |  39.88 |
| sweep_16k.jsonl | speculative |     55.3  |  53.01 |
| sweep_8k.jsonl  | ordinary    |     40.03 |  39.88 |
| sweep_8k.jsonl  | speculative |     50.72 |  53.01 |

## IN-SAMPLE (fit data)

### sweep_8k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   6 |   52.8 |  52.8 |       0   |  53   |       0.5 |    39.9 |       -24.5 |
| ordinary    | ours  |   0 |   6 |   60.3 |  52.9 |     -12.4 |  60.4 |       0.1 |    40   |       -33.8 |
| ordinary    | ours  |   9 |   6 |   44.7 |  52.8 |      18.2 |  44.7 |       0   |    39.9 |       -10.7 |
| ordinary    | ours  |  18 |   6 |   43.4 |  52.8 |      21.5 |  43.1 |      -0.8 |    39.9 |        -8.2 |
| ordinary    | ours  |  27 |   6 |   41.9 |  52.8 |      26.1 |  41.5 |      -1   |    39.9 |        -4.8 |
| ordinary    | ours  |  32 |   6 |   41.1 |  52.8 |      28.6 |  40.6 |      -1.1 |    39.9 |        -2.9 |
| ordinary    | ours  |  36 |   6 |   40   |  52.8 |      31.9 |  39.9 |      -0.4 |    39.9 |        -0.4 |
| speculative | hbm   | nan |   6 |   43.5 |  43.5 |       0   |  42.8 |      -1.6 |    24.2 |       -44.3 |
| speculative | ours  |   0 |   6 |   26.1 |  43.6 |      67   |  26.1 |       0   |    24.3 |        -6.9 |
| speculative | ours  |   9 |   6 |   25.5 |  43.5 |      71   |  25.6 |       0.6 |    24.2 |        -4.8 |
| speculative | ours  |  18 |   6 |   24.9 |  43.5 |      75.1 |  25.2 |       1.2 |    24.2 |        -2.5 |
| speculative | ours  |  27 |   6 |   24.1 |  43.5 |      80.7 |  24.7 |       2.5 |    24.2 |         0.6 |
| speculative | ours  |  32 |   6 |   23.6 |  43.5 |      84.2 |  24.4 |       3.4 |    24.2 |         2.6 |
| speculative | ours  |  36 |   6 |   23.2 |  43.5 |      87.7 |  24.2 |       4.5 |    24.2 |         4.5 |

### sweep_16k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   6 |   53.3 |  53.3 |       0   |  53   |      -0.5 |    39.9 |       -25.2 |
| ordinary    | ours  |   0 |   6 |   60.6 |  53.5 |     -11.7 |  60.5 |      -0.1 |    40.1 |       -33.9 |
| ordinary    | ours  |   9 |   6 |   44.5 |  53.3 |      19.7 |  44.7 |       0.3 |    39.9 |       -10.4 |
| ordinary    | ours  |  18 |   6 |   42.9 |  53.3 |      24.3 |  43.1 |       0.4 |    39.9 |        -7   |
| ordinary    | ours  |  27 |   6 |   41.3 |  53.3 |      28.9 |  41.5 |       0.3 |    39.9 |        -3.5 |
| ordinary    | ours  |  32 |   6 |   39.7 |  53.3 |      34.3 |  40.6 |       2.2 |    39.9 |         0.4 |
| ordinary    | ours  |  36 |   6 |   39.7 |  53.3 |      34.2 |  39.9 |       0.4 |    39.9 |         0.4 |
| speculative | hbm   | nan |   6 |   53.1 |  53.1 |       0   |  51.4 |      -3.3 |    29.1 |       -45.2 |
| speculative | ours  |   0 |   6 |   31.4 |  53.3 |      69.9 |  31.4 |       0.1 |    29.2 |        -6.8 |
| speculative | ours  |   9 |   6 |   30.9 |  53.1 |      72.2 |  30.8 |      -0.3 |    29.1 |        -5.7 |
| speculative | ours  |  18 |   6 |   30.7 |  53.1 |      73.3 |  30.2 |      -1.5 |    29.1 |        -5.1 |
| speculative | ours  |  27 |   6 |   30.4 |  53.1 |      74.6 |  29.7 |      -2.6 |    29.1 |        -4.4 |
| speculative | ours  |  32 |   6 |   30.4 |  53.1 |      74.7 |  29.3 |      -3.5 |    29.1 |        -4.3 |
| speculative | ours  |  36 |   6 |   30.4 |  53.1 |      75   |  29.1 |      -4.2 |    29.1 |        -4.2 |

## HELD-OUT, different prompts / contexts (ours R=0,18 and hbm)

### arms_8k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   8 |   53.8 |  53.8 |       0   |  53   |      -1.3 |    39.9 |       -25.8 |
| ordinary    | ours  |   0 |   8 |   46   |  53.8 |      17.1 |  60.4 |      31.3 |    40   |       -13.1 |
| speculative | hbm   | nan |   8 |   46.4 |  46.4 |       0   |  45.9 |      -1   |    26   |       -44   |
| speculative | ours  |   0 |   8 |   28.2 |  46.4 |      64.5 |  28   |      -0.9 |    26   |        -7.8 |

### arms_16k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   8 |   50.7 |  50.7 |       0   |  53   |       4.7 |    39.9 |       -21.3 |
| ordinary    | ours  |   0 |   8 |   51.5 |  50.9 |      -1.2 |  60.5 |      17.6 |    40.1 |       -22.1 |
| speculative | hbm   | nan |   8 |   47   |  47   |       0   |  47.6 |       1.3 |    27   |       -42.7 |
| speculative | ours  |   0 |   8 |   32.9 |  47.1 |      43.3 |  29.1 |     -11.6 |    27.1 |       -17.7 |

### zc_8k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   4 |   62.1 |  62.1 |       0   |  53   |     -14.6 |    39.9 |       -35.8 |
| ordinary    | ours  |   0 |   4 |   70.3 |  62.2 |     -11.5 |  60.4 |     -14   |    40   |       -43.1 |
| ordinary    | ours  |  18 |   4 |   45.7 |  62.1 |      35.9 |  43.1 |      -5.7 |    39.9 |       -12.7 |
| speculative | hbm   | nan |   4 |   55.7 |  55.7 |       0   |  48.9 |     -12.3 |    27.7 |       -50.3 |
| speculative | ours  |   0 |   4 |   31.5 |  55.8 |      77.2 |  29.8 |      -5.4 |    27.7 |       -11.9 |
| speculative | ours  |  18 |   4 |   29.8 |  55.7 |      86.8 |  28.7 |      -3.7 |    27.7 |        -7.2 |

### zc_16k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   4 |   59.6 |  59.6 |       0   |  53   |     -10.9 |    39.9 |       -33.1 |
| ordinary    | ours  |   0 |   4 |   68.1 |  59.8 |     -12.3 |  60.5 |     -11.2 |    40.1 |       -41.2 |
| ordinary    | ours  |  18 |   4 |   47.1 |  59.6 |      26.4 |  43.1 |      -8.6 |    39.9 |       -15.4 |
| speculative | hbm   | nan |   4 |   56.1 |  56.1 |       0   |  50.1 |     -10.7 |    28.4 |       -49.4 |
| speculative | ours  |   0 |   4 |   33.4 |  56.2 |      68   |  30.6 |      -8.5 |    28.5 |       -14.9 |
| speculative | ours  |  18 |   4 |   31.7 |  56.1 |      77   |  29.4 |      -7.1 |    28.4 |       -10.5 |

### zc_32k

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|
| ordinary    | hbm   | nan |   3 |   63.2 |  63.2 |       0   |  53   |     -16   |    39.9 |       -36.9 |
| ordinary    | ours  |   0 |   3 |   70.6 |  63.5 |     -10   |  60.7 |     -14.1 |    40.3 |       -43   |
| speculative | hbm   | nan |   3 |   83.3 |  83.3 |       0   |  54.2 |     -34.9 |    30.7 |       -63.1 |
| speculative | ours  |   0 |   3 |   45.9 |  83.5 |      81.9 |  33.2 |     -27.7 |    30.9 |       -32.6 |

## evict_16k variants (tail 2048/8192, R=18 resident-last)

| mode        | arm   |   R |   n |   meas |   old |   old_err |   new |   new_err |   ref36 |   ref36_err | set                                                                                            |
|:------------|:------|----:|----:|-------:|------:|----------:|------:|----------:|--------:|------------:|:-----------------------------------------------------------------------------------------------|
| ordinary    | hbm   | nan |  12 |   55.3 |  55.3 |       0   |  53   |      -4.1 |    39.9 |       -27.9 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |
| ordinary    | ours  |   0 |   8 |   62.3 |  55.5 |     -10.9 |  60.5 |      -3   |    40.1 |       -35.7 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |
| ordinary    | ours  |  18 |   4 |   61.6 |  55.3 |     -10.2 |  43.1 |     -30.1 |    39.9 |       -35.3 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |
| speculative | hbm   | nan |  12 |   53.9 |  53.9 |       0   |  50.1 |      -7   |    28.4 |       -47.4 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |
| speculative | ours  |   0 |   8 |   30.5 |  54   |      77.1 |  30.6 |       0.2 |    28.5 |        -6.6 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |
| speculative | ours  |  18 |   4 |   30.9 |  53.9 |      74.4 |  29.4 |      -4.8 |    28.4 |        -8.2 | HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |

## Mean |error| %: old (hbm reference) vs ref36 vs new (CPU term), unweighted over rows

- old = Ellie's unchanged model, reference step = hbm. ref36 = same model, reference step = mean sweep `ours` R=36 per mode, no new parameters. new = CPU term.
- Held-out `ours`, old -> ref36 -> new is the honest decomposition: part of the gain comes from fixing the reference (hbm is 13-40 ms/step slower than ours R=36 for CPU reasons), the rest from the CPU term.
- The first block is FIT DATA: new is fitted to it, so its error is not a validation. Only held-out rows compare old vs new. The old 42.8% there is not the GH200 doc's 44.1%: that figure pools hbm rows with ours R=36 (load_runs labels hbm as R=36), a different quantity.
- Limits: a and u are exactly determined (G, N from the single 16k profile: 2 equations, 2 unknowns, zero degrees of freedom); a = 0.12 has no physical reading. The model cannot predict GPU-time reductions (T1, CUDA graphs) or how the step scales with context.

| set                                                                                            |   a_old |   a_ref36 |   a_new |
|:-----------------------------------------------------------------------------------------------|--------:|----------:|--------:|
| FIT DATA (in-sample, not a validation)                                                         |    42.8 |      11   |     1.3 |
| HELD-OUT, different prompts / contexts (ours R=0,18 and hbm)                                   |    25.6 |      29   |    11.5 |
| HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled) |    28.8 |      26.9 |     8.2 |

By arm:

|                                                                                                            |   a_old |   a_ref36 |   a_new |
|:-----------------------------------------------------------------------------------------------------------|--------:|----------:|--------:|
| ('FIT DATA (in-sample, not a validation)', 'hbm')                                                          |     0   |      34.8 |     1.5 |
| ('FIT DATA (in-sample, not a validation)', 'ours')                                                         |    49.9 |       7   |     1.3 |
| ('HELD-OUT, different prompts / contexts (ours R=0,18 and hbm)', 'hbm')                                    |     0   |      40.2 |    10.8 |
| ('HELD-OUT, different prompts / contexts (ours R=0,18 and hbm)', 'ours')                                   |    43.8 |      20.9 |    12   |
| ("HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled)", 'hbm')  |     0   |      37.6 |     5.6 |
| ("HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled)", 'ours') |    43.1 |      21.5 |     9.5 |

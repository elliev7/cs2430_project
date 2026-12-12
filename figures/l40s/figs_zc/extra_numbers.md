# Numbers for the text (eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter))

## 8k: read per layer at GH200 ratio t = 0.36 ms
- ordinary: eta* = t / mean c_attn = 1.20; fraction of (prompt, layer) samples whose attention hides the read at eta 1 / 0.75 / 0.5: 4% / 1% / 1%
- speculative: eta* = t / mean c_attn = 0.44; fraction of (prompt, layer) samples whose attention hides the read at eta 1 / 0.75 / 0.5: 100% / 100% / 100%

## 16k: read per layer at GH200 ratio t = 0.74 ms
- ordinary: eta* = t / mean c_attn = 1.78; fraction of (prompt, layer) samples whose attention hides the read at eta 1 / 0.75 / 0.5: 1% / 1% / 0%
- speculative: eta* = t / mean c_attn = 0.48; fraction of (prompt, layer) samples whose attention hides the read at eta 1 / 0.75 / 0.5: 100% / 100% / 100%

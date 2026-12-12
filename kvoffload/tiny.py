"""
Tiny random Qwen3 target and DFlash drafter, for CPU correctness tests and for the
--tiny smoke modes of the experiment drivers. No weights are downloaded.

Importing this module seeds torch and random, so tests and smoke runs are reproducible.
"""

import random

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32  # exact comparisons are easier in fp32
torch.manual_seed(0)
random.seed(0)


def tiny_target():
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=4096, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).to(DEVICE, DTYPE).eval()


def tiny_drafter(target):
    import dflash.model as dm

    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=4096,
    )
    cfg.num_target_layers = target.config.num_hidden_layers
    cfg.block_size = 16
    cfg.mask_token_id = 127
    cfg._attn_implementation = "sdpa"
    return dm.DFlashDraftModel(cfg).to(DEVICE, DTYPE).eval()

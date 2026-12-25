# -*- coding: utf-8 -*-
"""Which model the two suites on a GPU test, and how they say that they
could not run.

A test helper, not a tool: nothing here is installed.
"""

import sys

SKIPPED = 77        # their exit code then, which is no pass and no failure


def skip(reason):
    print(f"SKIP: {reason}")
    sys.exit(SKIPPED)


def pick_model(gpu):
    """The smallest registered chat model whose weights are here, as (its
    entry, the --max-model-len with which this card holds it, 0 for its
    own window, and the --gpu-mem-util that takes)."""
    import torch
    from salt.agents.provision import (gpu_totals_gib, model_facts,
                                       util_for, weights_gib)
    from salt.agents.roster import PLACEMENT_MARGIN, gpu_free_fractions
    from salt.chat import support
    from salt.chat.registry import list_models
    from salt.chat.runner import render_prompt
    from salt.chat.tokload import PROBE, resolve_tokenizer

    def can_chat(path):
        if support.load_hint(support.read_config(path)):
            return False
        try:
            return render_prompt(resolve_tokenizer(path)[0], PROBE)[1]
        except Exception as exc:
            print(f"left out: {path} ({exc})")
            return False

    if not support.importable("vllm"):
        skip('vllm not installed (pip install -e ".[vllm]")')
    if not torch.cuda.is_available():
        skip("no CUDA device")
    card = gpu_totals_gib().get(gpu) or skip(f"there is no card {gpu}")
    here = [m for m in list_models() if m["downloaded"]]
    for cfg in sorted(here, key=lambda m: weights_gib(m["path"])):
        facts = model_facts(cfg)
        if facts is None or not can_chat(cfg["path"]):
            continue
        for cap in (0, 8192):
            window = cap or facts.max_position
            share = max(0.45, util_for(facts.need_gib(window), card))
            if share > 0.8:
                continue
            free = gpu_free_fractions().get(gpu, 1)
            if free < share + PLACEMENT_MARGIN:
                skip(f"card {gpu} is in use, {free:.0%} of it is free and "
                     f"{cfg['alias']} needs {share + PLACEMENT_MARGIN:.0%}")
            print(f"testing with {cfg['alias']}, window {window}")
            return cfg, cap, share
        skip(f"{cfg['alias']}, the smallest registered chat model, does not "
             f"fit on card {gpu}")
    skip("no registered chat model has its weights here, saltChat --add "
         "fetches one")

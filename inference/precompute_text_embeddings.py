#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Precompute OSCAR Reason1 text embeddings for low-VRAM inference."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

import torch

from inference._constants import COSMOS_DEFAULT_NEGATIVE_PROMPT
from worldsim._ext.imaginaire.utils.config_helper import get_config_module, override
from worldsim._src.predict2.text_encoders.text_encoder import TextEncoder


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute OSCAR text embeddings")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    config_file = "worldsim/_src/configs/agibot_control/config.py"
    config_module = get_config_module(config_file)
    config = importlib.import_module(config_module).make_config()
    config = override(config, ["--", "experiment=cosmos2_robot_plus_human_v2_70f"])

    text_encoder_config = config.model.config.text_encoder_config
    assert text_encoder_config is not None and text_encoder_config.compute_online, (
        "Experiment does not define an online text encoder config."
    )

    encoder = TextEncoder(text_encoder_config)
    neg_text = args.negative_prompt if args.negative_prompt is not None else COSMOS_DEFAULT_NEGATIVE_PROMPT

    neg_emb = encoder.compute_text_embeddings_online(
        {"ai_caption": [neg_text], "images": None}, "ai_caption",
    )
    cond_emb = encoder.compute_text_embeddings_online(
        {"ai_caption": [args.prompt], "images": None}, "ai_caption",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cond": cond_emb.cpu(), "neg": neg_emb.cpu()}, args.output)
    del encoder, cond_emb, neg_emb
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

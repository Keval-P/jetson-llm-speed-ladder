"""trtedge quantize with the text-calibration batch forced to 1.

Edge-LLM calibrates INT4 AWQ with batches of 16 sequences of 512 tokens; on an 8 GB Orin Nano the LM-head output
of one such batch (16 x 512 x 128256 FP16 logits, about 2 GB) does not fit next to the model. Same samples,
same algorithm, one sequence at a time.
"""
import sys

import tensorrt_edgellm.quantization.quantize as Q

_orig = Q._text_calib_dataloader


def _one_at_a_time(*args, **kwargs):
    kwargs["batch_size"] = 1
    return _orig(*args, **kwargs)


Q._text_calib_dataloader = _one_at_a_time

from tensorrt_edgellm.cli import main  # noqa: E402

sys.argv = ["trtedge"] + sys.argv[1:]
sys.exit(main())

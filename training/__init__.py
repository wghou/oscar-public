# SPDX-License-Identifier: Apache-2.0
"""OSCAR training / fine-tuning entry package.

This package is **purely additive** — it does not modify any existing module
under ``worldsim`` / ``inference``. It reuses the shipped model definition,
the rectified-flow training loss (``Text2WorldModelRectifiedFlow.forward``),
the optimizer helper (``worldsim._ext.common.utils.optim_instantiate``) and the
distributed-checkpoint reader/writer (``worldsim._src.checkpointer.dcp``).

The only thing the public release was missing for training is the *loop*
(``ImaginaireTrainer`` is shipped as a stub). :mod:`training.trainer_lite`
supplies a small, self-contained loop; :mod:`training.train_oscar` is the CLI
entry point; :mod:`training.mock_data` provides a synthetic batch so the whole
forward→backward→optimizer→checkpoint path can be smoke-tested before real
data (step 2) is wired in.
"""

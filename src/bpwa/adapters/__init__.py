"""Thin adapters: how a world-model planner plugs into :mod:`bpwa.executor`.

No third-party code is vendored here.  Each adapter states which upstream repository supplies the model and which two methods the
alarms need from it (an encoder and a one-step latent dynamics), and shows the few lines that connect them to the executor's
Planner interface.
"""

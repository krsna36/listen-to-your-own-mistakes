"""JEPA-WM (https://github.com/facebookresearch/jepa-wms, 'What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?').

Latent: the frozen visual encoder's patch embeddings, flattened; dynamics: the action-conditioned predictor.  The planner is CEM on a
MetaWorld reach-wall task, scored by the final distance to the target.

Plug-in contract:  ``encode(obs)`` = the encoder embedding of the rendered frame (flattened); ``next(z, a)`` = one predictor step;
``plan`` = CEM returning the first ``HC`` actions and the embeddings predicted along them.  In the paper the accurate rival is a fine-tuned
copy of the predictor (about 3x more accurate than the released one), and the comparison is at a matched number of plans.
"""

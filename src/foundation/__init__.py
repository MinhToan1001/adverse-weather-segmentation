"""Foundation-model DG track: frozen DINOv2/CLIP backbones, Rein adapters, text-driven feature styles.

Kept separate from the DG v1/v2 code paths, which stay unchanged; shared data,
loss, metric and checkpoint utilities are imported, never edited.
"""

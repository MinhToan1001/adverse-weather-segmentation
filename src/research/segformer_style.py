"""Training-time style intervention that propagates through a SegFormer encoder.

Unlike the frozen-decoder pilot, this changes the selected encoder stage before
the next patch embedding consumes it. Plain inference and checkpoint schema are
unchanged. This is an integration component, not a full SHADE training recipe.
"""
import torch

from src.research.paired_style import transport


def forward_with_style(model, pixel_values, labels, codes, *, stage=0,
                       relative=False, strength=.25):
    if getattr(model, '_style_forward_active', False):
        raise ValueError('Nested/concurrent style forwards on one model are unsupported')
    encoder=model.segformer.encoder
    if stage not in range(len(encoder.layer_norm)):
        raise ValueError('Invalid encoder stage')
    channels=model.config.hidden_sizes[stage]
    if (codes.ndim != 2 or codes.shape != (pixel_values.shape[0], 2*channels)
            or labels.ndim != 3 or labels.shape[0] != pixel_values.shape[0]):
        raise ValueError('Need one Bx2C code and aligned BxHxW labels per input')
    if not torch.isfinite(codes).all():
        raise ValueError('Style codes must be finite')
    geometry={}

    def capture_geometry(module, inputs, output):
        _, height, width=output
        geometry['size']=(height,width)

    def change_statistics(module, inputs, output):
        height,width=geometry['size']
        if output.shape != (pixel_values.shape[0],height*width,channels):
            raise ValueError('Unexpected SegFormer stage token layout')
        maps=output.transpose(1,2).reshape(len(output),channels,height,width)
        changed=torch.stack([transport(f,c.detach(),y,relative,strength)
                             for f,c,y in zip(maps,codes,labels)])
        return changed.flatten(2).transpose(1,2).contiguous()

    handles=[]
    model._style_forward_active=True
    try:
        handles.append(encoder.patch_embeddings[stage].register_forward_hook(capture_geometry))
        handles.append(encoder.layer_norm[stage].register_forward_hook(change_statistics))
        return model(pixel_values=pixel_values,output_hidden_states=True,return_dict=True)
    finally:
        for handle in handles:handle.remove()
        del model._style_forward_active

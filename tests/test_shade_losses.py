"""Mathematical SC/RC contracts and real B2 architecture integration on CPU."""
import pytest
import torch

from src.research.shade_losses import style_consistency, reference_mask, retrospection_consistency


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_sc_is_symmetric_void_safe_and_backpropagates_both_views():
    torch.manual_seed(5)
    a=torch.randn(1,19,4,6,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    labels=torch.zeros(1,8,12,dtype=torch.long);labels[:,:,0]=255
    value=style_consistency(a,b,labels)
    assert value.item() > 0
    torch.testing.assert_close(value,style_consistency(b,a,labels))
    assert abs(style_consistency(a,a,labels).item())<1e-6
    value.backward()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0
    assert style_consistency(a,b,torch.full_like(labels,255)).item()==0


def test_rc_majority_mask_excludes_void_mixed_and_stuff():
    labels=torch.tensor([[[11,11,0,0], [11,255,0,0], [11,11,255,255], [0,0,255,255]]])
    mask=reference_mask(labels,(2,2))
    assert torch.equal(mask,torch.tensor([[[True,False],[False,False]]]))
    clean=torch.zeros(1,3,2,2,requires_grad=True)
    style=torch.full((1,3,2,2),2.,requires_grad=True)
    reference=torch.ones_like(clean,requires_grad=True)
    value=retrospection_consistency(clean,style,reference,labels)
    assert value.item()==pytest.approx(1.)
    value.backward()
    assert reference.grad is None
    assert clean.grad[:,:,0,0].abs().sum()>0 and clean.grad[:,:,1,0].abs().sum()==0
    assert style.grad[:,:,0,0].abs().sum()>0
    absent=retrospection_consistency(clean,style,reference,torch.zeros_like(labels))
    assert absent.item()==0 and absent.requires_grad
    with pytest.raises(ValueError,match='integer downsampling'):
        reference_mask(labels,(3,2))


def test_real_b2_accepts_relative_bank_and_dual_losses_with_encoder_gradients(tmp_path):
    from safetensors.torch import load_file,save_file
    from src.models.segformer_b2 import SegFormerB2
    from src.research.paired_style import moments,relative_code,transport,StyleDecoderPilot
    from src.research.segformer_style import forward_with_style
    torch.manual_seed(7)
    model=SegFormerB2().eval()
    image=torch.randn(1,3,64,96)
    labels=torch.full((1,64,96),11,dtype=torch.long)
    clean=model(image,output_hidden_states=True)
    channels=model.config.hidden_sizes[0]
    intervention=torch.linspace(-.2,.2,2*channels)[None]
    styled=forward_with_style(model,image,labels,intervention,relative=True)
    assert not torch.equal(clean.hidden_states[1],styled.hidden_states[1])
    assert not hasattr(model,'_style_forward_active')
    with torch.no_grad():
        assert torch.equal(clean.logits,model(image).logits)
    # Even a failed styled forward must remove both hooks.
    with pytest.raises(ValueError,match='valid semantic'):
        forward_with_style(model,image,torch.full_like(labels,255),intervention,relative=True)
    assert not hasattr(model,'_style_forward_active')
    with torch.no_grad():
        assert torch.equal(clean.logits,model(image).logits)
    assert [f.shape[1] for f in clean.hidden_states]==[64,128,320,512]
    code=relative_code(moments(clean.hidden_states[0][0],labels[0]),
                       moments(styled.hidden_states[0][0],labels[0]))
    assert code.shape==(128,)
    changed=list(clean.hidden_states)
    changed[0]=transport(changed[0][0],code.detach(),labels[0],True,.25)[None]
    pilot=StyleDecoderPilot(model.decode_head).eval()
    logits=pilot(tuple(changed))
    assert logits.shape==(1,19,16,24)
    reference=clean.hidden_states[-1].detach().clone()
    loss=style_consistency(clean.logits,styled.logits,labels)+.005*retrospection_consistency(
        clean.hidden_states[-1],styled.hidden_states[-1],reference,labels)
    loss.backward()
    gradient=model.segformer.encoder.patch_embeddings[0].proj.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0
    pilot=pilot.requires_grad_(False)
    checkpoint=tmp_path/'b2_decoder.safetensors'
    save_file({k:v.detach().contiguous() for k,v in pilot.state_dict().items()},str(checkpoint))
    restored=StyleDecoderPilot(model.decode_head).eval()
    restored.load_state_dict(load_file(str(checkpoint)),strict=True)
    with torch.no_grad():
        assert torch.equal(pilot(tuple(changed)),restored(tuple(changed)))

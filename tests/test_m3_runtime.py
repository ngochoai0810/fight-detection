import pytest
import torch
from models import CNNLSTM
from m3_runtime import CachedM3
from temporal import TemporalWindow


def test_cache_matches_full_window_logits_without_reencoding_old_frames():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(43)
        model = CNNLSTM('resnet18',hidden_size=8,pretrained=False).eval()
        cache = CachedM3(model,steps=4,seconds=1.)
        reference = TemporalWindow(4,1.)
        count = []
        hook = model.backbone.register_forward_pre_hook(lambda m,args: count.append(len(args[0])))
        cached_count = []
        for i in range(14):
            tensor = torch.rand(3,32,32)
            result = cache.update(i/4,tensor)
            cached_count.append(count[-1])
            reference.add(i/4,tensor)
            frames = reference.sample()
            if frames is None:
                assert result is None
            else:
                with torch.inference_mode():
                    expected = model(torch.stack(frames).unsqueeze(0))
                torch.testing.assert_close(result,expected,rtol=1e-4,atol=1e-5)
        hook.remove()
        assert cached_count == [1]*14
        assert cache.encoded_frames == 14
        assert len(cache.window.frames) <= 10
        # A source gap resets the complete temporal window, never reuses old evidence.
        assert cache.update(20.,torch.rand(3,32,32)) is None
    finally:
        torch.set_num_threads(previous)


def test_cache_rejects_training_mode():
    model = CNNLSTM('resnet18',hidden_size=8,pretrained=False)
    with pytest.raises(ValueError):
        CachedM3(model)

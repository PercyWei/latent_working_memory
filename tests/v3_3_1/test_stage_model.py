"""分阶段模型的扩展入口与参数加载契约。"""

import pytest
import torch

from latent_working_memory.v3_3_1.training.online_gain import online_qa_loss
from test_memory_coupled_latent_loop import tiny_model


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_implicit_expansion_requires_latent_controller(stage):
    model = tiny_model(stage)
    with pytest.raises(RuntimeError, match="_decision requires a latent controller"):
        model._decision(None, set(), None, None)
    with pytest.raises(RuntimeError, match="read_loop requires a latent controller"):
        model.read_loop(None, ())
    with pytest.raises(RuntimeError, match="online_qa_loss requires a latent controller"):
        online_qa_loss(model, {}, None, None, None)


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_permitted_requires_expansion_config(stage):
    model = tiny_model(stage)
    with pytest.raises(RuntimeError, match=r"_permitted requires model\.expansion"):
        model._permitted(None, set(), 0)


def test_trainable_state_load_accepts_only_allowed_omissions():
    model = tiny_model("stage_a")
    state = model.trainable_state_dict()
    omitted = "m4.mem_start"
    before = state.pop(omitted)
    updated = "m4.mem_end"
    state[updated].fill_(1)

    with pytest.raises(ValueError, match=r"missing method parameter names.*m4\.mem_start"):
        model.load_trainable_state_dict(state)
    with pytest.raises(ValueError, match=r"missing method parameter names.*m4\.mem_start"):
        model.load_trainable_state_dict(state, allowed_missing_keys={updated})

    model.load_trainable_state_dict(state, allowed_missing_keys={omitted, updated})
    loaded = model.trainable_state_dict()
    torch.testing.assert_close(loaded[omitted], before)
    torch.testing.assert_close(loaded[updated], state[updated])

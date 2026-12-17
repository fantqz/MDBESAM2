import torch

from models import MDBESAM2


def check_volume(logits, images):
    assert logits.shape == images.shape
    assert torch.isfinite(logits).all()
    assert ((logits.sigmoid() >= 0) & (logits.sigmoid() <= 1)).all()


@torch.no_grad()
def verify():
    torch.manual_seed(0)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = MDBESAM2(image_size=64).eval()
    images = torch.randn(5, 1, 64, 64)
    images[:, :, 16:48, 16:48] *= 100
    logits = model(images)
    check_volume(logits, images)

    empty = -torch.rand_like(images)
    assert not model.apgm(empty)
    empty[0, :, 24:32, 24:32] = 4
    empty[2, :, 24:32, 24:32] = 4
    empty[3, :, :4, :4] = 4
    assert set(model.apgm(empty)) == {0, 1, 2}

    state = model.segment(images)
    assert state.memory
    torch.testing.assert_close(state.logits, logits)
    points = [(28, 30, 1), (43, 41, 0)]
    single = model.refine(state, 2, points=points, radius=0)
    check_volume(single, images)
    assert not torch.equal(single[2], logits[2])
    torch.testing.assert_close(single[[0, 1, 3, 4]], logits[[0, 1, 3, 4]])
    assert state.memory[2]["point_inputs"]["point_labels"].tolist() == [[1, 0]]

    prior = state.memory.copy()
    updated = model.refine(state, 2, box=(18, 17, 38, 40))
    check_volume(updated, images)
    assert state.memory[2]["point_inputs"]["point_labels"].tolist() == [[2, 3, 1]]
    for z in range(len(images)):
        record = state.memory[z]
        assert record is not prior.get(z)
        features = record["maskmem_features"]
        assert features.shape == (1, 64, 4, 4) and torch.isfinite(features).all()
        assert not torch.equal(updated[z], single[z])
        torch.testing.assert_close(record["pred_masks_high_res"][0], updated[z])
    alternative = model.segment(images)
    propagated = model.refine(alternative, 2, points=points)
    for z in (1, 3):
        assert not torch.allclose(propagated[z], updated[z])
    final = model.refine(state, 1, points=[(22, 23, 1)])
    torch.testing.assert_close(final[2:], updated[2:])


if __name__ == "__main__":
    verify()

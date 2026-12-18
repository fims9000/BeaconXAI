import numpy as np

from scripts import build_counterfactual_card as builder
from scripts import build_counterfactual_card_pack as pack_builder


def test_card_masks_cover_all_one_to_three_bin_subsets():
    masks = builder._all_masks()
    assert len(masks) == 10 + 45 + 120
    assert all(1 <= len(m) <= 3 for m in masks)
    assert len(set(masks)) == len(masks)
    assert masks[0] == (0,)


def test_edge_fill_shift_preserves_shape_and_edge_values():
    arr = np.arange(20, dtype=float)
    shifted = builder._shift_edge(arr, 3)
    assert shifted.shape == arr.shape
    assert np.all(shifted[:3] == arr[0])
    assert np.allclose(shifted[3:], arr[:-3])
    shifted_neg = builder._shift_edge(arr, -3)
    assert np.all(shifted_neg[-3:] == arr[-1])
    assert np.allclose(shifted_neg[:-3], arr[3:])


def test_pack_channel_names_cover_two_three_axis_sensors():
    names = pack_builder._channel_names()
    assert names == [
        "acc1_x", "acc1_y", "acc1_z",
        "acc2_x", "acc2_y", "acc2_z",
    ]
    assert pack_builder._channel_names("electric_devices", 1) == ["ch0"]
    assert pack_builder._channel_names("japanese_vowels_eq", 12)[0] == "lpc0"

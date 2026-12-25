import torch

from arwl.device import pick
from arwl.tasks.ofdm import OFDMChannelEstimation
from arwl.tasks.pam4 import GRAY, bits_errors


def test_ofdm_run_is_repeatable_and_baselines_are_ordered():
    t = OFDMChannelEstimation(n_train=600, n_test_per_snr=100)
    cfg = dict(t.default, epochs=1)
    assert t.run(cfg, 3) == t.run(cfg, 3)
    b = t.baselines(3)
    ls, avg, genie = b.values()
    assert genie <= avg + 0.05 and avg < ls             # LMMSE beats interpolation; the genie is the floor


def test_gray_labels_differ_by_one_bit_between_neighbours():
    for i in range(3):
        assert bin(GRAY[i] ^ GRAY[i + 1]).count("1") == 1
    assert bits_errors(torch.tensor([0, 3]).numpy(), torch.tensor([0, 0]).numpy()) == 1


def test_device_pick_cpu():
    assert pick("cpu").type == "cpu"

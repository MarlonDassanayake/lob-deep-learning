import torch

from lobdl.models.cnn_lstm import CNNLSTM


def test_forward_shapes():
    model = CNNLSTM(n_eng=14)
    g = torch.randn(4, 1, 100, 40)
    x = torch.randn(4, 100, 14)
    out = model(g, x)
    assert out.shape == (4, 3)
    assert model.num_parameters() > 10_000


def test_variable_seq_len():
    model = CNNLSTM(n_eng=14)
    out = model(torch.randn(2, 1, 50, 40), torch.randn(2, 50, 14))
    assert out.shape == (2, 3)

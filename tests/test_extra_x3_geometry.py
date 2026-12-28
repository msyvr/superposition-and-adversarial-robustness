"""CPU invariants and saved-record checks only. No reader optimization."""

import runpy
from pathlib import Path

import pytest
import torch

FOLDER = Path(__file__).resolve().parents[1] / "scripts/extra/x3_reader_controls"


@pytest.mark.parametrize("columns", [3, 11, 17])
def test_frame_and_rotation(columns, monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    # torchvision is only required to check GPU version at launch
    api = runpy.run_path(str(FOLDER / "reader.py"))
    generator = torch.Generator().manual_seed(991)
    d = torch.randn((6, columns), generator=generator, dtype=torch.double)
    d = d / d.norm(dim=0)
    if columns == 17:
        d[:, 0] *= 10
    f, cert = api["minfp"].construct(d)
    r = api["control"](d, f)
    assert torch.allclose(d.norm(dim=0), f.norm(dim=0), atol=1e-12, rtol=0)
    assert torch.allclose(r.T @ r, d.T @ d, atol=1e-10, rtol=0)
    assert (r - d).norm().item() == pytest.approx((f - d).norm().item(), abs=1e-10)
    assert cert["isolated"] == {3: 3, 11: 0, 17: 1}[columns]
    assert cert["frame_potential"] == pytest.approx(cert["lower_bound"], rel=1e-9)


def test_input_interaction_and_certificates():
    api = runpy.run_path(str(FOLDER / "replay.py"))
    data = api["load"]()
    api["certificates"](data)
    table = api["comparison"](data)
    assert "|Mean|28.095|11.978|11.781|29.893|-0.997|17.115|" in table
    assert any("28/30" in v for v in table)
    assert any("30/30" in v for v in table)
    data["cifar10"][1]["active"] += 1
    with pytest.raises(ValueError, match="geometry identity"):
        api["certificates"](data)

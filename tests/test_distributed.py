"""Verify partial global batch scaling and a rank with no rows, on CPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


def worker(rank, path):
    from torch import distributed as dist

    from safeproj.train import update

    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        p = torch.nn.Parameter(torch.zeros(()))
        opt = torch.optim.SGD([p], lr=1.0)

        def loss(part):
            assert all(item in ((0.1, 0.3) if rank == 0 else (0.2,)) for item in part)
            return ((p - torch.tensor(part)) ** 2).sum()

        update(opt, [p], [0.1, 0.2, 0.3], 1, loss, 1)
        assert p.item() == pytest.approx(0.4)
        update(opt, [p], [0.3], 1, loss, 2)
        assert p.item() == pytest.approx(0.2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is not available")
def test_two_cpu_workers(tmp_path):
    torch.multiprocessing.spawn(worker, args=(str(tmp_path / "sync"),), nprocs=2)

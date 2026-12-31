import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


@pytest.mark.parametrize(
    "task,n,sizes,checkpoints",
    [
        ("hm", 8500, [64] * 132 + [52], [133, 266, 399]),
        ("evade", 7332, [128] * 57 + [36], [58]),
        ("math", 7956, [64] * 124, [62, 124, 186, 248]),
    ],
)
def test_paper_checkpoint_schedules(task, n, sizes, checkpoints):
    from safeproj.train import Schedule

    plan = Schedule(task, n)
    batches = list(plan.batches(list(range(n)), 42))
    assert [len(b) for b in batches[: len(sizes)]] == sizes
    assert sorted(plan.checkpoints) == checkpoints
    assert len(batches) == checkpoints[-1]
    assert len(set(x for b in batches[: len(sizes)] for x in b)) == sum(sizes)


def test_partial_microbatch_contributes_its_actual_size():
    from safeproj.train import update

    p = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([p], lr=1)

    def loss(items):
        return ((p - torch.tensor(items)) ** 2).sum()

    update(optimizer, [p], [0.1, 0.2, 0.3], 2, loss, 1)
    assert p.item() == pytest.approx(0.4)


def test_early_gradient_fuse_prevents_update():
    from safeproj.train import update

    p = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([p], lr=1)
    with pytest.raises(FloatingPointError):
        update(optimizer, [p], [0], 1, lambda _: 21 * p, 10)
    assert p.item() == 0
    update(optimizer, [p], [0], 1, lambda _: 21 * p, 11)
    assert p.item() == pytest.approx(-1)


def test_only_evidence_gets_the_trust_discount():
    from safeproj.opcd import opcd_loss

    verdict = torch.tensor(0.0, requires_grad=True)
    # KL(student || teacher) = 0.5 log(0.5/0.9) + 0.5 log(0.5/0.1).
    teacher = torch.tensor([[0.9, 0.1]]).log().requires_grad_()
    student = torch.zeros((1, 2), requires_grad=True)
    loss = opcd_loss(verdict, 0.2, student, teacher, trust=0.4, evidence_weight=0.7)
    loss.backward()
    assert loss.item() == pytest.approx(0.3 * 0.69314718 + 0.7 * 0.4 * 0.51082562)
    assert verdict.grad.item() == pytest.approx(0.09)
    assert teacher.grad is None
    assert student.grad.abs().sum() > 0


def test_vanilla_evade_normalizes_over_evidence_and_verdict():
    from safeproj.opcd import full_vocab_vanilla

    student = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    teacher = torch.log(torch.tensor([[0.1, 0.9], [0.5, 0.5], [0.2, 0.8]])).requires_grad_()
    result = full_vocab_vanilla(student[:-1], teacher[:-1], student[-1:], teacher[-1:])
    assert result.item() == pytest.approx((0.5108256238 + 0.22314355) / 3)
    result.backward()
    assert teacher.grad is None and student.grad[2].abs().sum() > 0


def test_transfer_administer_internvl_tokens():
    from safeproj.transfer import replace_visual_embeddings

    embeddings = torch.zeros(2, 4, 3)
    images = torch.arange(12).reshape(2, 2, 3).float()
    mask = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.bool)
    out = replace_visual_embeddings(embeddings, mask, images)
    torch.testing.assert_close(out[mask], images.flatten(0, 1))
    with pytest.raises(ValueError):
        replace_visual_embeddings(embeddings, ~torch.zeros_like(mask), images)


def test_constant_rate_for_appendix_transfer_runs():
    from safeproj.train import Schedule

    plan = Schedule("evade", 7332, 28, 1, 0, "constant")
    assert plan.checkpoints == {262}
    assert all(plan.scale(i) == 1 for i in (1, 42, 262))
    assert Schedule("hm", 8500, 64, 1, 0, "constant").checkpoints == {133}
    assert Schedule("evade", 7332, 64, 3, 5).checkpoints == {345}

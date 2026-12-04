import torch


def pgd_attack(
    model,
    x,
    y,
    criterion,
    epsilon,
    alpha,
    steps,
    constraints
):

    x_original = x.detach()

    x_adv = (
        x_original
        +
        torch.empty_like(x_original)
        .uniform_(-epsilon, epsilon)
    )

    x_adv = constraints.project(
        x_adv,
        x_original,
        epsilon
    )

    for _ in range(steps):

        x_adv.requires_grad_(True)

        logits = model(x_adv)

        loss = criterion(logits, y)

        model.zero_grad(set_to_none=True)

        loss.backward()

        with torch.no_grad():

            x_adv = (
                x_adv
                +
                alpha * x_adv.grad.sign()
            )

            x_adv = constraints.project(
                x_adv,
                x_original,
                epsilon
            )

    return x_adv.detach()

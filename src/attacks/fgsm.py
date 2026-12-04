import torch


def fgsm_attack(
    model,
    x,
    y,
    criterion,
    epsilon,
    constraints
):

    x_adv = x.detach().clone()
    x_adv.requires_grad = True

    logits = model(x_adv)

    loss = criterion(logits, y)

    model.zero_grad(set_to_none=True)

    loss.backward()

    perturbation = epsilon * x_adv.grad.sign()

    x_adv = x_adv.detach() + perturbation

    x_adv = constraints.project(
        x_adv,
        x,
        epsilon
    )

    return x_adv.detach()

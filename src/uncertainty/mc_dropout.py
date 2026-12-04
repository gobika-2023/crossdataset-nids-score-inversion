import torch
import torch.nn as nn


def enable_dropout(model):

    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def mc_dropout_predict(
    model,
    x,
    samples=30
):

    model.eval()

    enable_dropout(model)

    predictions = []

    for _ in range(samples):

        logits = model(x)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions.append(
            probabilities.unsqueeze(0)
        )

    predictions = torch.cat(
        predictions,
        dim=0
    )

    mean_probability = predictions.mean(
        dim=0
    )

    predictive_entropy = -(
        mean_probability
        *
        torch.log(
            mean_probability.clamp_min(1e-8)
        )
    ).sum(dim=1)

    return {
        "probabilities": mean_probability,
        "entropy": predictive_entropy,
        "samples": predictions
    }

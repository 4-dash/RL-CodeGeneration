"""Combine base rewards before passing their token scores to other rewards."""

import torch


def base_reward(function):
    """Mark a reward that contributes to the token mask used by later rewards."""
    function.is_base_reward = True
    return function


def group_rewards(functions, coefficients):
    base = []
    remaining = []
    for function, coefficient in zip(functions, coefficients, strict=True):
        group = base if getattr(function, "is_base_reward", False) else remaining
        group.append((function, coefficient))
    return base, remaining


def base_token_scores(responses, processing_class, syncode_scores, syncode_coef, base_rewards, labels, **kwargs):
    if syncode_scores is None:
        syntax = torch.zeros_like(responses, dtype=torch.bfloat16)
    else:
        syntax = syncode_coef * syncode_scores.to(responses.device)

    scores = syntax
    for function, coefficient in base_rewards:
        contribution = function(responses, processing_class, syntax, labels, **kwargs)
        if contribution.shape != responses.shape:
            raise ValueError(f"{function.__name__} must return one score per response token")
        scores = coefficient * contribution.to(responses.device) + scores
    return scores

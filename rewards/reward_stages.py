"""Combine base rewards before passing their token scores to other rewards."""

import torch


def base_reward(function):
    """Mark a reward that is scored before task rewards."""
    function.is_base_reward = True
    return function


def group_rewards(functions, coefficients):
    base = []
    remaining = []
    for function, coefficient in zip(functions, coefficients, strict=True):
        group = base if getattr(function, "is_base_reward", False) else remaining
        group.append((function, coefficient))
    return base, remaining


def base_token_scores(responses, processing_class, syncode_scores, syncode_coef, base_rewards, labels,
                      *, return_mask=False, **kwargs):
    """Compute base scores and optionally the scores used to select tokens for task rewards."""
    if syncode_scores is None:
        syntax = torch.zeros_like(responses, dtype=torch.bfloat16)
    else:
        syntax = syncode_coef * syncode_scores.to(responses.device)

    scores = syntax
    mask_scores = syntax
    for function, coefficient in base_rewards:
        contribution = function(responses, processing_class, syntax, labels, **kwargs)
        if contribution.shape != responses.shape:
            raise ValueError(f"{function.__name__} must return one score per response token")
        contribution = contribution.to(responses.device)
        weighted = coefficient * contribution
        scores = weighted + scores
        if return_mask:
            if getattr(function, "use_for_token_selection", True) is False:
                # Keep the reward's positive baseline when selecting code for task rewards.
                weighted = coefficient * torch.ones_like(contribution)
            mask_scores = weighted + mask_scores
    if return_mask:
        return scores, mask_scores
    return scores

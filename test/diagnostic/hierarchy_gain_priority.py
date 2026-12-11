"""Offline probe of gain magnitude in frozen query ranking."""

from torch.nn import functional as F


def linear_gain_priority(result):
    return result["improve"] + result["gain"] + F.logsigmoid(result["legal"])


def use_linear_gain_priority(policy):
    def replace_priority(module, args, result):
        result["priority"] = linear_gain_priority(result)

    return policy.register_forward_hook(replace_priority)

"""Observation schedule shared by the variational drivers."""

from operator import index


def run_steps(driver, n_steps, callback, log_every):
    n_steps, log_every = index(n_steps), index(log_every)
    if n_steps < 0 or log_every < 1:
        raise ValueError("n_steps must be nonnegative and log_every positive")

    # A callback may exist only on rank zero. All ranks must still take
    # the same diagnostic collectives on the scheduled steps.
    parallel = getattr(driver.state, "parallel", None)
    observe = callback is not None or getattr(parallel, "group", None) is not None
    result = None
    for step in range(n_steps):
        report = step == n_steps - 1 or (observe and driver.iteration % log_every == 0)
        result = driver.step(diagnostics=report)
        if callback is not None and report:
            callback(result)
    return result

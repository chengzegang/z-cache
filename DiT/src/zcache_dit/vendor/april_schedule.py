"""DiT's April 23 dual-anchor sampler, specialized to zero inversion steps."""

from collections import defaultdict


APRIL_COMMIT = "f050dde315277823d80acfcb60119c3e5a387f62"
APRIL_MAX_ORDER = 4
APRIL_PAST_WEIGHT = 0.33


def april_schedule(steps, n, force_final_full=False):
    """Yield the April sampler's actual model evaluations in execution order."""
    if steps < 4 or steps > 1000 or n < 2 or n >= steps - 1:
        raise ValueError("April schedule requires 4 <= steps <= 1000 and 2 <= n < steps - 1")

    last_anchor = -1
    for start in range(steps - 1, 0, -n):
        end = max(start - n, 0)
        if end > n:
            probe = end + 1
            for step in range(start, probe, -1):
                yield step, "full" if step == steps - 1 else "predict"
            # A discarded stochastic probe supplies the future features. Only
            # its endpoint is revisited when the historical invert_steps is 0.
            yield probe, "probe"
            yield probe, "merge"
            last_anchor = probe
        else:
            # The original open endpoint omits step 0. Preserve the same
            # modulo phase even on short grids that have no probe window.
            for step in range(start, end, -1):
                if (last_anchor - step) % n == 0:
                    yield step, "full"
                    last_anchor = step
                else:
                    yield step, "predict"
    if force_final_full:
        yield 0, "full"


def april_zcache_sample_loop(
    diffusion, model, shape, *, forecast_steps, noise, device,
    model_kwargs=None, clip_denoised=True, progress=False, force_final_full=False,
):
    """Execute the April schedule with the release's shared DDIM and DiT blocks."""
    import torch

    calls = april_schedule(diffusion.num_timesteps, forecast_steps, force_final_full)
    if progress:
        from tqdm.auto import tqdm

        calls = tqdm(calls)

    # Each model block owns separate attention and MLP Taylor coefficients.
    # Allocate on first use so the same sampler can run smaller DiT variants.
    cache = {
        "cache": defaultdict(lambda: defaultdict(dict)),
        "last_activated_step": -1,
        "max_order": APRIL_MAX_ORDER,
        # The release block accepts the future weight; April specified the past weight.
        "weight": 1 - APRIL_PAST_WEIGHT,
    }
    latent = noise
    with torch.no_grad():
        for step, action in calls:
            probe = action == "probe"
            merge = action == "merge"
            full = probe or action == "full"
            cache["step"] = step
            cache["type"] = "full" if full else "taylor"
            cache["merge_features"] = merge
            cache["update_merged_features"] = merge
            if probe:
                # The shared block saves its previous coefficients here while
                # building the future anchor. It replaces coefficient dicts,
                # so the historical deep copy of every tensor is unnecessary.
                cache["last_cache"] = defaultdict(dict)
                cache["second_last_activated_step"] = cache["last_activated_step"]

            timestep = torch.full((shape[0],), step, device=device, dtype=torch.long)
            update = diffusion.p_sample if probe else diffusion.ddim_sample
            out = update(model, latent, timestep, clip_denoised=clip_denoised,
                         model_kwargs=model_kwargs, cache_dict=cache)
            if not probe:
                latent = out["sample"]
            if full:
                cache["last_activated_step"] = step
            if merge:
                # The merged result is now the past anchor for the next window.
                del cache["last_cache"]
    return latent

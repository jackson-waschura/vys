"""From the eight fixed tests to the weather a machine really stands in."""
import jax.numpy as jnp

# rows of names.PROBES: 0 still, 1 slow river, 2 fast river, 3 wind, 4 storm, 5 slow river + wind, 6 frost, 7 frost + wind


def blend(profile, speed, wind, temp):
    """Profile with the probe axis of effect, temp, fuel and power replaced by the value at one river speed (m/s), wind
    (m/s) and air temperature (C). Rivers and winds add up as measured; in frost the frozen tests are used alone."""
    v, u = jnp.clip(speed, 0., 4.), jnp.clip(wind, 1., 20.)
    slow, fast = jnp.clip(v, 0., 1.), jnp.clip((v - 1) / 1.5, 0., 1.6)
    mild, hard = jnp.clip((u - 1) / 6, 0., 1.), jnp.clip((u - 7) / 7, 0., 1.5)
    slow, mild = slow ** 1.5, mild ** 1.5                                   # little happens below the first test
    ice = jnp.clip((1. - temp) / 3., 0., 1.)                                # 1 C open, -2 C frozen

    def mix(f):
        f = jnp.moveaxis(f, 0, -1)
        river = slow * (f[..., 1] - f[..., 0]) + fast * (f[..., 2] - f[..., 1])
        air = mild * (f[..., 3] - f[..., 0]) + hard * (f[..., 4] - f[..., 3])
        both = slow * mild * (f[..., 5] - f[..., 1] - f[..., 3] + f[..., 0])
        gale = jnp.where(f[..., 3] > 0, f[..., 4] / jnp.maximum(f[..., 3], 1e-9), 1.).clip(.5, 8.)
        cold = f[..., 6] + mild * (f[..., 7] - f[..., 6]) * (1 + hard * (gale - 1))
        return jnp.maximum((1 - ice) * (f[..., 0] + river + air + both) + ice * cold, 0.)
    return profile.replace(effect=mix(profile.effect), temp=mix(profile.temp), fuel=mix(profile.fuel), power=mix(profile.power))

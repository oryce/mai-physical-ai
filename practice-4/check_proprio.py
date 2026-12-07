"""Verify joint observations after reset and after actual physics steps."""
import numpy as np
from env import PandaPickCubeEnv


env = PandaPickCubeEnv()
try:
    env.reset(seed=0)
    initial = env.get_proprio()
    print("shape", initial.shape, "proprio_dim", env.proprio_dim, "dtype", initial.dtype)
    print("min/max", float(initial.min()), float(initial.max()))
    print("home qpos", initial[:9])
    print("home qvel", initial[9:])
    assert initial.shape == (env.proprio_dim,) == (16,)
    assert initial.dtype == np.float32
    assert np.isfinite(initial).all()
    np.testing.assert_array_equal(initial[9:], np.zeros(7))
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.step(rng.uniform(-0.3, 0.3, size=8).astype(np.float32))
    moved = env.get_proprio()
    assert np.isfinite(moved).all()
    assert np.any(moved[:9] != initial[:9]) and np.any(moved[9:] != 0)
    print("qvel after 10 steps", moved[9:])
finally:
    env.close()

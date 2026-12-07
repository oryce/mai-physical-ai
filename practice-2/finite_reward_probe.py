"""Record the first invalid reward without altering rollout values or control flow."""
import json
from pathlib import Path

import numpy as np
import torch


def instrument_reward_step(env, path):
    original_step = env.step
    path = Path(path)
    step_number = 0

    def checked_step(action):
        nonlocal step_number
        step_number += 1
        output = original_step(action)
        reward = output[1]
        bad = torch.where(~torch.isfinite(reward.reshape(-1)))[0]
        if bad.numel() and not path.exists():
            rows = bad[:32].detach().cpu().numpy()
            state = env.env_state

            def describe(values):
                selected = np.asarray(values)[rows]
                return {
                    "finite_by_row": np.isfinite(selected).reshape(len(rows), -1).all(axis=1).tolist(),
                    "values": [[float(v) if np.isfinite(v) else str(v) for v in row]
                               for row in selected.reshape(len(rows), -1)],
                }

            fields = {
                "jax_reward": state.reward, "observations": state.obs,
                "done": state.done, "qpos": state.data.qpos, "qvel": state.data.qvel,
                "control": state.data.ctrl, "raw_action": action.detach().cpu().numpy(),
                "torch_reward": reward.detach().cpu().numpy(), **state.metrics,
            }
            report = {"step": step_number, "invalid_reward_count": bad.numel(), "rows": rows.tolist(),
                      "fields": {name: describe(value) for name, value in fields.items()}}
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return output

    env.step = checked_step

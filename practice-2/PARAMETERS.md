# Параметры обучения PandaPickCube

| Параметр | Где задаётся | Штатное значение | Группа |
| --- | --- | ---: | --- |
| `num_envs` | `train.py --num_envs`, автонастройка в `device_utils.default_num_envs()` | 4096 при CUDA, 64 иначе | Среда |
| `max_iters` | `train.py --max_iters` | 1001 | Алгоритм |
| `learning_rate` | `manipulation_params.rsl_rl_config(ENV_NAME)`, словарь `algorithm` в `config.py` | 0,001, расписание adaptive | Алгоритм |
| `gripper_box` | `registry.get_default_config(ENV_NAME).reward_config.scales.gripper_box` | 4,0 | Награда |

# Практика 2 · PandaPickCube

Четыре обязательных сравнения завершены. Пять коротких запусков сохранены как предварительная серия. Штатный baseline — 4096 сред и 1001 итерация.

Результаты и команды — в [RESULT.md](RESULT.md). Таблица расположения параметров — в [PARAMETERS.md](PARAMETERS.md). Гипотеза самостоятельного эксперимента записана в [HYPOTHESIS.md](HYPOTHESIS.md).

Код основан на клоне Practice_1 (`ap-physicalai-1`, коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`). Здесь добавлены CLI для одного веса награды, фиксация конфига и seed, копирование тензоров между JAX ROCm и CPU PyTorch и единый инференс из десяти эпизодов.

## Воспроизведение на Linux с AMD GPU

Используется Python 3.12. [requirements-observed.txt](requirements-observed.txt) фиксирует версии рабочего окружения. PyTorch CPU получен из индекса `https://download.pytorch.org/whl/cpu`, пакеты JAX ROCm и ROCm SDK — из `https://stable.repo.amd.com/rocm/jax/whl-next/`. Для записи MP4 необходим работающий EGL и FFmpeg.

```bash
uv venv --python 3.12
uv pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://stable.repo.amd.com/rocm/jax/whl-next/ \
  --extra-index-url https://stable.repo.amd.com/rocm/core/whl-next/ \
  -r requirements-observed.txt
bash run.sh
bash evaluate.sh
.venv/bin/python summarize.py
```

В каждом каталоге `logs/<эксперимент>/` сохранены конфигурации, консольный лог, события TensorBoard и веса. `evaluation.json` содержит оценку по эпизодам и `seed42.mp4` показывает один эпизод. Для повторного запуска используйте отдельную копию каталога, чтобы сохранить исходные логи.

```bash
.venv/bin/python -m tensorboard.main --logdir logs
```

## Обязательная серия

Штатная точка отсчёта — прочитанный и повторно оценённый `my_first_run` из Практики 1. Для каждого варианта полный запуск оформлен в `run_full.sh`. Вариант `scale` меняет число сред с 4096 до 64 при 1001 итерации. Варианты `box`, `qpos` и `floor` сохраняют 4096 сред и 1001 итерацию, меняя по одному весу. Самостоятельная гипотеза записана в [HYPOTHESIS_FULL.md](HYPOTHESIS_FULL.md). Сценарий рассчитан на последовательное выполнение после освобождения GPU. Сравнение с исходным запуском T4 ограничено отличиями симуляционного бэкенда и железа.

После завершения обучения `bash evaluate_full.sh` оценивает все четыре новых чекпоинта при тех же десяти seed и пороге, что и штатный baseline. Скрипту можно передать путь к одному готовому чекпоинту для поэтапной проверки. Colab-вариант запускается из [practice-2-full.ipynb](practice-2-full.ipynb), выгруженные каталоги распаковываются в `logs/`.

`.venv/bin/python summarize_full.py --cpu-reference` проверяет финальные чекпоинты, неизменность полей PPO и веса награды каждого варианта, рассчитывает дельты и отдельно проверяет обе части самостоятельной гипотезы. [Итоговые метрики](full_metrics.json).

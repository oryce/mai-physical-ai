# Практика 4 · Physical AI

**Статус:** четыре конфигурации обучены по 100 эпох на общем датасете. Для каждой подтверждены FP32 eval и 50 rollout-эпизодов. Архивный RGB проверен отдельно. Практикум подтвердил 7/8 уроков. Личная анкета оставлена пустой.

Задания взяты из темы «Практика 4» модуля «Проблемы, тестирование и масштабирование Physical AI». Рабочая копия стартового репозитория находится в `ap-physiclaai-4`, исходный коммит `c6bdcbb1a6f751b03b6864c2be2b720e03901fd6`, реализация `d5d6acb`, дисковый кеш и возобновление `88ba334`, неблокирующий перенос входов `17d5236`. [Яндекс Практикум](https://practicum.yandex.ru/profile/ap-physicalai-st/) · [Стартовый репозиторий](https://github.com/yandex-praktikum/ap-physiclaai-4)

## Наблюдения и данные

- Проприоцепция содержит 9 положений (7 суставов руки и 2 пальца) и 7 скоростей суставов руки. Наблюдение формы `(16,)` и типа `float32` записывается вместе с RGB и действием из того же шага. BC получает только заданные наблюдения. Эксперт использует исходный privileged state. [Проверка reset и движения](evidence/check-proprio.log)
- Штатный RL-эксперт Практики 4 имеет SHA-256 `0e2745f26362af4e22565d82729e77f8339a445d7b5d3ceb04011ba87e984b01`, совпадающий с экземпляром из Практики 3.
- Полный сбор завершён на встроенной Radeon через EGL и CPU-инференсе эксперта. Train seed 42 дал 10 000 успешных эпизодов из 10 071 попытки и 458 269 кадров за 7 346 с. Eval seed 100 дал 200 успешных эпизодов из 202 попыток и 9 712 кадров за 152 с. В обоих наборах формат LeRobot v3, H.264, 20 кадров в секунду и лимит 2 МБ на MP4-сегмент. [Команда полного сбора](collect_full.sh) · [Журнал train](evidence/collect-train_10k.log) · [Журнал eval](evidence/collect-eval.log)
- Проверены непрерывность метаданных эпизодов, число строк, конечность `state` / `proprio` / `action`, размеры и типы полей, временные метки и соответствие длительности MP4 длине эпизода. Проверка декодировала первый кадр каждого видеосегмента. Статистики нормализации рассчитаны только по 458 269 train-кадрам. [Полная верификация и train mean/std](evidence/verify-dataset.log)
- CPU-пилот llvmpipe записал 10/10 эпизодов за 68 с. Встроенная Radeon записала 20/20 и 784 кадра за 11 с сбора, RX 9070 XT — 20/20 и те же 784 кадра за 3 с. В замере RX одновременно работал полный iGPU-сбор, настройки энкодера и сегментов между пилотами различались. В двух аппаратных пилотах суставные данные, действия и метки времени совпали точно. Средняя абсолютная разница декодированного RGB составила 0.15 из 255 на канал. [CPU](evidence/pilot-collect.log) · [iGPU](evidence/pilot-egl.log) · [RX 9070 XT](evidence/pilot-rx9070xt.log) · [Сопоставление](evidence/pilot-parity.log)
- Штатные тесты проверили синхронность, LeRobot writer, режимы BC и загрузку чекпоинтов. [25 тестов](evidence/pytest.log) · [Проверка метаданных пилотов](evidence/verify-pilots.log)
- В коротких прогонах на малых пилотах проверены один полный цикл train/eval для `both/identity` и `proprio/mlp`, восстановление модальностей и train mean/std из чекпоинтов, а также запуск proprio rollout. Эти результаты относятся к проверке кода. [Identity smoke](evidence/smoke-both-identity.log) · [Проверка буферов](evidence/smoke-checkpoint-stats.log) · [Proprio rollout smoke](evidence/smoke-rollout-proprio.log)

## Ожидания до новых запусков

- `bc_both_mlp` может снизить число отказов после захвата: суставные положения и скорости добавят сведения о текущем движении, которыми кадр с камеры на гриппере располагает лишь косвенно. Ожидаю небольшой выигрыш по SR относительно RGB baseline.
- `bc_proprio` ожидаемо достигнет 0–5 успехов из 50. Положение куба рандомизировано, а суставные данные сами по себе не определяют его при старте.
- `bc_both_identity` ожидаемо окажется в пределах 5 успехов от `bc_both_mlp` в любую сторону. Нормализованные 16 значений доступны декодеру напрямую, и MLP может дать как полезные признаки динамики, так и мало эффекта при той же визуальной ветке.

## Результаты

| Модель | Вход | Proprio encoder | Train | Эпохи / batch / lr | Лучший eval MSE | SR на 50, seed 999 | Типичные ошибки |
|---|---|---|---:|---|---:|---:|---|
| `bc_image` · архивный ориентир | RGB 84 × 84 | — | 10 000, архив курса | 100 / 64 / 1e-4 | 0.01806377, эпоха 97, исходный eval | **42/50 (84%)** | 4 прогона без достижения цели, 4 с падением куба после подъёма |
| `bc_image` · собственный контроль | RGB 84 × 84 | — | 10 000, собственный сбор | 100 / 64 / 1e-4 | 0.02761757, эпоха 97 | **45/50 (90%)** | 2 раза куб не поднят, 3 раза упал после подъёма |
| `bc_both_mlp` | RGB и суставы | MLP | 10 000, собственный сбор | 100 / 64 / 1e-4 | 0.01171126, эпоха 100 | **48/50 (96%)** | 2 раза куб упал после подъёма |
| `bc_proprio` | Суставы | MLP | 10 000, собственный сбор | 100 / 64 / 1e-4 | 0.02474351, эпоха 94 | **1/50 (2%)** | 43 раза куб не поднят, 6 раз упал после подъёма |
| `bc_both_identity` | RGB и суставы | Identity | 10 000, собственный сбор | 100 / 64 / 1e-4 | 0.01172419, эпоха 99 | **45/50 (90%)** | 5 раз куб упал после подъёма |

В Уроке 2 разрешён готовый RGB-чекпоинт Практики 3. Использован `best.pt` из штатного архива курса, сохранённый как `checkpoints/bc_10k_best.pt` (SHA-256 `7a55f66c4ba59fa4184fd22405856b642965d10dba25dd74fb65351fd64b0c60`). В исходном `last.pt` финальный eval MSE равен 0.01818251. На новом eval из 9 712 кадров тот же `best.pt` дал FP32 MSE 0.02980061. [Повторный eval архивной модели](evidence/eval-bc_image-archive.log) Rollout в Практике 4 выполнен самостоятельно на MuJoCo 3.11.0, RX 9070 XT EGL и CPU-инференсе. Урок приводит ориентир 45/50. Готовая RGB-модель обучалась на другом архивном наборе из 10 000 эпизодов, поэтому сравнение с ней дополнительно включает различие данных. [Урок 2](https://practicum.yandex.ru/learn/ap-physicalai-st/courses/c4787d13-ca7b-4168-a67d-b399eda8f2cd/sprints/1107141/topics/3e4e5d9d-211f-41bf-be07-bccb476515de/lessons/2a8044ae-6dac-479d-9f22-f2a0d702fbac/) · [Архив курса](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ) · [Собственный rollout](evidence/rollout-bc_image.log)

Собственный `bc_image` закончил 100 эпох на общем датасете. Финальные train MSE 0.001735 и eval MSE 0.027959. Повторный FP32 eval лучшего чекпоинта дал 0.02761757 на всех 9 712 кадрах. Для итогового сравнения используется этот контроль. [Обучение](evidence/train-bc_image.log) · [Eval](evidence/eval-bc_image.log) · [Rollout](evidence/rollout-bc_image-full.log)

При добавлении proprio через MLP на тех же train/eval наборах финальный train MSE снизился с 0.001735 до 0.000870, а лучший eval MSE — с 0.02761757 до 0.01171126, на 57.6%. Обе кривые train снижались, eval колебался после начального снижения. В rollout MLP дал на 3 успеха больше (6 процентных пунктов). Наблюдавшиеся отказы сократились с пяти до двух, оба оставшихся связаны с падением куба после подъёма. Проверка охватывает один seed обучения и один набор из 50 начальных состояний. [Кривые TensorBoard](evidence/loss-image-vs-both.png) · [Eval](evidence/eval-bc_both_mlp.log) · [Rollout](evidence/rollout-bc_both_mlp-full.log)

Модель `bc_proprio` завершила 100 эпох на одном CPU-потоке. Финальные train MSE 0.02058768 и eval MSE 0.02581279. Повторный FP32 eval лучшего чекпоинта по всем 9 712 кадрам дал 0.02474351. Mean/std из его буферов точно совпали с пересчитанными статистиками train. Результат 1/50 попал в записанный заранее диапазон 0–5 успехов. Собственный RGB-контроль дал 45/50. Мультимодальная MLP-модель дала 48/50. [Обучение](evidence/train-bc_proprio.log) · [FP32 eval](evidence/eval-bc_proprio.log) · [Rollout](evidence/rollout-bc_proprio.log) · [Лучший чекпоинт](ap-physiclaai-4/logs/bc_proprio/checkpoints/best.pt)

### Ablation на одинаковых начальных состояниях

- **Модальности.** При том же seed 999 MLP выиграла у RGB-контроля на пяти состояниях, а RGB-контроль у MLP — на двух. Итоговый выигрыш составил 3 эпизода из 50. Результат proprio-only (1/50) согласуется с ожиданием 0–5 и показывает роль камеры в этой задаче: положения и скорости суставов сами по себе почти никогда не приводили к подъёму и размещению куба.
- **Энкодер.** Identity дала 45/50 против 48/50 у MLP, в пределах ожидаемой разницы до пяти успехов. Все 45 успехов identity также получились у MLP. MLP дополнительно решила эпизоды 14, 20 и 46. Лучшие FP32 ошибки отличаются примерно на 0.000013. Финальные train/eval MSE identity составили 0.00090921 / 0.01200179. Измеренный выигрыш MLP относится к одному seed обучения и к этим 50 состояниям. [Eval identity](evidence/eval-bc_both_identity.log) · [Rollout identity](evidence/rollout-bc_both_identity-full.log) · [Кривые четырёх моделей](evidence/loss-curves.png)

Добавление сенсора затронуло среду, синхронную запись LeRobot, нормализацию, модель и closed-loop оценку. Совместное использование камеры и суставов дало наибольший наблюдаемый SR, а сравнение двух способов объединения показало, что похожий eval MSE может сопровождаться разным поведением в rollout.

## Воспроизведение

Рабочий каталог для команд ниже — `practice-4/ap-physiclaai-4`. Использовано отдельное окружение `practice-4/.venv` на основе копии локального PyTorch 2.7.1 + ROCm, LeRobot 0.4.4 и TorchCodec 0.5.0 с MuJoCo 3.11.0, timm 1.0.28 и TensorBoard 2.21.0.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=../.venv/bin/python
"$py" -m pytest -q
DRI_PRIME=pci-0000_03_00_0 HIP_VISIBLE_DEVICES=-1 "$py" -u ../run_egl.py inference.py \
  --checkpoint checkpoints/bc_10k_best.pt --model bc --episodes 50 --seed 999
../collect_full.sh
PYTHONPATH="$PWD" HIP_VISIBLE_DEVICES=-1 "$py" ../verify_dataset.py
```

Для сравнения кривых Урок 5 требует собственный `bc_image` на том же LeRobotDataset. Ниже команды для четырёх вариантов. Для CNN используется BF16 autocast в train и FP32 в eval. Proprio-only обучается на CPU в FP32.

```bash
"$py" -u train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval \
  --exp_name bc_image --obs_mode image --proprio_encoder_type mlp \
  --epochs 100 --batch_size 64 --lr 1e-4 --seed 42 --frame-cache-dir ../frame-cache --num_workers 0 --amp
"$py" -u train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval \
  --exp_name bc_both_mlp --obs_mode both --proprio_encoder_type mlp \
  --epochs 100 --batch_size 64 --lr 1e-4 --seed 42 --frame-cache-dir ../frame-cache --num_workers 0 --amp
"$py" -u train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval \
  --device cpu --exp_name bc_proprio --obs_mode proprio --proprio_encoder_type mlp \
  --epochs 100 --batch_size 64 --lr 1e-4 --seed 42 --num_workers 0
"$py" -u train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval \
  --exp_name bc_both_identity --obs_mode both --proprio_encoder_type identity \
  --epochs 100 --batch_size 64 --lr 1e-4 --seed 42 --frame-cache-dir ../frame-cache --num_workers 0 --amp
```


Rollout каждого `logs/<вариант>/checkpoints/best.pt` использует 50 эпизодов и seed 999. RGB-модели оцениваются на том же RX 9070 XT EGL, что архивный ориентир. Для `bc_proprio` камера отключена, физика и критерий успеха общие. `best.pt` выбирается по минимальному eval MSE. Веса и train mean/std хранятся вместе в `model_state_dict`. TensorBoard читает кривые из `logs/<вариант>`.

## Практикум

| Урок | Статус |
|---|---|
| 1. Зачем роботу новые сенсоры | Зачтён |
| 2. Текущая конфигурация наблюдений и baseline | Зачтён, архивный чекпоинт и собственный rollout подтверждены |
| 3. Добавление проприоцепции в среду | Зачтён |
| 4. Адаптация сбора данных и сбор датасета | Зачтён, train 10 000 и eval 200 собраны и проверены |
| 5. Обучение модели на расширенных наблюдениях | Зачтён. Обе модели обучены по 100 эпох на общем датасете, кривые сравнены |
| 6. Rollout-оценка и сравнение с baseline | Зачтён. Сопоставлены 45/50 у RGB и 48/50 у RGB + proprio MLP |
| 7. Ablation-эксперимент и итоги практики | Зачтён. Модальный и архитектурный ablation завершены |
| 8. Обратная связь | Личная анкета оставлена пустой |

Опубликованные best.pt содержат веса и метаданные инференса без optimizer/RNG. Для продолжения обучения нужен локальный полный чекпоинт.

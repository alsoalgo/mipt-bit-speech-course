# Homework 2

GigaAM-CTC: дообучение на FLEURS (ru_ru) и оценка WER

## Решение

### Инициализация окружения (Python 3.12) и зависимости

```bash
uv python pin 3.12
git clone git@github.com:salute-developers/GigaAM.git
uv pip install -r requirements.txt
uv pip install -e ./GigaAM  
uv run python -c "import gigaam; print('gigaam OK')" 
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### Обучение (GigaAM-CTC из GitHub, [GigaAM-CTC](https://github.com/salute-developers/GigaAM/tree/main))

```bash
uv run train_gigaam_fleurs_ru.py \
  --gigaam-variant ctc \
  --dataset-name google/fleurs \
  --dataset-config ru_ru \
  --output-dir ./output \
  --num-train-epochs 3 \
  --learning-rate 1e-4 \
  --train-batch-size 2 \
  --eval-batch-size 2 \
  --logging-steps 50 \
  --save-steps 50 \
  --eval-steps 50
```

Что сохраняется:
- output/checkpoints/step_*.pt — чекпоинты
- output/best.pt — лучший по WER
- output/last.pt — финальный
- output/step_metrics.jsonl — loss/WER по шагам (JSONL)
- output/eval_metrics.json — итоговый WER

В репозитории также уже представлен полученные локальные чекпоинты.  
Выбрал часть из них для репозитория (взял некоторые последние с +- хорошим WER, чтобы не раздувать репозиторий).

### Полученный локальный вывод при запуске обучения:

```bash
uv run train_gigaam_fleurs_ru.py \
  --gigaam-variant ctc \
  --dataset-name google/fleurs \
  --dataset-config ru_ru \
  --output-dir ./output \
  --num-train-epochs 3 \
  --learning-rate 1e-4 \
  --train-batch-size 2 \
  --eval-batch-size 2 \
  --logging-steps 50 \
  --save-steps 50 \
  --eval-steps 50
Loading GigaAM (GitHub, seminar-style)...
Preparing FLEURS dataset...
epoch 0 step 50 loss 1.0205
eval step 50 WER 0.1051
best improved -> 0.1051; saved best.pt
epoch 0 step 100 loss 0.0056
eval step 100 WER 0.0809
best improved -> 0.0809; saved best.pt
epoch 0 step 150 loss 0.0533
eval step 150 WER 0.0728
best improved -> 0.0728; saved best.pt
epoch 0 step 200 loss 0.0888
eval step 200 WER 0.1078
epoch 0 step 250 loss 0.0182
eval step 250 WER 0.0889
epoch 0 step 300 loss 0.1071
eval step 300 WER 0.1105
epoch 0 step 350 loss 0.0041
eval step 350 WER 0.0809
epoch 0 step 400 loss 0.0631
eval step 400 WER 0.0943
epoch 0 step 450 loss 0.0952
eval step 450 WER 0.0889
epoch 0 step 500 loss 0.0938
eval step 500 WER 0.0701
best improved -> 0.0701; saved best.pt
epoch 0 step 550 loss 0.0708
eval step 550 WER 0.0836
epoch 0 step 600 loss 0.0375
eval step 600 WER 0.0647
best improved -> 0.0647; saved best.pt
epoch 0 step 650 loss 0.0129
eval step 650 WER 0.0782
epoch 0 step 700 loss 0.1516
eval step 700 WER 0.0889
epoch 0 step 750 loss 0.0482
eval step 750 WER 0.0782
epoch 0 step 800 loss 0.0439
eval step 800 WER 0.0889
epoch 0 step 850 loss 0.0245
eval step 850 WER 0.0755
epoch 0 step 900 loss 0.0679
eval step 900 WER 0.0970
epoch 0 step 950 loss 0.0204
eval step 950 WER 0.0889
epoch 0 step 1000 loss 0.1285
eval step 1000 WER 0.0809
epoch 0 step 1050 loss 0.0172
eval step 1050 WER 0.0836
epoch 0 step 1100 loss 0.0503
eval step 1100 WER 0.0943
epoch 0 step 1150 loss 0.0038
eval step 1150 WER 0.0728
epoch 0 step 1200 loss 0.0389
eval step 1200 WER 0.0755
epoch 0 step 1250 loss 0.0106
eval step 1250 WER 0.0755
epoch 1 step 1300 loss 0.0104
eval step 1300 WER 0.0836
epoch 1 step 1350 loss 0.0202
eval step 1350 WER 0.0809
epoch 1 step 1400 loss 0.0069
eval step 1400 WER 0.0863
epoch 1 step 1450 loss 0.0059
eval step 1450 WER 0.0701
epoch 1 step 1500 loss 0.0062
eval step 1500 WER 0.0916
epoch 1 step 1550 loss 0.0035
eval step 1550 WER 0.0782
epoch 1 step 1600 loss 0.0541
eval step 1600 WER 0.0728
epoch 1 step 1650 loss 0.0021
eval step 1650 WER 0.0809
epoch 1 step 1700 loss 0.1107
eval step 1700 WER 0.0728
epoch 1 step 1750 loss 0.0103
eval step 1750 WER 0.0755
epoch 1 step 1800 loss 0.0136
eval step 1800 WER 0.0755
epoch 1 step 1850 loss 0.0457
eval step 1850 WER 0.0782
epoch 1 step 1900 loss 0.0013
eval step 1900 WER 0.0728
epoch 1 step 1950 loss 0.0025
eval step 1950 WER 0.0863
epoch 1 step 2000 loss 0.0214
eval step 2000 WER 0.0701
epoch 1 step 2050 loss 0.0043
eval step 2050 WER 0.0782
epoch 1 step 2100 loss 1.2757
eval step 2100 WER 0.0782
epoch 1 step 2150 loss 0.0050
eval step 2150 WER 0.0836
epoch 1 step 2200 loss 0.0216
eval step 2200 WER 0.0836
epoch 1 step 2250 loss 0.0109
eval step 2250 WER 0.0755
epoch 1 step 2300 loss 0.0263
eval step 2300 WER 0.0836
epoch 1 step 2350 loss 0.0625
eval step 2350 WER 0.0836
epoch 1 step 2400 loss 0.0463
eval step 2400 WER 0.0863
epoch 1 step 2450 loss 0.0660
eval step 2450 WER 0.0755
epoch 1 step 2500 loss 0.0826
eval step 2500 WER 0.0863
epoch 1 step 2550 loss 0.0128
eval step 2550 WER 0.0836
epoch 2 step 2600 loss 0.0080
eval step 2600 WER 0.0863
epoch 2 step 2650 loss 0.0038
eval step 2650 WER 0.0728
epoch 2 step 2700 loss 0.0072
eval step 2700 WER 0.0755
epoch 2 step 2750 loss 0.0031
eval step 2750 WER 0.0755
epoch 2 step 2800 loss 0.0022
eval step 2800 WER 0.0755
epoch 2 step 2850 loss 0.0115
eval step 2850 WER 0.0782
epoch 2 step 2900 loss 0.0030
eval step 2900 WER 0.0809
epoch 2 step 2950 loss 0.0142
eval step 2950 WER 0.0836
epoch 2 step 3000 loss 0.0017
eval step 3000 WER 0.0836
epoch 2 step 3050 loss 0.0240
eval step 3050 WER 0.0863
epoch 2 step 3100 loss 0.0101
eval step 3100 WER 0.0863
epoch 2 step 3150 loss 0.0006
eval step 3150 WER 0.0863
epoch 2 step 3200 loss 0.0218
eval step 3200 WER 0.0809
epoch 2 step 3250 loss 0.0647
eval step 3250 WER 0.0836
epoch 2 step 3300 loss 0.0105
eval step 3300 WER 0.0728
epoch 2 step 3350 loss 0.0082
eval step 3350 WER 0.0836
epoch 2 step 3400 loss 0.0055
eval step 3400 WER 0.0809
epoch 2 step 3450 loss 1.0139
eval step 3450 WER 0.0836
epoch 2 step 3500 loss 0.0115
eval step 3500 WER 0.0728
epoch 2 step 3550 loss 0.0035
eval step 3550 WER 0.0809
epoch 2 step 3600 loss 0.0108
eval step 3600 WER 0.0782
epoch 2 step 3650 loss 0.0264
eval step 3650 WER 0.0782
epoch 2 step 3700 loss 0.0022
eval step 3700 WER 0.0728
epoch 2 step 3750 loss 0.0517
eval step 3750 WER 0.0782
epoch 2 step 3800 loss 0.0007
eval step 3800 WER 0.0809
Validation WER: 0.0763
```

# Решение

Распаковал датасеты в директории `data/train` и `data/dev`.

## Обучение модели с Angular Margin Loss

### Параметры обучения

- Angular margin: 0.4
- Angular scale: 30.0
- Learning rate: 1e-3
- Batch size: 32
- Epochs: 100
- Validation frequency: 5

### Результаты обучения

Остановил обучение примерно на 50 эпохе, когда в тензорборде увидел что точность получилась больше 0.99, а на валидации EER был меньше 4.5%.
![Results](./training_comparison.png)



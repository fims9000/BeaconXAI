# Локально-чувствительный субстрат: отрицательный результат (20–21 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`.
Артефакты: `artifacts/local_substrate_2026_12_20/`
([summary.md](../../artifacts/local_substrate_2026_12_20/summary.md),
[report.json](../../artifacts/local_substrate_2026_12_20/report.json)).

## Что проверяли

Модели-субстраты, которые должны быть одновременно точными и локально
чувствительными к замене интервала:
- локальные посегментные признаки (bin summaries + FFT) + ExtraTrees/LogReg/MLP;
- смесь глобальных current12 + локальных признаков;
- MiniRocket/MultiRocket + линейный классификатор.

5 seeds, 60 карточек/блок (`mixed_b25`, `selection="working"`,
`candidate_selection="length_balanced"`), Computers (T=720), RefrigerationDevices
(T=720), ScreenType (1-seed screen); сравнение с current12 ET и flat
LogReg/MLP.

## Результат: комбинированное улучшение не получено

- **Computers:** current12 ET val acc 0.771, но L3+/L4+/L5+ 15/13/2;
  flat logreg acc 0.461, но 32/31/11; `et_local_k12_f4` дал accuracy 0.688,
  L3+ 15/L4+ 13/L5+ 5, W1 0.591@36.7%, seeded top25 7/15 (лучше ET по
  selective/L5+, но сырая valid-ность ниже flat); `et_mix_k4_f4` повторил
  accuracy 0.771, но обвалил validity до 5/4/1; MultiRocket/MiniRocket имели
  высокую accuracy, но на 1-seed BEACON issued 4–8/12 и почти 0 L4+.
- **Refrigeration:** ET 0.703/5/2/0; `et_mix_k4_f4` 0.694/6/5/2 (чуть лучше
  ET, но далеко ниже flat logreg 19/19/3 и MLP 15/15/8); локальные
  logreg/MLP подняли accuracy до 0.565–0.619, но потеряли L4+/L5+.
- **ScreenType (1 seed):** тот же trade-off.
- **Cross-fit selective** нигде не приблизился к 80% @ 25% (лучший
  `et_local_k12_f4` Computers 9/15 LOSO, 8/15 WG).

## Вывод

Ни один локальный/Rocket-субстрат не улучшил одновременно accuracy и
verified-card validity/selectivity против обоих baseline-семейств. Это
trade-off, а не решение; clean TEST протокол из этой линии не замораживался.

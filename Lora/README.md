# Timestral (zero-shot + LoRA) op CMAPSS

Los experiment, apart van het dashboard. Timestral voorspelt geen RUL. Het voorspelt hoe een
**health index** (HI) zich in de toekomst gedraagt. De RUL is het aantal cycli tot de voorspelde lijn
de **faalgrens** raakt.

```
sensoren --(lineaire regressie)--> health index (1 = nieuw, ~0 = falen)
health index tot cyclus t --(Timestral)--> 10% / 50% / 90% lijn, 400 cycli vooruit
eerste cyclus waarin de lijn onder de faalgrens zakt = RUL (laag / midden / hoog)
```

## Installatie (eigen venv)

```powershell
cd Lora
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

De data komt uit `../data/raw` (zie `pdmdata.toml`), dezelfde map als die van het dashboard.

## Stappen

| Stap | Commando | Wat het doet |
|---|---|---|
| 1 | `python data_prep.py --subset FD001 --plot` | Health index + faalgrens, met een plot van motor 1 |
| 2 | `python zero_shot.py --subset FD001 --size 5M` | Timestral zonder training |
| 3 | `python finetune.py --subset FD001 --size 5M` | LoRA via TabTune, daarna dezelfde voorspelling |
| 4 | `python evaluate.py --subset FD001` | RMSE/MAE per RUL-bucket tegenover de baseline |

**Online stroom:** voeg bij stap 2 of 3 `--stream 10` toe. Dan wordt elke testmotor om de 10 cycli
afgekapt en volgt er telkens een nieuwe RUL-voorspelling. Evalueer die met `python evaluate.py --stream`.

Alle uitvoer komt in `outputs/` (staat in `.gitignore`).

## Uitvoerkolommen

- `rul_true`: de echte RUL
- `rul_mid`: RUL volgens de 50%-lijn (de voorspelling)
- `rul_low` / `rul_high`: RUL volgens de 10%- en 90%-lijn (de onzekerheidsband)
- `dekking_10_90` (evaluatie): het aandeel motoren waarbij de echte RUL binnen de band valt

## Aandachtspunten

- **Vroege cycli:** de health index is aan het begin nog vlak. Raakt de lijn de faalgrens niet
  binnen 400 cycli, dan wordt de RUL 400. Dat geeft grote fouten bij een hoge RUL.
- **Faalgrens:** de faalgrens is een gemiddelde, en de spreiding staat in `outputs/<subset>_threshold.json`.
  De health index is een lineaire regressie op `1 - cyclus/max`, met R² ≈ 0,65.
- **Percentiellijn ≠ percentiel van de faaltijd:** dat is een benadering, benoem dat in het verslag.
- **Geen online leerder:** Timestral leert niet per waarneming bij zoals river LR of AMF. Het model
  blijft vast. Alleen de context groeit.
- **LoRA:** TabTune kiest zelf de lagen (`wQKV`, `wO`, `mlp.w12`, `mlp.w3`). Fine-tuning gebruikt
  univariate vensters zonder covariaten.
- **Licentie:** de code is Apache 2.0 en de gewichten vallen onder een "Modified MIT"-licentie (Hugging Face).

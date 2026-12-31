# ROADMAP — FineTuneGallery

Rating galerie + LoRA fine-tune pipeline pro Image Studio (Go + Svelte na NAS, tagger a hodnotitelé na SPARKu)

Rozdíl mezi plánem a skutečným stavem k **31. 12. 2026**, ověřeno proti hlavní větvi repa. Co z repa ověřit nejde, je označené „neověřeno“.

## Stav

- Stav: aktivní
- Poslední commit 2026-12-29

## Zbývá

- [ ] UC25 kalibrace teploty: kód je hotový a zmergovaný (#9: WORKER_TOKEN, `push.py`, `head.py`, `conformal.py`, `run_train.sh`); provozní kroky nejsou doložené: import skóre, labelování ~600 obrázků Olinem, trénink hlavy, `push.py --bands` (`Prompts/01-PLAN-uc25-spark-kalibrace.md`; neověřeno).
- [ ] K potvrzení z plánu: hlava online až s vlastní kalibrací (bod 6); smazání kopie galerie na SPARKu jen na pokyn Olina (bod 4).
- [ ] README: postup kalibrace a čísla; report do sandbox repa (kritérium „Hotovo, když“ plánu UC25).
- [ ] Nezapsané mimo rozsah plánu: VLM hodnotitel teploty, prompt lint, online hlava v taggeru.

## Údržba

Po milníku odškrtni hotové, doplň nové a oprav datum. Podrobnosti patří do plánů, tady je jen výtah.

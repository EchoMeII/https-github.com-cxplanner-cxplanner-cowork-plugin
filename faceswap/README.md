# Face swap (bilde og video)

Bytter ansiktet i et bilde eller en video mot et nytt ansiktsbilde.

- Inn: bilde eller video (målet) + ett bilde med det nye ansiktet (kilden)
- Ut: bilde (samme format som inn) eller video (.mp4, lyden beholdes via ffmpeg)

## Oppsett

```bash
cd faceswap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Installer også `ffmpeg` (for lyd i video).

Modell: last ned `inswapper_128.onnx` (insightface-modellen) og legg den i `faceswap/models/`.
Detektoren `buffalo_l` lastes ned automatisk av insightface første gang.

## Bruk

```bash
# Bilde
python faceswap.py --source nytt_ansikt.jpg --target bilde.jpg --output ut.jpg

# Video
python faceswap.py --source nytt_ansikt.jpg --target film.mp4 --output ut.mp4

# Bare det største ansiktet, med GPU
python faceswap.py --source nytt_ansikt.jpg --target film.mp4 --output ut.mp4 --only-largest --gpu
```

Tips til kildebildet: tydelig ansikt forfra, god belysning, ett ansikt i bildet.

## Bruk og ansvar

- Bruk kun med samtykke fra personene som vises i målmaterialet og i kildebildet.
- Ikke lag villedende eller skadelige fremstillinger av andre mennesker.
- Modellen `inswapper_128` har en ikke-kommersiell lisens; sjekk lisensen før bruk i produkter.

## Begrensninger

- Ett ansikt i kilden brukes (det største). Video behandles frame for frame, så lang video tar tid.
- Kraftig vinkling, sløring eller tildekking gir svakere resultat.

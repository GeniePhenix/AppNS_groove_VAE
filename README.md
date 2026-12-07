# AppNS_groove_VAE

## Arborescence

```text
beta-vae-groove/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── build_dataset.py <-     # Préparation et quantification 2/4 mesures en doubles croches
│   ├── model.py              # Architecture du β-VAE (encodeur, reparameterization, décodeur)
│   ├── train.py              # Boucle d'entraînement, logs pertes BCE & KL, checkpoints
│   ├── evaluate.py           # Métriques (unicité, distance aux motifs train, diversité, masquage)
│   └── synth_wav.py          # Synthèse audio WAV simple pour l'écoute qualitative
└── notebooks/
    ├── 01_preprocessing.ipynb
    ├── 02_beta_vae_experiments.ipynb
    └── 03_latent_space_and_eval.ipynb

from pathlib import Path
import numpy as np
import pandas as pd
import pretty_midi

# Mapping vers 8 voix de batterie (à ajuster selon vos 6 à 9 catégories)
PITCH_TO_VOICE = {
    36: 0,  # Kick
    38: 1, 40: 1, 37: 1,  # Snare / Rimshot / Sidestick
    42: 2, 44: 2, 22: 2,  # Closed Hi-Hat / Pedal HH
    46: 3, 26: 3,  # Open Hi-Hat
    45: 4, 43: 4,  # Low / High Floor Tom
    47: 5, 48: 5,  # Low-Mid / Hi-Mid Tom
    50: 6,  # High Tom
    49: 7, 57: 7, 51: 7, 53: 7, 59: 7, 52: 7, 55: 7,  # Crash / Ride / China / Splash
}
NUM_VOICES = 8


def midi_to_16th_grid(midi_path: Path, binary: bool = True) -> np.ndarray:
  """Convertit un fichier MIDI en grille (NUM_VOICES, num_steps) à la double croche."""
  pm = pretty_midi.PrettyMIDI(str(midi_path))
  ticks_per_beat = pm.resolution  # 1 beat = 1 noire en 4/4 = 4 doubles croches

  # Lecture des évènements midi
  events = []
  for inst in pm.instruments:
    if not inst.is_drum:
      continue       # on ne traite que la batterie

    for note in inst.notes:
      voice = PITCH_TO_VOICE.get(note.pitch) # get si note.pitch pas dans les keys
      if voice is None:
        continue     # on ne traite que les voix reconnues par PITCH_TO_VOICE

      tick = pm.time_to_tick(note.start)
      beat = tick / ticks_per_beat
      step = int(np.round(beat * 4.0))
      if step < 0:
        continue     # erreur d'alignement ou d'arrondi

      # On pourra explorer des cas plus complexe où la valeur d'une note n'est pas booléenne
      val = 1.0 if binary else (note.velocity / 127.0)
      events.append((step, voice, val))

  if not events:
    return np.zeros((NUM_VOICES, 0), dtype=np.float32)

  # Construction de la grille
  max_step = max(s for s, _, _ in events) + 1
  grid = np.zeros((NUM_VOICES, max_step), dtype=np.float32) # grille vide de bonne taille
  for step, voice, val in events:
    if val > grid[voice, step]:
      grid[voice, step] = val
  return grid


def slice_bars(
    grid: np.ndarray, bars: int = 2, stride_bars: int = 2
) -> np.ndarray:
  """Découpe une grille de doubles croches en fenêtres de `bars` mesures (16 pas/mesure)."""
  win_len = bars * 16           # nbre de steps dans la fenêtre
  stride = stride_bars * 16     # nbre de steps dont on se décale pour la prochaine fenêtre
  n_steps = grid.shape[1]       # nbre de steps totaux dans la grille
  windows = []

  # Pour chaque départ de fenêtre dans la grille
  for start in range(0, n_steps - win_len + 1, stride):
    w = grid[:, start : start + win_len]    # fenêtre
    if w.sum() > 0:  # exclut les fenêtres vides
      windows.append(w)
  if not windows:
    return np.empty((0, NUM_VOICES, win_len), dtype=np.float32)
  return np.stack(windows, axis=0) # tenseur


def build_split_dataset(
    groove_root: Path,
    out_dir: Path,
    bars: int = 2,
    stride_bars: int = 2,
    binary: bool = True,
) -> None:
  df = pd.read_csv(groove_root / "info.csv")
  # On récupère les données qui nous conviennent
  df = df[(df["time_signature"] == "4-4") & (df["beat_type"] == "beat")].copy()

  out_dir.mkdir(parents=True, exist_ok=True)

  for split_name in ["train", "validation", "test"]:
    # sous-dataset en fonction du split
    sub = df[df["split"] == split_name]
    all_windows = []
    meta_rows = []

    for _, row in sub.iterrows():
      # chemin d'accès du fichier midi
      midi_path = groove_root / row["midi_filename"]
      if not midi_path.exists():
        continue

      # converti le fichier midi en grille binaire
      grid = midi_to_16th_grid(midi_path, binary=binary)
      if grid is None:
        continue
      # crée les fenêtres au même format
      wins = slice_bars(grid, bars=bars, stride_bars=stride_bars)
      if len(wins) > 0:
        all_windows.append(wins)
        for w_idx in range(len(wins)):
          # métadonnées pour chaque fenêtre
          meta_rows.append({
              "midi_filename": row["midi_filename"],
              "drummer": row["drummer"],
              "style": row["style"],
              "bpm": row["bpm"],
              "window_idx": w_idx,
          })

    # tenseur d'entrée (data)
    X = (
        np.concatenate(all_windows, axis=0)
        if all_windows
        else np.empty((0, NUM_VOICES, bars * 16), dtype=np.float32)
    )
    np.savez_compressed(
        out_dir / f"{split_name}_{bars}bar_16th.npz", X=X
    )  # shape: (N, K, 16*bars)
    pd.DataFrame(meta_rows).to_csv(
        out_dir / f"{split_name}_{bars}bar_16th_meta.csv", index=False
    )
    print(f"{split_name}: X.shape = {X.shape}")


if __name__ == "__main__":
  prepare_groove(
      groove_root=Path("data/raw/groove"),
      out_dir=Path("data/processed"),
      bars=2,  # passer à 4 pour 4 mesures (64 pas)
      stride_bars=2,  # passer à 1 pour du chevauchement d'une mesure
      binary=True,
  )

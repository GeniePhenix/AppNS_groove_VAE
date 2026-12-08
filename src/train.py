from typing import Optional, Tuple, Union, Dict, List
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import beta_vae_loss

def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    beta: float = 1.0,
    loss_type: str = "bce",
    learning_rate: float = 0.002,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float, float]:
    """Execute une epoque d'entrainement."""
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    else:
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

    model.train()
    train_loss = 0.0
    reconstruction_loss_epoch = 0.0
    kl_loss_epoch = 0.0

    for batch in train_loader:
        grooves = batch[0]
        grooves = grooves.to(device)
        optimizer.zero_grad()
        reconstructed, mu, logvar = model(grooves)
        recon_loss, kl_loss, loss = beta_vae_loss(
            reconstructed, grooves, mu, logvar, beta, loss_type
        )
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        reconstruction_loss_epoch += recon_loss.item()
        kl_loss_epoch += kl_loss.item()

    return train_loss, reconstruction_loss_epoch, kl_loss_epoch


def val_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    beta: float = 1.0,
    loss_type: str = "bce",
) -> float:
    """Execute une epoque de validation et retourne val_loss."""
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            grooves = batch[0]
            grooves = grooves.to(device)
            reconstructed, mu, logvar = model(grooves)
            recon_loss, kl_loss, loss = beta_vae_loss(
                reconstructed, grooves, mu, logvar, beta, loss_type
            )
            val_loss += loss.item()
    return val_loss


def fit_beta_vae(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 30,
    learning_rate = 0.002,
    beta: float = 1.0,
    loss_type: str = "bce",
    checkpoint_path: Optional[Union[str, Path]] = None,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """Entraîne le β-VAE via train_epoch et val_epoch et retourne l'historique des pertes."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    reconstruction_losses = []
    kl_losses = []
    val_losses = []

    best_val_loss = float("inf")

    for epoch_idx in range(start_epoch, epochs):
        train_loss, reconstruction_loss_epoch, kl_loss_epoch = train_epoch(
            model=model,
            train_loader=train_loader,
            device=device,
            beta=beta,
            loss_type=loss_type,
            learning_rate=learning_rate,
            optimizer=optimizer,
        )

        train_losses.append(train_loss)
        reconstruction_losses.append(reconstruction_loss_epoch)
        kl_losses.append(kl_loss_epoch)

        log_msg = (
            f"Epoch {epoch_idx + 1:02d}/{epochs:02d} | lr={learning_rate:.2e} | "
            f"train_loss={train_loss:.4f} | "
            f"reconstruction_loss_epoch={reconstruction_loss_epoch:.4f} | "
            f"kl_loss_epoch={kl_loss_epoch:.4f}"
        )

        if val_loader is not None:
            val_loss = val_epoch(
                model=model,
                val_loader=val_loader,
                device=device,
                beta=beta,
                loss_type=loss_type,
            )
        val_losses.append(val_loss)
        log_msg += f" | val_loss={val_loss:.4f}"

        if checkpoint_path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_file = Path(checkpoint_path)
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_file)

        if verbose:
            print(log_msg)

    return {
        "train_losses": train_losses,
        "reconstruction_losses": reconstruction_losses,
        "kl_losses": kl_losses,
        "val_losses": val_losses,
    }
import torch
import torch.nn as nn
import torch.nn.functional as F

# Define the Encoder class
class GrooveEncoder(nn.Module):
    def __init__(self, num_voices: int = 8, seq_len: int = 32, latent_dim: int = 16):
        super().__init__()
        self.conv1 = nn.Conv1d(num_voices, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        # Pour seq_len=32 avec 3 stride=2 : 32 -> 16 -> 8 -> 4
        conv_out_len = seq_len // 8
        flat_dim = 128 * conv_out_len

        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)  # modifiable (Cholesky)

    def forward(self, x: torch.Tensor):
        # x attendu : (batch, 8, 32)
        x = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.1)
        x = F.leaky_relu(self.bn2(self.conv2(x)), negative_slope=0.1)
        x = F.leaky_relu(self.bn3(self.conv3(x)), negative_slope=0.1)

        h = x.flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        # Reparameterization trick to sample z
        std = torch.exp(0.5 * logvar)
        u = torch.randn_like(std)
        z = mu + u * std

        return mu, logvar, z

class GrooveDecoder(nn.Module):
    def __init__(self, num_voices: int = 8, seq_len: int = 32, latent_dim: int = 16):
        super().__init__()
        self.init_len = seq_len // 8  # 4 pour seq_len=32
        flat_dim = 128 * self.init_len  # 512 pour seq_len=32

        self.fc = nn.Linear(latent_dim, flat_dim)
        self.bn_fc = nn.BatchNorm1d(flat_dim)

        # 4 -> 8 -> 16 -> 32
        self.convT1 = nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.convT2 = nn.ConvTranspose1d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.convT3 = nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn3 = nn.BatchNorm1d(32)
        # Projection finale vers le nombre de voix (32 -> 32)
        self.conv_out = nn.Conv1d(32, num_voices, kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z attendu : (batch, latent_dim)
        h = F.leaky_relu(self.bn_fc(self.fc(z)), negative_slope=0.1)
        x = h.view(z.size(0), 128, self.init_len)  # (batch, 128, 4)

        x = F.leaky_relu(self.bn1(self.convT1(x)), negative_slope=0.1)  # (batch, 64, 8)
        x = F.leaky_relu(self.bn2(self.convT2(x)), negative_slope=0.1)  # (batch, 32, 16)
        x = F.leaky_relu(self.bn3(self.convT3(x)), negative_slope=0.1)  # (batch, 32, 32)

        recon = torch.sigmoid(self.conv_out(x))  # (batch, 8, 32)
        return recon

# Define the VAE class
class GrooveVAE(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x):
        # Encode the input
        # Get mean, log variance, and sample z
        mu, logvar, z = self.encoder(x)
        # Decode the sampled z
        reconstructed = self.decoder(z)
        return reconstructed, mu, logvar

def beta_vae_loss(reconstructed, original, mu, logvar, beta, loss_type="bce"):
    # Compute the reconstruction loss
    # loss_type = "bce" or "mse" accepted
    if loss_type == "bce":
      reconstruction_loss = F.binary_cross_entropy(reconstructed, original, reduction='mean')
    elif loss_type == "mse":
      reconstruction_loss = F.mse_loss(reconstructed, original, reduction='mean')
    else:
      raise ValueError(f"loss_type inconnu : {loss_type}")
    # loss moyennée (et pas sommée) pour uniformiser les résultats si on chanque le batch_size ou la longueur de séquence.

    # Compute the KL divergence loss 
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    total_loss = reconstruction_loss + beta * kl_divergence

    # Total loss
    return reconstruction_loss, kl_divergence, total_loss
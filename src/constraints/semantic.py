import torch


class SemanticConstraints:
    """
    Semantic perturbation constraints for the shared43-v2 representation.

    Feature groups
    --------------
    Immutable:
        is_tcp, is_udp, is_icmp

    Non-negative continuous:
        duration, packet/byte counts, rates, packet sizes, IAT statistics

    Bounded ratios/asymmetries:
        directional ratios and normalized asymmetry features

    Notes
    -----
    The model operates on standardized features. Therefore, epsilon supplied
    to project() is interpreted in the model/input space.

    Discrete protocol indicators are kept unchanged during perturbation.
    """

    IMMUTABLE = {
        "is_tcp",
        "is_udp",
        "is_icmp",
    }

    NONNEGATIVE = {
        "duration",
        "fwd_packets",
        "bwd_packets",
        "total_packets",
        "fwd_bytes",
        "bwd_bytes",
        "total_bytes",
        "bytes_per_packet",
        "fwd_bytes_per_packet",
        "bwd_bytes_per_packet",
        "packet_rate",
        "byte_rate",
        "fwd_packet_rate",
        "bwd_packet_rate",
        "fwd_mean_packet_size",
        "bwd_mean_packet_size",
        "packet_size_min_proxy",
        "packet_size_max_proxy",
        "packet_size_mean",
        "packet_size_std_proxy",
        "fwd_iat_mean",
        "bwd_iat_mean",
        "fwd_iat_std",
        "bwd_iat_std",
        "fwd_iat_max",
        "bwd_iat_max",
        "fwd_iat_min",
        "bwd_iat_min",
    }

    BOUNDED_01 = {
        "fwd_packet_ratio",
        "bwd_packet_ratio",
        "fwd_byte_ratio",
        "bwd_byte_ratio",
    }

    BOUNDED_ASYMMETRY = {
        "packet_count_asymmetry",
        "byte_count_asymmetry",
        "packet_size_asymmetry",
        "iat_mean_asymmetry",
        "iat_std_asymmetry",
        "iat_max_asymmetry",
        "iat_min_asymmetry",
        "packet_rate_asymmetry",
    }

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)

        unknown = (
            set(self.feature_names)
            - self.IMMUTABLE
            - self.NONNEGATIVE
            - self.BOUNDED_01
            - self.BOUNDED_ASYMMETRY
        )

        if unknown:
            raise ValueError(
                "Unknown shared43-v2 feature(s): "
                f"{sorted(unknown)}"
            )

    def mask(self, device):
        """
        Return a perturbation mask.

        0 = feature is immutable
        1 = feature may be perturbed
        """
        mask = torch.ones(
            len(self.feature_names),
            device=device,
            dtype=torch.float32,
        )

        for i, name in enumerate(self.feature_names):
            if name in self.IMMUTABLE:
                mask[i] = 0.0

        return mask

    def project(self, x, x_original, epsilon):
        """
        Project an adversarial example into the semantic perturbation set.

        The projection:
          1. preserves immutable protocol indicators;
          2. enforces an L-infinity perturbation bound;
          3. preserves [0,1] directional ratios;
          4. preserves valid normalized asymmetry range [-1,1].

        Parameters
        ----------
        x:
            Candidate adversarial tensor.

        x_original:
            Original input tensor.

        epsilon:
            L-infinity perturbation radius in model/input space.
        """

        if x.shape != x_original.shape:
            raise ValueError(
                "x and x_original must have identical shapes."
            )

        if epsilon < 0:
            raise ValueError(
                "epsilon must be non-negative."
            )

        mask = self.mask(x.device)

        delta = x - x_original

        # Immutable semantic variables cannot change.
        delta = delta * mask

        # Global L-infinity perturbation constraint.
        delta = torch.clamp(
            delta,
            min=-epsilon,
            max=epsilon,
        )

        x_adv = x_original + delta

        # Apply semantic bounds in the feature/input space.
        for i, name in enumerate(self.feature_names):

            if name in self.BOUNDED_01:
                x_adv[..., i] = torch.clamp(
                    x_adv[..., i],
                    min=0.0,
                    max=1.0,
                )

            elif name in self.BOUNDED_ASYMMETRY:
                x_adv[..., i] = torch.clamp(
                    x_adv[..., i],
                    min=-1.0,
                    max=1.0,
                )

            elif name in self.IMMUTABLE:
                x_adv[..., i] = x_original[..., i]

        return x_adv

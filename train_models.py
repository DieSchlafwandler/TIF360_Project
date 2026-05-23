import argparse
from pathlib import Path

import torch

from data_pipeline import create_dataloaders
from model import ConvAutoencoder, DenoisingUNet
from train_eval import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CAE and U-Net denoising models and save final checkpoints."
    )
    parser.add_argument("--data-dir", default=Path("Data"), type=Path)
    parser.add_argument("--output-dir", default=Path("checkpoints"), type=Path)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--learning-rate", default=0.001, type=float)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    train_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    models = {
        "cae": ConvAutoencoder(),
        "unet": DenoisingUNet(),
    }

    for model_key, model in models.items():
        print(f"\nTraining {model_key.upper()} on {device}...")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            epochs=args.epochs,
            device=device,
            learning_rate=args.learning_rate,
        )

        checkpoint_path = args.output_dir / f"{model_key}.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "history": history,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "train_ratio": args.train_ratio,
                "seed": args.seed,
            },
            checkpoint_path,
        )
        print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()

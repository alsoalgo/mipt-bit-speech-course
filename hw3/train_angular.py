from pathlib import Path
from speaker_recognition import ModuleParams, ModelParams, main
import torch

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

if __name__ == "__main__":
    device = get_device()
    
    params = ModuleParams(
        dataset_dir=Path("./data/train"),
        use_cache=True,
        checkpoints_dir=Path("./checkpoints/angular_m0.4_s30"),
        model_params=ModelParams(),
        device=device,
        num_workers=4,
        n_epochs=100,
        batch_size=32,
        learning_rate=1e-3,
        log_dir=Path("./logs/angular_m0.4_s30"),
        loss_function="angular_margin",
        angular_margin=0.4,  
        angular_scale=30.0,  
        validation_dir=Path("./data/dev"),
        validation_frequency=5,
    )
    
    print(f"Training on device: {params.device}")
    print(f"Epochs: {params.n_epochs}")
    print(f"Batch size: {params.batch_size}")
    print(f"Learning rate: {params.learning_rate}")
    print(f"Loss function: {params.loss_function}")
    print(f"Angular margin: {params.angular_margin}")
    print(f"Angular scale: {params.angular_scale}")
    
    main(params)


import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator


def load_tensorboard_data(log_dir: Path) -> Dict[str, List]:
    ea = event_accumulator.EventAccumulator(str(log_dir))
    ea.Reload()
    data = {}
    for tag in ea.Tags()['scalars']:
        events = ea.Scalars(tag)
        data[tag] = {
            'steps': [e.step for e in events],
            'values': [e.value for e in events]
        }
    
    return data


def plot_training_curves(baseline_data: Dict, angular_data: Dict, save_dir: Path):
    save_dir.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    if 'Loss/Epoch' in baseline_data and 'Loss/Epoch' in angular_data:
        axes[0].plot(
            baseline_data['Loss/Epoch']['steps'],
            baseline_data['Loss/Epoch']['values'],
            label='Cross Entropy',
            linewidth=2
        )
        axes[0].plot(
            angular_data['Loss/Epoch']['steps'],
            angular_data['Loss/Epoch']['values'],
            label='Angular Margin',
            linewidth=2
        )
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    if 'Accuracy/Epoch' in baseline_data and 'Accuracy/Epoch' in angular_data:
        axes[1].plot(
            baseline_data['Accuracy/Epoch']['steps'],
            baseline_data['Accuracy/Epoch']['values'],
            label='Cross Entropy',
            linewidth=2
        )
        axes[1].plot(
            angular_data['Accuracy/Epoch']['steps'],
            angular_data['Accuracy/Epoch']['values'],
            label='Angular Margin',
            linewidth=2
        )
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0.99, color='r', linestyle='--', alpha=0.5, label='Target 0.99')
    
    if 'Validation/EER' in baseline_data and 'Validation/EER' in angular_data:
        axes[2].plot(
            baseline_data['Validation/EER']['steps'],
            baseline_data['Validation/EER']['values'],
            label='Cross Entropy',
            linewidth=2
        )
        axes[2].plot(
            angular_data['Validation/EER']['steps'],
            angular_data['Validation/EER']['values'],
            label='Angular Margin',
            linewidth=2
        )
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('EER (%)')
        axes[2].set_title('Validation EER')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        axes[2].axhline(y=4.5, color='r', linestyle='--', alpha=0.5, label='Target 4.5%')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'training_comparison.png', dpi=300, bbox_inches='tight') 
    plt.close()


if __name__ == "__main__":
    baseline_log_dir = Path("./logs/baseline")
    angular_log_dir = Path("./logs/angular_m0.4_s30")
    output_dir = Path("./results")
    
    baseline_data = load_tensorboard_data(baseline_log_dir)
    angular_data = load_tensorboard_data(angular_log_dir)
    plot_training_curves(baseline_data, angular_data, output_dir)
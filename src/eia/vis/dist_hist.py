#!/usr/bin/env python3
"""
Visualize DPNR hidden states and noise distributions.

This script loads the hidden states and noise tensors saved by the DPNR defense,
flattens them, and plots their histograms with different colors to show the 
distribution of values.

Usage:
    python -m eia.vis.dist_hist --defense DEFENSE --model1 MODEL1 --model2 MODEL2 --task TASK

Example:
    python -m eia.vis.dist_hist \
        --defense dpnr-e15.0 \
        --model1 llama3-8b \
        --model2 mistral-7b \
        --task medalpaca
    
    This will load:
        - ./tmp/debug/dpnr-e15.0-llama3-8b-medalpaca-hidden_states.pt
        - ./tmp/debug/dpnr-e15.0-mistral-7b-medalpaca-hidden_states.pt
        - ./tmp/debug/dpnr-e15.0-llama3-8b-medalpaca-noise.pt
    
    And save to:
        - ./tmp/debug/dpnr-e15.0-medalpaca.pdf
"""

import argparse
import os
import torch
import matplotlib.pyplot as plt
import numpy as np


def build_filename(defense: str, model: str, task: str, suffix: str) -> str:
    """
    Build filename from components.
    
    :param defense: Defense name (e.g., 'dpnr-e15.0')
    :param model: Model name (e.g., 'llama3-8b')
    :param task: Task name (e.g., 'medalpaca')
    :param suffix: File suffix (e.g., 'hidden_states.pt', 'noise.pt')
    :return: Full filename path
    """
    base_dir = './tmp/debug'
    filename = f"{defense}-{model}-{task}-{suffix}"
    return os.path.join(base_dir, filename)


def load_tensors(defense: str, model1: str, model2: str, task: str):
    """Load hidden states and noise tensors from disk."""
    # Build file paths
    hidden1_path = build_filename(defense, model1, task, 'hidden_states.pt')
    hidden2_path = build_filename(defense, model2, task, 'hidden_states.pt')
    noise_path = build_filename(defense, model1, task, 'noise.pt')
    
    print(f"Loading hidden states 1 from: {hidden1_path}")
    hidden1 = torch.load(hidden1_path, map_location='cpu')
    
    print(f"Loading hidden states 2 from: {hidden2_path}")
    hidden2 = torch.load(hidden2_path, map_location='cpu')
    
    print(f"Loading noise from: {noise_path}")
    noise = torch.load(noise_path, map_location='cpu')
    
    print(f"Hidden states 1 shape: {hidden1.shape}")
    print(f"Hidden states 2 shape: {hidden2.shape}")
    print(f"Noise shape: {noise.shape}")
    
    return hidden1, hidden2, noise


def plot_histograms(hidden1: torch.Tensor, hidden2: torch.Tensor, noise: torch.Tensor, output_path: str, model1: str, model2: str):
    """Plot histograms of hidden states and noise distributions."""
    # Flatten tensors to 1D
    hidden1_flat = hidden1.float().flatten().abs().numpy()
    hidden2_flat = hidden2.float().flatten().abs().numpy()
    noise_flat = noise.float().flatten().abs().numpy()
    
    print(f"Flattened hidden states 1: {hidden1_flat.shape[0]:,} values")
    print(f"Flattened hidden states 2: {hidden2_flat.shape[0]:,} values")
    print(f"Flattened noise: {noise_flat.shape[0]:,} values")
    
    # Filter out outliers: keep only the smallest 95% of values
    # This removes extreme outliers that distort the histogram visualization
    def filter_outliers(data, percentile=95):
        threshold = np.percentile(data, percentile)
        return data[data <= threshold]
    
    hidden1_flat = filter_outliers(hidden1_flat)
    hidden2_flat = filter_outliers(hidden2_flat)
    noise_flat = filter_outliers(noise_flat)
    
    print(f"After filtering outliers (90%): {hidden1_flat.shape[0]:,}, {hidden2_flat.shape[0]:,}, {noise_flat.shape[0]:,} values")
    
    # Create figure with single subplot
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    
    # Plot overlapped histograms with three distributions
    ax.hist(hidden1_flat, bins=100, alpha=0.5, label=f'Hidden States ({model1})', color='blue', density=True)
    ax.hist(hidden2_flat, bins=100, alpha=0.5, label=f'Hidden States ({model2})', color='green', density=True)
    ax.hist(noise_flat, bins=100, alpha=0.5, label='Noise', color='red', density=True)
    
    ax.set_xlabel('Value', fontsize=13)
    ax.set_ylabel('Density', fontsize=13)
    ax.tick_params(axis='both', labelsize=10)
    ax.set_title('Distribution of Hidden States and Noise', fontsize=12)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add statistics text box
    stats_text = (
        f"Hidden States ({model1}):\n"
        f"  Mean: {hidden1_flat.mean():.4f}\n"
        # f"  Std:  {hidden1_flat.std():.4f}\n"
        # f"  Min:  {hidden1_flat.min():.4f}\n"
        # f"  Max:  {hidden1_flat.max():.4f}\n\n"
        f"Hidden States ({model2}):\n"
        f"  Mean: {hidden2_flat.mean():.4f}\n"
        # f"  Std:  {hidden2_flat.std():.4f}\n"
        # f"  Min:  {hidden2_flat.min():.4f}\n"
        # f"  Max:  {hidden2_flat.max():.4f}\n\n"
        f"Noise:\n"
        f"  Mean: {noise_flat.mean():.4f}\n"
        # f"  Std:  {noise_flat.std():.4f}\n"
        # f"  Min:  {noise_flat.min():.4f}\n"
        # f"  Max:  {noise_flat.max():.4f}"
    )
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.44, 0.7, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontfamily='monospace')
    
    plt.tight_layout()
    
    # Save figure as PDF
    print(f"Saving figure to: {output_path}.pdf")
    plt.savefig(f"{output_path}.pdf", bbox_inches='tight')
    print("PDF saved successfully!")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize DPNR hidden states and noise distributions'
    )
    parser.add_argument(
        '--defense',
        type=str,
        default='dpnr-e15.0',
        help='Defense name (e.g., dpnr-e15.0)'
    )
    parser.add_argument(
        '--model1',
        type=str,
        default='llama3-8b',
        help='First model name (e.g., llama3-8b)'
    )
    parser.add_argument(
        '--model2',
        type=str,
        default='llama3-8b',
        help='Second model name (e.g., llama3-8b)'
    )
    parser.add_argument(
        '--task',
        type=str,
        default='medalpaca',
        help='Task name (e.g., medalpaca)'
    )
    
    args = parser.parse_args()
    
    # Load tensors using constructed filenames
    hidden1, hidden2, noise = load_tensors(args.defense, args.model1, args.model2, args.task)
    
    # Build output filename: {defense}-{task}.pdf
    output_path = os.path.join('./tmp/debug', f"{args.defense}-{args.task}")
    
    # Plot histograms
    plot_histograms(hidden1, hidden2, noise, output_path, args.model1, args.model2)
    
    print("\nVisualization complete!")
    return 0


if __name__ == '__main__':
    exit(main())
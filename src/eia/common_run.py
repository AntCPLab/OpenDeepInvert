import argparse
import math
import os
import logging
import transformers
from accelerate.logging import get_logger

from .utils.manager import get_manager

logger = get_logger(__name__)


def setup_gpus(args):
    """Set CUDA_VISIBLE_DEVICES based on --gpus argument."""
    if getattr(args, 'gpus', None) is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--task",
        type=str,
        default='sst2',
        help="The name of the task to train on.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default='roberta',
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=64,
        help="Batch size (per device) for the dataloader.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=10, 
        help="Total number of training epochs to perform.")
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default='./save/models', 
        help="Where to store the model and checkpoints.")
    parser.add_argument(
        "--seed", 
        type=int, 
        default=0, 
        help="A seed for reproducible training.")
    parser.add_argument(
        "--resume",
        type=int,
        default=-1,
        help="If the training should continue from a checkpoint epoch.",
    )
    parser.add_argument(
        "--gradient_acc",
        type=int,
        default=1,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=128,
        help="Tokenized sequence will be truncated to this length."
    )
    parser.add_argument(
        "--notrain",
        action="store_true",
        help="Don't train. Just a convenience option for some experiments."
    )
    parser.add_argument(
        "--saved_epochs",
        type=int,
        default=1,
        help="How many most recent epochs to save during training."
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU device IDs to use, e.g. '0' or '0,1'. Sets CUDA_VISIBLE_DEVICES."
    )
    parser.add_argument(
        "--eval_task",
        type=str,
        default=None,
        help="Task(s) for evaluation. If None, defaults to --task. "
             "Can be comma-separated for multiple benchmarks (e.g. 'sst2,arc-easy')."
    )
    return parser

def common_basic_log():
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    manager = get_manager()
    logger.info(manager.state, main_process_only=False)

def common_training_log(dataset_size, per_device_batch_size, num_epochs):
    common_basic_log()

    manager = get_manager()
    effective_batch_size = per_device_batch_size * manager.num_processes * manager.gradient_accumulation_steps
    num_micro_steps_per_epoch = math.ceil(dataset_size / per_device_batch_size)
    num_update_steps_per_epoch = math.ceil(dataset_size / effective_batch_size)
    total_opt_steps = num_epochs * num_update_steps_per_epoch

    transformers.utils.logging.set_verbosity_info()
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {dataset_size}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {per_device_batch_size}")
    logger.info(f"  Effective train batch size (w. parallel, distributed & accumulation) = {effective_batch_size}")
    logger.info(f"  Micro steps per epoch = {num_micro_steps_per_epoch}")
    logger.info(f"  Effective optimization steps per epoch = {num_update_steps_per_epoch}")
    logger.info(f"  Total optimization steps = {total_opt_steps}")
"""DSEC 数据集提供者 / DSEC Dataset Provider — 训练/验证/测试数据加载."""
import copy
from pathlib import Path
from typing import Dict, Any

import torch

from data.dsec.sequence import generate_sequence
from data.dsec.subsequence.twostep import TwoStepSubSequence
from data.utils.provider import DatasetProviderBase


class DatasetProvider(DatasetProviderBase):
    def __init__(self,
            dataset_params: Dict[str, Any],
            nbins_context: int,
            nbins_correlation: int = None):
        """
        Args:
            dataset_params:  dataset configuration dictionary
            nbins_context:   number of bins for context (current window)
            nbins_correlation: number of bins for correlation (reference/target windows).
                               Defaults to nbins_context for backward compatibility.
        """
        dataset_path = Path(dataset_params['path'])

        train_path = dataset_path / 'train'
        test_path = dataset_path / 'test'
        assert dataset_path.is_dir(), str(dataset_path)
        assert train_path.is_dir(), str(train_path)
        assert test_path.is_dir(), str(test_path)

        self.nbins_context = nbins_context
        self.nbins_correlation = nbins_correlation if nbins_correlation is not None else nbins_context

        # For the subsequence, use the larger value to ensure sufficient temporal
        # coverage for both context and correlation windows.
        # TODO: refactor BaseSubSequence to accept separate bin counts per window,
        #       enabling asymmetric nbins_context != nbins_correlation.
        num_bins = max(self.nbins_context, self.nbins_correlation)

        subseq_class = TwoStepSubSequence

        base_args = {
            'num_bins': num_bins,
            'load_voxel_grid': dataset_params['load_voxel_grid'],
            'extended_voxel_grid': dataset_params['extended_voxel_grid'],
            'normalize_voxel_grid': dataset_params['normalize_voxel_grid'],
        }
        base_args.update({'merge_grids': True})
        train_args = copy.deepcopy(base_args)
        train_args.update({'data_augm': True})
        test_args = copy.deepcopy(base_args)
        test_args.update({'data_augm': False})

        train_sequences = list()
        for child in train_path.iterdir():
            sequence = generate_sequence(child, subseq_class, train_args)
            if sequence is not None:
                train_sequences.append(sequence)

        self.train_dataset = torch.utils.data.ConcatDataset(train_sequences)

        # Build test sequences (without data augmentation for fair evaluation).
        # NOTE: DSEC test set timestamps have 3 columns (different from train's 2).
        # Skip sequences that fail to load.
        test_sequences = list()
        for child in test_path.iterdir():
            try:
                sequence = generate_sequence(child, subseq_class, test_args)
                if sequence is not None:
                    test_sequences.append(sequence)
            except Exception as e:
                print(f'Warning: skipping test sequence {child.name}: {e}')

        if test_sequences:
            # Split test directory into val (even indices) and test (odd indices)
            # for a deterministic, reproducible train/val/test pipeline.
            val_sequences = test_sequences[0::2]
            test_sequences = test_sequences[1::2] if len(test_sequences) > 1 else test_sequences

            self.val_dataset = torch.utils.data.ConcatDataset(val_sequences)
            self.test_dataset = torch.utils.data.ConcatDataset(test_sequences)
        else:
            self.val_dataset = None
            self.test_dataset = None
            print('Warning: No test sequences found — val/test datasets are empty.')

    def get_train_dataset(self):
        return self.train_dataset

    def get_val_dataset(self):
        return self.val_dataset

    def get_test_dataset(self):
        return self.test_dataset

    def get_nbins_context(self):
        return self.nbins_context

    def get_nbins_correlation(self):
        return self.nbins_correlation

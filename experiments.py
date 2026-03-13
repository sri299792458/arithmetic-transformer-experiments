"""
Streamlined experiments optimized for Slurm job arrays.
Each experiment is a separate function that can be run independently.
"""

import torch
from pathlib import Path
import pandas as pd
import argparse
from typing import Dict, List
import random

import string 
# Import project-specific modules
from config import TrainingConfig
from train import train, train_with_custom_dataset
from evaluate import evaluate_dataset_exact_match
from data_generator import ArithmeticDataset
from tokenizer import CharTokenizer


class SlurmExperimentRunner:
    """Optimized runner for Slurm job arrays"""

    def __init__(self, output_dir: str = './slurm_results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def get_base_config(self) -> TrainingConfig:
        """Get base config with reduced iterations for faster runs"""
        config = TrainingConfig()
        config.max_iters = 3000
        config.lr_decay_iters = 3000
        config.eval_interval = 250
        return config

    # ==================== HELPER METHODS ====================


    def _create_noisy_dataset(self, num_samples: int, max_digits: int, noise_level: float):
        """
        Injects randomly generated nonsensical text by prepending it to existing problems.
        """
        # Use a consistent seed for the base clean data
        clean_dataset = ArithmeticDataset(num_samples, max_digits, 'add', format_type='reverse', seed=42)

        num_noisy = int(num_samples * noise_level)
        if num_noisy == 0:
            return clean_dataset

        # The character set to generate noise from (lowercase letters + space)
        char_list = string.ascii_lowercase + ' '

        data = [clean_dataset[i] for i in range(len(clean_dataset))]
        noise_indices = random.sample(range(num_samples), num_noisy)

        for idx in noise_indices:
            # 1. Decide a random length for the noise string
            noise_length = random.randint(20, 40)

            # 2. Generate a string of random characters
            random_chars = random.choices(char_list, k=noise_length)
            random_noise_string = "".join(random_chars) + " "

            # 3. Prepend the nonsensical string to the math problem
            data[idx] = random_noise_string + data[idx]

        class NoisyDataset:
            def __init__(self, data_list):
                self._data = data_list
            def to_text(self):
                return '\n'.join(self._data)

        return NoisyDataset(data)

    # ==================== EXPERIMENT 1: Sample Efficiency ====================

    def exp_1a_add_sample_efficiency(self) -> Dict:
        """[0,99] addition with 1000, 5000, 10000 samples"""
        # This experiment is SAFE because it uses `create_dataloaders` which has different seeds.
        print("="*80); print("EXPERIMENT 1a: Addition Sample Efficiency on [0,99]"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = 'reverse'
            _, val_acc = train(config, experiment_name=f"1a_add_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ n={n_samples}: accuracy={val_acc:.4f}")
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_1a_results.csv', index=False)
        return results

    def exp_1b_sub_sample_efficiency(self) -> Dict:
        """[0,99] subtraction with 1000, 5000, 10000 samples"""
        print("="*80); print("EXPERIMENT 1b: Subtraction Sample Efficiency on [0,99]"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = 'reverse'
            train_dataset = ArithmeticDataset(n_samples, 2, 'sub', 'reverse', seed=42)
            val_dataset = ArithmeticDataset(1000, 2, 'sub', 'reverse', seed=1337)
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"1b_sub_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ n={n_samples}: accuracy={val_acc:.4f}")
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_1b_results.csv', index=False)
        return results

    def exp_1c_custom_sample_efficiency(self) -> Dict:
        """[0,99] custom operation with 1000, 5000, 10000 samples"""
        print("="*80); print("EXPERIMENT 1c: Custom Operation Sample Efficiency on [0,99]"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = 'reverse'
            train_dataset = ArithmeticDataset(n_samples, 2, 'custom', 'reverse', seed=42)
            val_dataset = ArithmeticDataset(1000, 2, 'custom', 'reverse', seed=1337)
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"1c_custom_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ n={n_samples}: accuracy={val_acc:.4f}")
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_1c_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 2: 3-Digit Operations ====================

    def exp_2a_add_3digit(self) -> Dict:
        """[0,999] addition with 20000 samples"""
        # This experiment is SAFE because it uses `create_dataloaders`.
        print("="*80); print("EXPERIMENT 2a: Addition on [0,999] (3-digit)"); print("="*80)
        config = self.get_base_config()
        config.max_digits = 3
        config.num_train_samples = 20000
        config.data_format = 'reverse'
        _, val_acc = train(config, experiment_name="2a_add_3digit")
        results = {'operation': 'add', 'digits': 3, 'samples': 20000, 'accuracy': val_acc}
        pd.DataFrame([results]).to_csv(self.output_dir / 'exp_2a_results.csv', index=False)
        return results

    def exp_2b_sub_3digit(self) -> Dict:
        """[0,999] subtraction with 20000 samples"""
        print("="*80); print("EXPERIMENT 2b: Subtraction on [0,999] (3-digit)"); print("="*80)
        config = self.get_base_config()
        config.max_digits = 3
        config.num_train_samples = 20000
        config.data_format = 'reverse'
        train_dataset = ArithmeticDataset(20000, 3, 'sub', 'reverse', seed=42)
        val_dataset = ArithmeticDataset(2000, 3, 'sub', 'reverse', seed=1337)
        _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name="2b_sub_3digit")
        results = {'operation': 'sub', 'digits': 3, 'samples': 20000, 'accuracy': val_acc}
        pd.DataFrame([results]).to_csv(self.output_dir / 'exp_2b_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 3: Transfer Learning ====================

    def exp_3_transfer_add_to_sub(self) -> Dict:
        """Fine-tune addition model for subtraction with varying samples"""
        print("="*80); print("EXPERIMENT 3: Addition -> Subtraction Transfer Learning"); print("="*80)
        results = {'method': [], 'sub_samples': [], 'sub_accuracy': []}

        print("\n--- Training addition baseline on [0,99] ---")
        config_add = self.get_base_config()
        config_add.max_digits = 2
        config_add.num_train_samples = 10000
        config_add.data_format = 'reverse'
        add_model, _ = train(config_add, experiment_name="3_add_pretrain")

        for n_sub in [100, 500, 1000, 5000]:
            print(f"\n--- Fine-tuning with {n_sub} subtraction samples ---")
            config_ft = self.get_base_config()
            config_ft.max_digits = 2
            config_ft.num_train_samples = n_sub
            config_ft.learning_rate = 1e-4
            config_ft.data_format = 'reverse'
            config_ft.init_from_model = add_model

            sub_train = ArithmeticDataset(n_sub, 2, 'sub', 'reverse', seed=42)
            sub_val = ArithmeticDataset(500, 2, 'sub', 'reverse', seed=1337)

            _, val_acc = train_with_custom_dataset(config_ft, sub_train, sub_val, experiment_name=f"3_sub_ft_{n_sub}")
            results['method'].append('fine_tune')
            results['sub_samples'].append(n_sub)
            results['sub_accuracy'].append(val_acc)
            print(f"✓ Fine-tune with {n_sub} samples: accuracy={val_acc:.4f}")

        print("\n--- Training subtraction from scratch (baseline) ---")
        config_scratch = self.get_base_config()
        config_scratch.max_digits = 2
        config_scratch.num_train_samples = 1000
        config_scratch.data_format = 'reverse'
        sub_train_scratch = ArithmeticDataset(1000, 2, 'sub', 'reverse', seed=42)
        sub_val_scratch = ArithmeticDataset(500, 2, 'sub', 'reverse', seed=1337)
        _, val_acc_scratch = train_with_custom_dataset(config_scratch, sub_train_scratch, sub_val_scratch, experiment_name="3_sub_scratch")
        results['method'].append('from_scratch')
        results['sub_samples'].append(1000)
        results['sub_accuracy'].append(val_acc_scratch)
        print(f"✓ From scratch with 1000 samples: accuracy={val_acc_scratch:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_3_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 4: Length Generalization ====================

    def exp_4_length_generalization(self) -> Dict:
        """Train on 2-digit, test on 3-digit"""
        print("="*80); print("EXPERIMENT 4: Length Generalization (2-digit -> 3-digit)"); print("="*80)
        results = {'train_digits': [], 'test_digits': [], 'accuracy': []}

        print("\n--- Training on 2-digit addition ---")
        config = self.get_base_config()
        config.max_digits = 2
        config.num_train_samples = 10000
        config.data_format = 'reverse'

        train_dataset = ArithmeticDataset(10000, 2, 'add', 'reverse', seed=42)
        val_dataset = ArithmeticDataset(1000, 2, 'add', 'reverse', seed=1337)
        model, _ = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name="4_train_2digit")
        tokenizer = CharTokenizer.from_data(train_dataset.to_text())

        for test_digits in [2, 3]:
            print(f"\n--- Testing on {test_digits}-digit ---")
            test_dataset = ArithmeticDataset(500, test_digits, 'add', 'reverse', seed=99) # Use a third seed for test set
            test_acc = evaluate_dataset_exact_match(model, test_dataset, tokenizer, config)
            results['train_digits'].append(2)
            results['test_digits'].append(test_digits)
            results['accuracy'].append(test_acc)
            print(f"✓ Test accuracy on {test_digits}-digit: {test_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_4_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 5: Interpolation ====================

    def exp_5_interpolation(self) -> Dict:
        """Train on X% of [0,99] pairs, test on the remaining (1-X)%."""
        print("="*80); print("EXPERIMENT 5: Interpolation with Disjoint Train/Test Sets"); print("="*80)
        results = {'train_percentage': [], 'test_accuracy': []}

        max_digits = 2
        max_val = 10**max_digits
        all_problems = [(a, b, a + b) for a in range(max_val) for b in range(max_val)]
        random.seed(42)
        random.shuffle(all_problems)

        for train_percentage in [0.5, 0.7, 1.]:
            print(f"\n--- Training with {train_percentage*100:.0f}% of all possible data ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.data_format = 'reverse'

            split_index = int(len(all_problems) * train_percentage)
            train_tuples = all_problems[:split_index]
            test_tuples = all_problems[split_index:]

            train_dataset = ArithmeticDataset(0, 2, 'add', 'reverse')
            train_dataset.problems = train_tuples
            val_dataset = ArithmeticDataset(0, 2, 'add', 'reverse')
            val_dataset.problems = test_tuples
            
            print(f"Train size: {len(train_tuples)}, Test size: {len(test_tuples)} (disjoint)")

            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"5_disjoint_{int(train_percentage*100)}")
            results['train_percentage'].append(train_percentage)
            results['test_accuracy'].append(val_acc)
            print(f"✓ Train Percentage {train_percentage*100:.0f}%: test accuracy={val_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_5_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 6: Abacus ====================

    def exp_6a_abacus_baseline(self) -> Dict:
        """Abacus vs Baseline on [0,99], test generalization to 3,4,5 digits"""
        print("="*80); print("EXPERIMENT 6a: Abacus vs Baseline Comparison"); print("="*80)
        from train_abacus import train_with_custom_dataset_abacus, evaluate_abacus_exact_match
        results = {'model': [], 'train_digits': [], 'test_digits': [], 'accuracy': []}

        print("\n--- Training Baseline Transformer ---")
        config_baseline = self.get_base_config()
        config_baseline.max_digits = 2
        config_baseline.num_train_samples = 10000
        config_baseline.data_format = 'reverse'
        baseline_train = ArithmeticDataset(10000, 2, 'add', 'reverse', seed=42)
        baseline_val = ArithmeticDataset(1000, 2, 'add', 'reverse', seed=1337)
        baseline_model, _ = train_with_custom_dataset(config_baseline, baseline_train, baseline_val, experiment_name="6a_baseline")
        baseline_tokenizer = CharTokenizer.from_data(baseline_train.to_text())

        print("\n--- Training Abacus Transformer ---")
        config_abacus = self.get_base_config()
        config_abacus.max_digits = 2
        config_abacus.num_train_samples = 10000
        config_abacus.data_format = 'reverse'
        abacus_train = ArithmeticDataset(10000, 2, 'add', 'reverse', seed=42)
        abacus_val = ArithmeticDataset(1000, 2, 'add', 'reverse', seed=1337)
        abacus_model, _ = train_with_custom_dataset_abacus(config_abacus, abacus_train, abacus_val, experiment_name="6a_abacus")
        if abacus_model is None: return {}
        abacus_tokenizer = CharTokenizer.from_data(abacus_train.to_text())

        for test_digits in [2, 3, 4, 5]:
            print(f"\n--- Testing on {test_digits}-digit ---")
            test_dataset = ArithmeticDataset(500, test_digits, 'add', 'reverse', seed=99)
            
            baseline_acc = evaluate_dataset_exact_match(baseline_model, test_dataset, baseline_tokenizer, config_baseline)
            results['model'].append('baseline'); results['train_digits'].append(2)
            results['test_digits'].append(test_digits); results['accuracy'].append(baseline_acc)
            print(f"  Baseline: {baseline_acc:.4f}")

            test_text = test_dataset.to_text()
            test_ids = abacus_tokenizer.encode(test_text)
            test_tensor = torch.tensor(test_ids, dtype=torch.long)
            abacus_acc = evaluate_abacus_exact_match(abacus_model, test_tensor, abacus_tokenizer, config_abacus, num_problems=500)
            results['model'].append('abacus'); results['train_digits'].append(2)
            results['test_digits'].append(test_digits); results['accuracy'].append(abacus_acc)
            print(f"  Abacus: {abacus_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_6a_results.csv', index=False)
        return results

    def exp_6b_abacus_transfer(self) -> Dict:
        """Abacus: Addition -> Subtraction fine-tuning"""
        print("="*80); print("EXPERIMENT 6b: Abacus Transfer Learning (Add -> Sub)"); print("="*80)
        from train_abacus import train_with_custom_dataset_abacus
        results = {'sub_samples': [], 'sub_accuracy': []}

        print("\n--- Pre-training Abacus on addition ---")
        config_add = self.get_base_config()
        config_add.max_digits = 2; config_add.num_train_samples = 10000; config_add.data_format = 'reverse'
        add_train = ArithmeticDataset(10000, 2, 'add', 'reverse', seed=42)
        add_val = ArithmeticDataset(1000, 2, 'add', 'reverse', seed=1337)
        add_model, _ = train_with_custom_dataset_abacus(config_add, add_train, add_val, experiment_name="6b_abacus_add")

        for n_sub in [100, 500, 1000]:
            print(f"\n--- Fine-tuning with {n_sub} subtraction samples ---")
            config_ft = self.get_base_config()
            config_ft.max_digits = 2; config_ft.num_train_samples = n_sub
            config_ft.learning_rate = 1e-4; config_ft.data_format = 'reverse'
            config_ft.init_from_model = add_model
            
            sub_train = ArithmeticDataset(n_sub, 2, 'sub', 'reverse', seed=42)
            sub_val = ArithmeticDataset(500, 2, 'sub', 'reverse', seed=1337)
            _, val_acc = train_with_custom_dataset_abacus(config_ft, sub_train, sub_val, experiment_name=f"6b_abacus_sub_{n_sub}")
            results['sub_samples'].append(n_sub); results['sub_accuracy'].append(val_acc)
            print(f"✓ Accuracy with {n_sub} samples: {val_acc:.4f}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_6b_results.csv', index=False)
        return results

    # ==================== EXPERIMENT 7: Noise Robustness ====================

    def exp_7_noise_robustness(self) -> Dict:
        """Measures performance degradation when irrelevant text is added to training data."""
        print("="*80); print("EXPERIMENT 7: Noise Robustness"); print("="*80)
        results = {'noise_level': [], 'accuracy': []}
        
        for noise_level in [0.01, 0.25, 0.50]:
            print(f"\n--- Training with {noise_level*100:.0f}% of samples made noisy ---")
            config = self.get_base_config()
            config.num_train_samples = 10000
            config.max_digits = 3
            config.data_format = 'reverse'
            
            train_dataset = self._create_noisy_dataset(config.num_train_samples, config.max_digits, noise_level)
            val_dataset = ArithmeticDataset(1000, config.max_digits, 'add', 'reverse', seed=1337)
            
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"7_noise_{int(noise_level*100)}")
            results['noise_level'].append(noise_level)
            results['accuracy'].append(val_acc)
            print(f"  -> Final accuracy: {val_acc:.4f}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_7_results.csv', index=False)
        return df.to_dict('list')

    # ==================== EXPERIMENT 8: 'Plain' Format Performance ====================

    def exp_8a_add_plain_format(self) -> Dict:
        """[0,99] addition sample efficiency for 'plain' format."""
        print("="*80); print("EXPERIMENT 8a: Addition Sample Efficiency ('Plain' Format)"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        data_format = 'plain'
        
        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training format='{data_format}' with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = data_format
            
            train_dataset = ArithmeticDataset(n_samples, 2, 'add', data_format, seed=42)
            val_dataset = ArithmeticDataset(1000, 2, 'add', data_format, seed=1337)
            
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"8a_add_{data_format}_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ format='{data_format}', n={n_samples}: accuracy={val_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_8a_results.csv', index=False)
        return results

    def exp_8b_sub_plain_format(self) -> Dict:
        """[0,99] subtraction sample efficiency for 'plain' format."""
        print("="*80); print("EXPERIMENT 8b: Subtraction Sample Efficiency ('Plain' Format)"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        data_format = 'plain'

        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training format='{data_format}' with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = data_format
            
            train_dataset = ArithmeticDataset(n_samples, 2, 'sub', data_format, seed=42)
            val_dataset = ArithmeticDataset(1000, 2, 'sub', data_format, seed=1337)
            
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"8b_sub_{data_format}_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ format='{data_format}', n={n_samples}: accuracy={val_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_8b_results.csv', index=False)
        return results

    def exp_8c_custom_plain_format(self) -> Dict:
        """[0,99] custom op sample efficiency for 'plain' format."""
        print("="*80); print("EXPERIMENT 8c: Custom Op Sample Efficiency ('Plain' Format)"); print("="*80)
        results = {'samples': [], 'accuracy': []}
        data_format = 'plain'
        
        for n_samples in [1000, 5000, 10000]:
            print(f"\n--- Training format='{data_format}' with {n_samples} samples ---")
            config = self.get_base_config()
            config.max_digits = 2
            config.num_train_samples = n_samples
            config.data_format = data_format
            
            train_dataset = ArithmeticDataset(n_samples, 2, 'custom', data_format, seed=42)
            val_dataset = ArithmeticDataset(1000, 2, 'custom', data_format, seed=1337)
            
            _, val_acc = train_with_custom_dataset(config, train_dataset, val_dataset, experiment_name=f"8c_custom_{data_format}_n{n_samples}")
            results['samples'].append(n_samples)
            results['accuracy'].append(val_acc)
            print(f"✓ format='{data_format}', n={n_samples}: accuracy={val_acc:.4f}")

        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'exp_8c_results.csv', index=False)
        return results


def main():
    parser = argparse.ArgumentParser(description="Run streamlined experiments for Slurm")
    parser.add_argument(
        '--exp', type=str, required=True,
        choices=['1a', '1b', '1c', '2a', '2b', '3', '4', '5', '6a', '6b', '7', '8a', '8b', '8c'],
        help="Experiment ID to run"
    )
    parser.add_argument('--output_dir', type=str, default='./slurm_results', help="Output directory for results")
    args = parser.parse_args()
    
    runner = SlurmExperimentRunner(output_dir=args.output_dir)
    
    experiments = {
        '1a': runner.exp_1a_add_sample_efficiency,
        '1b': runner.exp_1b_sub_sample_efficiency,
        '1c': runner.exp_1c_custom_sample_efficiency,
        '2a': runner.exp_2a_add_3digit,
        '2b': runner.exp_2b_sub_3digit,
        '3': runner.exp_3_transfer_add_to_sub,
        '4': runner.exp_4_length_generalization,
        '5': runner.exp_5_interpolation,
        '6a': runner.exp_6a_abacus_baseline,
        '6b': runner.exp_6b_abacus_transfer,
        '7': runner.exp_7_noise_robustness,
        '8a': runner.exp_8a_add_plain_format,
        '8b': runner.exp_8b_sub_plain_format,
        '8c': runner.exp_8c_custom_plain_format,
    }
    
    print(f"\n🚀 Running Experiment {args.exp}"); print(f"📁 Output directory: {args.output_dir}\n")
    
    try:
        experiments[args.exp]()
        print(f"\n✅ Experiment {args.exp} completed successfully!")
        print(f"📊 Results saved in directory: {runner.output_dir}")
    except Exception as e:
        print(f"\n❌ Experiment {args.exp} failed with error:\n   {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
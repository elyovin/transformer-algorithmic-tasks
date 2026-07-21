from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.tasks import TASKS
from src.datasets.tokenizer import Tokenizer
from src.evaluation.length_generalization import sweep_lengths
from src.model.transformer import DecoderTransformer

ATTENTION_MODES = ["full", "k_only_identity", "k_only_random"]
K_ONLY_MODES = ["k_only_identity", "k_only_random"]
RETRIEVAL_TOLERANCE = 0.02
TRANSFORMATION_MARGIN = 0.05


def load_task_cfg(task_name: str):
    return OmegaConf.load(ROOT / 'src' / 'configs' / 'task' / f'{task_name}.yaml')


def load_model(checkpoint_path: Path, pe_variant: str, attention_mode: str, device: str):
    tokenizer = Tokenizer()
    model = DecoderTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_layers=4,
        n_heads=2,
        head_dim=64,
        d_ff=512,
        max_len=128,
        pe_variant=pe_variant,
        attention_mode=attention_mode,
        pad_id=tokenizer.pad_id,
    ).to(device)

    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    state = (
        checkpoint['state_dict']
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint
        else checkpoint
    )
    model.load_state_dict(state)
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate the K-only hypothesis suite.')
    parser.add_argument('--saved-dir', default='saved')
    parser.add_argument('--reports-dir', default='reports')
    parser.add_argument('--pe-variant', default='nope')
    parser.add_argument('--n-samples', type=int, default=None)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--tasks', nargs='*', default=list(TASKS.keys()))
    parser.add_argument('--attention-modes', nargs='*', default=ATTENTION_MODES)
    return parser.parse_args()


def summarize_task(task_name: str, summaries: dict[str, dict[str, float]]):
    full_ood = summaries['full']['mean_ood']
    best_k_only_mode = max(K_ONLY_MODES, key=lambda mode: summaries[mode]['mean_ood'])
    best_k_only_ood = summaries[best_k_only_mode]['mean_ood']
    delta = best_k_only_ood - full_ood
    group = summaries['full']['group']

    if group == 'retrieval':
        verdict = 'supports retrieval claim' if best_k_only_ood >= full_ood - RETRIEVAL_TOLERANCE else 'does not support retrieval claim'
    else:
        verdict = 'supports transformation claim' if full_ood >= best_k_only_ood + TRANSFORMATION_MARGIN else 'does not support transformation claim'

    return {
        'task': task_name,
        'group': group,
        'full_ood': full_ood,
        'best_k_only_mode': best_k_only_mode,
        'best_k_only_ood': best_k_only_ood,
        'delta_best_k_only_minus_full': delta,
        'verdict': verdict,
    }


def main():
    args = parse_args()
    saved_dir = ROOT / args.saved_dir
    reports_dir = ROOT / args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    task_summaries = {}
    summary_lines = [
        '# K-only Attention Evaluation Summary',
        '',
        f'PE variant: `{args.pe_variant}`',
        f'Override samples per length: `{args.n_samples}`' if args.n_samples is not None else 'Samples per length: task-config defaults',
        '',
    ]

    tokenizer = Tokenizer()
    for task_name in args.tasks:
        cfg = load_task_cfg(task_name)
        lengths = list(cfg.sweep_lengths)
        train_max_len = int(cfg.train_max_len)
        n_samples = int(args.n_samples or cfg.eval_n_samples)
        task_summaries[task_name] = {}

        summary_lines.append(f'## {task_name}')
        summary_lines.append(f'- group: `{cfg.group}`')
        summary_lines.append(f'- train lengths: `{cfg.train_min_len}..{cfg.train_max_len}`')
        summary_lines.append(f'- eval lengths: `{lengths}`')
        summary_lines.append(f'- samples per length: `{n_samples}`')

        for attention_mode in args.attention_modes:
            run_name = f'{task_name}_{attention_mode}_{args.pe_variant}'
            checkpoint_path = saved_dir / run_name / 'model_best.pth'
            if not checkpoint_path.exists():
                summary_lines.append(f'- `{run_name}`: missing checkpoint, skipped.')
                continue

            model = load_model(checkpoint_path, args.pe_variant, attention_mode, args.device)
            results = sweep_lengths(
                model,
                lengths,
                n=n_samples,
                seed=args.seed,
                device=args.device,
                tokenizer=tokenizer,
                task_name=task_name,
            )
            ind = [results[length] for length in lengths if length <= train_max_len]
            ood = [results[length] for length in lengths if length > train_max_len]
            mean_ind = sum(ind) / len(ind)
            mean_ood = sum(ood) / len(ood)
            task_summaries[task_name][attention_mode] = {
                'group': str(cfg.group),
                'mean_ind': mean_ind,
                'mean_ood': mean_ood,
            }
            summary_lines.append(
                f'- `{run_name}`: mean IND = `{mean_ind:.4f}`, mean OOD = `{mean_ood:.4f}`'
            )

            for length, accuracy in results.items():
                rows.append(
                    {
                        'task': task_name,
                        'group': str(cfg.group),
                        'attention_mode': attention_mode,
                        'pe_variant': args.pe_variant,
                        'length': length,
                        'accuracy': accuracy,
                        'is_ood': int(length > train_max_len),
                        'n_samples': n_samples,
                    }
                )
        summary_lines.append('')

    verdict_rows = []
    summary_lines.append('## Hypothesis Verdict')
    for task_name, summaries in task_summaries.items():
        if not all(mode in summaries for mode in ['full', *K_ONLY_MODES]):
            summary_lines.append(f'- `{task_name}`: incomplete checkpoints, no verdict.')
            continue
        verdict = summarize_task(task_name, summaries)
        verdict_rows.append(verdict)
        summary_lines.append(
            f"- `{task_name}` ({verdict['group']}): full OOD = `{verdict['full_ood']:.4f}`, "
            f"best K-only = `{verdict['best_k_only_mode']}` @ `{verdict['best_k_only_ood']:.4f}`, "
            f"delta(best_k_only - full) = `{verdict['delta_best_k_only_minus_full']:+.4f}` -> {verdict['verdict']}"
        )

    retrieval = [v for v in verdict_rows if v['group'] == 'retrieval']
    transformation = [v for v in verdict_rows if v['group'] == 'transformation']
    if retrieval or transformation:
        summary_lines.append('')
        summary_lines.append('## Group-Level Readout')
        if retrieval:
            supported = sum('supports retrieval claim' in v['verdict'] for v in retrieval)
            summary_lines.append(f'- retrieval tasks supporting the claim: `{supported}/{len(retrieval)}`')
        if transformation:
            supported = sum('supports transformation claim' in v['verdict'] for v in transformation)
            summary_lines.append(f'- transformation tasks supporting the claim: `{supported}/{len(transformation)}`')

    csv_path = reports_dir / f'k_only_suite_{args.pe_variant}.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['task', 'group', 'attention_mode', 'pe_variant', 'length', 'accuracy', 'is_ood', 'n_samples'],
        )
        writer.writeheader()
        writer.writerows(rows)

    md_path = reports_dir / f'k_only_suite_{args.pe_variant}.md'
    md_path.write_text('\n'.join(summary_lines))

    print(f'Saved detailed results to {csv_path}')
    print(f'Saved summary to {md_path}')


if __name__ == '__main__':
    main()

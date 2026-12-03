"""
XGBClassifier Testing Module

Test XGBClassifier (and variants) across all models and datasets for accuracy evaluation.
Supports nested cross-validation with hyperparameter tuning.
"""

import os
import sys
import json
import pickle
import re
from collections import Counter
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

try:
    from math_verify import parse, verify
except ImportError:
    print("Warning: math_verify module not found. Using fallback verification.")
    parse = verify = None


# ============================================================================
# Configuration Constants
# ============================================================================

PROBLEMS_CNT = {
    'MATH500': 500,
    'AIME_2025': 30,
    'AIME_2026': 30,
    'HMMT_FEB_2026': 33,
    'gpqa_diamond': 198
}

MODELS_CONFIG = {
    'Qwen-Qwen3-8B': (36, 32),
    'Qwen-Qwen3-14B': (40, 40),
    'deepseek-ai-DeepSeek-R1-Distill-Qwen-7B': (28, 28),
    'deepseek-ai-DeepSeek-R1-Distill-Qwen-14B': (48, 40),
    'openai-gpt-oss-20b': (24, 64)
}

BASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'SC_QK')


# ============================================================================
# Helper Functions
# ============================================================================

def extract_boxed(text: str) -> List[str]:
    """Extract answers from \\boxed{...} markers in text."""
    results = []
    for match in re.finditer(r"\\boxed\{", text):
        start = match.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start:i-1])
    return results


def data_iterator(sfile: str):
    """Iterator over JSONL file with model outputs."""
    with open(sfile, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            try:
                res = [extract_boxed(elem['raw_text']) for elem in data['trajectories']]
                res = [x[-1] if len(x) else '?' for x in res]
            except Exception as e:
                print(data['trajectories'])
                print([extract_boxed(elem['raw_text']) for elem in data['trajectories']])
                raise e
            data['valid_answers'] = res
            yield data


def get_sc_stat(ans_cnt: Counter, ans_correct_sum: Counter) -> float:
    """Calculate self-consistency accuracy based on majority vote."""
    majority_cnt = ans_cnt.most_common()[0][1]
    s1 = sum(ans_correct_sum[ans] for ans, cnt in ans_cnt.items() if cnt == majority_cnt)
    s2 = majority_cnt * len([ans for ans, cnt in ans_cnt.items() if cnt == majority_cnt])
    return s1 / s2 if s2 > 0 else 0.0


# ============================================================================
# DatasetResults Class
# ============================================================================

class DatasetResults:
    """Loads and processes model outputs for accuracy evaluation."""

    def __init__(self, max_traj: int, model: str, dataset: str):
        self.MAX_TRAJ = max_traj
        self.model = model
        self.dataset = dataset
        self.N_LAYERS, self.N_HEADS = MODELS_CONFIG[model]
        self.N_PROBLEMS = PROBLEMS_CNT[dataset]

        self.results_file = os.path.join(BASE_PATH, 'outputs', f'{dataset}-{model}.jsonl')
        self.qk_file = os.path.join(BASE_PATH, 'outputs', f'qk_{dataset}-{model}.json')
        self.logits_file = os.path.join(BASE_PATH, 'outputs', f'logits_{dataset}-{model}.json')

    def read_qk_data(self) -> None:
        """Load QK attention statistics from JSON file."""
        self.js = json.load(open(self.qk_file, 'r'))
        print('debug: n_layers', max([int(x.split('_')[0]) for x in self.js['K:problem_last;Q:last_token'].keys()]) + 1)
        print('debug: n_heads', max([int(x.split('_')[1]) for x in self.js['K:problem_last;Q:last_token'].keys()]) + 1)

    def parse_answers(self, fill: bool = True, verbose: bool = True) -> None:
        """Parse and verify answers from model outputs."""
        self.correct_matrix = np.zeros((self.N_PROBLEMS, self.MAX_TRAJ))
        self.answer_count = np.zeros((self.N_PROBLEMS, self.MAX_TRAJ))
        self.sc_correct = np.zeros(self.N_PROBLEMS)
        self.answer_matrix = [[None for _ in range(self.MAX_TRAJ)] for _ in range(self.N_PROBLEMS)]
        self.no_answer_cnt = 0
        self.traj_len = {}

        for data in data_iterator(self.results_file):
            self.no_answer_cnt += self.MAX_TRAJ - len(data['valid_answers'])
            problem_idx = int(data['problem_index'])

            traj_len = [len(x['raw_text']) for x in data['trajectories']]
            if not traj_len:
                traj_len = [100] * self.MAX_TRAJ
            elif len(traj_len) >= self.MAX_TRAJ:
                traj_len = traj_len[:self.MAX_TRAJ]
            else:
                traj_len = traj_len + [traj_len[-1]] * (self.MAX_TRAJ - len(traj_len))

            assert len(traj_len) == self.MAX_TRAJ
            self.traj_len[problem_idx] = traj_len

            if verbose:
                print(f'problem_idx = {problem_idx}')
                print(data['gold_answer'], data['valid_answers'])

            if parse and verify:
                gold = str(parse('\\boxed{%s}' % data['gold_answer'])[0])
            else:
                gold = str(data['gold_answer'])

            ans_cnt = Counter()
            ans_correct_sum = Counter()

            if len(data['valid_answers']) < self.MAX_TRAJ and verbose:
                print('------------\n---ERROR----\n------------')

            for i in range(self.MAX_TRAJ):
                if not fill:
                    if i < len(data['valid_answers']):
                        if parse and verify:
                            parsed = parse('\\boxed{%s}' % data['valid_answers'][i])
                            answer = str(parsed[0]) if parsed else '?'
                        else:
                            answer = data['valid_answers'][i]
                    else:
                        answer = '?'
                else:
                    idx = min(i, len(data['valid_answers']) - 1)
                    if data['valid_answers']:
                        if parse and verify:
                            answer = str(parse('\\boxed{%s}' % data['valid_answers'][idx])[0])
                        else:
                            answer = data['valid_answers'][idx]
                    else:
                        answer = '?'

                cmp = verify(answer, gold) if verify else (1 if answer == gold else 0)

                ans_cnt[answer] += 1
                ans_correct_sum[answer] += int(cmp)
                self.correct_matrix[problem_idx][i] = int(cmp)
                self.answer_matrix[problem_idx][i] = answer

            if verbose:
                print(self.correct_matrix[problem_idx])

            self.sc_correct[problem_idx] = get_sc_stat(ans_cnt, ans_correct_sum)

            for i in range(self.MAX_TRAJ):
                self.answer_count[problem_idx][i] = ans_cnt[self.answer_matrix[problem_idx][i]]

    def get_qk_values(self, lay_idx: int, h_idx: int) -> List[List[float]]:
        """Get QK attention scores for a specific layer-head combination."""
        key = f'{lay_idx}_{h_idx}'
        res = self.js['K:problem_last;Q:last_token'].get(key, [])
        res_fixed = []

        for elem in res:
            if elem == [] or elem is None:
                res_fixed.append([0] * self.MAX_TRAJ)
            elif len(elem) >= self.MAX_TRAJ:
                res_fixed.append(elem[:self.MAX_TRAJ])
            else:
                res_fixed.append(elem + [elem[-1]] * (self.MAX_TRAJ - len(elem)))

        return res_fixed

    def replace_value(self, arr: np.ndarray, v: float) -> None:
        """Replace problematic values with column mean."""
        idx = np.where(arr == v)
        if idx[0].size > 0:
            print('bad indexes', idx)
        arr[idx] = np.nan
        x_mean = np.nanmean(arr, axis=0)
        for i in range(idx[0].shape[0]):
            row, col = idx[0][i], idx[1][i]
            arr[row, col] = x_mean[col]

    def generate_features(self, add: List[str] = None) -> None:
        """Generate feature matrix from QK scores and additional features."""
        add = add or []
        features = {}
        for lay in range(self.N_LAYERS):
            for head in range(self.N_HEADS):
                features[lay, head] = self.get_qk_values(lay, head)

        X = np.zeros((self.N_PROBLEMS * self.MAX_TRAJ, self.N_LAYERS * self.N_HEADS + len(add)))
        Y = np.zeros(self.N_PROBLEMS * self.MAX_TRAJ)

        f_idx = 0

        if 'len' in add:
            print('adding len')
            for p in range(self.N_PROBLEMS):
                for t in range(self.MAX_TRAJ):
                    X[p * self.MAX_TRAJ + t, f_idx] = np.log(self.traj_len[p][t])
            f_idx += 1

        if 'freq' in add:
            print('adding freq')
            for p in range(self.N_PROBLEMS):
                for t in range(self.MAX_TRAJ):
                    X[p * self.MAX_TRAJ + t, f_idx] = self.answer_count[p][t] / self.MAX_TRAJ
            f_idx += 1

        for lay_idx in range(self.N_LAYERS):
            for h_idx in range(self.N_HEADS):
                res_fixed = features[lay_idx, h_idx]
                for p in range(self.N_PROBLEMS):
                    for t in range(self.MAX_TRAJ):
                        X[p * self.MAX_TRAJ + t, f_idx] = res_fixed[p][t]
                        Y[p * self.MAX_TRAJ + t] = self.correct_matrix[p][t]
                f_idx += 1

        self.X = X
        self.Y = Y

        self.replace_value(self.X, np.float64('-inf'))
        self.replace_value(self.X, np.float64('inf'))

    def calc_pass1_acc(self, all_preds: np.ndarray) -> float:
        """Calculate first-trajectory accuracy."""
        acc = sum(self.correct_matrix[i][np.argmax(all_preds[i])] for i in range(self.N_PROBLEMS))
        return acc / self.N_PROBLEMS

    def get_w_sc_acc(self, all_preds: np.ndarray) -> float:
        """Calculate weighted self-consistency accuracy."""
        cnt_correct = 0
        for problem_idx in range(self.N_PROBLEMS):
            w_sum = Counter()
            ans2correct = {}
            for i in range(self.MAX_TRAJ):
                ans = self.answer_matrix[problem_idx][i]
                w_sum[ans] += all_preds[problem_idx][i]
                ans2correct[ans] = self.correct_matrix[problem_idx][i]

            w_sum_most_common = w_sum.most_common()
            best_value_cnt = w_sum_most_common[0][1]
            uniq_answers_max_cnt = sum(1 for x in w_sum_most_common if x[1] == best_value_cnt)

            for x in w_sum_most_common:
                if x[1] == best_value_cnt:
                    cnt_correct += ans2correct[x[0]] / uniq_answers_max_cnt

        return cnt_correct / self.N_PROBLEMS


# ============================================================================
# Cross-Validation Functions
# ============================================================================

def get_w_sc_acc_part(
    all_preds: np.ndarray,
    answer_matrix: List[List[str]],
    correct_matrix: np.ndarray
) -> float:
    """Calculate weighted self-consistency accuracy (standalone version)."""
    problems = list(range(all_preds.shape[0]))
    cnt_correct = 0
    max_traj = all_preds.shape[1]

    for problem_idx in problems:
        w_sum = Counter()
        ans2correct = {}
        for i in range(max_traj):
            ans = answer_matrix[problem_idx][i]
            w_sum[ans] += all_preds[problem_idx][i]
            ans2correct[ans] = correct_matrix[problem_idx][i]

        w_sum_most_common = w_sum.most_common()
        best_value_cnt = w_sum_most_common[0][1]
        uniq_answers_max_cnt = sum(1 for x in w_sum_most_common if x[1] == best_value_cnt)

        for x in w_sum_most_common:
            if x[1] == best_value_cnt:
                cnt_correct += ans2correct[x[0]] / uniq_answers_max_cnt

    return cnt_correct / len(problems)


def calc_simple_cv_acc(
    clf: Any,
    X: np.ndarray,
    Y: np.ndarray,
    N_PROBLEMS: int,
    MAX_TRAJ: int,
    n_folds: int = 5,
    groups: Optional[List[int]] = None
) -> Tuple[float, np.ndarray]:
    """Run simple cross-validation without nested hyperparameter tuning."""
    all_preds = np.zeros((N_PROBLEMS, MAX_TRAJ))
    acc = 0

    if groups is None:
        groups = [i for i in range(N_PROBLEMS) for _ in range(MAX_TRAJ)]
    group_kfold = GroupKFold(n_splits=n_folds, shuffle=True, random_state=1)

    is_ranker = isinstance(clf, xgb.sklearn.XGBRanker)

    for split_i, (train_index, test_index) in enumerate(group_kfold.split(X, Y, groups)):
        X_train = X[train_index]
        X_test = X[test_index]
        Y_train = Y[train_index]
        Y_test = Y[test_index]

        ss = StandardScaler()
        X_train = ss.fit_transform(X_train)
        X_test = ss.transform(X_test)

        if is_ranker:
            qid = np.array(groups)[train_index]
            clf.fit(X_train, Y_train, qid=qid)
            Y_pred = clf.predict(X_test)
        else:
            clf.fit(X_train, Y_train)
            Y_pred = clf.predict_proba(X_test)[:, 1]

        traj_pred = {}
        for i in range(len(test_index)):
            problem_idx = test_index[i] // MAX_TRAJ
            traj_idx = test_index[i] % MAX_TRAJ
            traj_pred.setdefault(problem_idx, [])
            traj_pred[problem_idx].append((Y_pred[i], Y_test[i]))
            all_preds[problem_idx][traj_idx] = Y_pred[i]

        for problem_idx in traj_pred:
            pred = traj_pred[problem_idx]
            y_true = sorted(pred, key=lambda x: -x[0])[0][1]
            acc += y_true

    return acc, all_preds


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Run XGBClassifier or XGBRanker testing across all models and datasets."""
    import argparse

    parser = argparse.ArgumentParser(description='XGB testing across models and datasets')
    parser.add_argument('--rank', action='store_true',
                        help='Use XGBRanker instead of XGBClassifier')
    parser.add_argument('--all-datasets', action='store_true',
                        help='Concatenate all datasets and train one model per base model')
    parser.add_argument('--fast', action='store_true',
                        help='Fast training mode: only 50 estimators')
    args = parser.parse_args()

    mode = 'rank' if args.rank else 'classify'
    output_file = f'xgb_{mode}_results.pickle'
    clf_n_estimators = 50 if args.fast else 400
    rank_n_estimators = 50 if args.fast else 300

    print(f'Mode: {mode.upper()}')
    if args.all_datasets:
        print('Training on all datasets concatenated')
    if args.fast:
        print(f'Fast mode: {clf_n_estimators} estimators')
    print(f'Output: {output_file}')

    results = {}

    if not args.all_datasets:
        for model in MODELS_CONFIG.keys():
            print(f'\n{"="*60}')
            print(f'Model: {model}')
            print(f'{"="*60}')
            for dataset in PROBLEMS_CNT.keys():
                print(f'\nDataset: {dataset}')
                print('-' * 40)

                try:
                    dsres = DatasetResults(8, model, dataset)
                    dsres.read_qk_data()
                    dsres.parse_answers(verbose=False)
                    dsres.generate_features(add=['len', 'freq'])

                    if args.rank:
                        clf = xgb.XGBRanker(
                            n_estimators=rank_n_estimators,
                            learning_rate=0.03,
                            max_depth=3,
                            subsample=0.8,
                            colsample_bytree=0.3,
                            reg_alpha=2.0,
                            reg_lambda=1.0,
                            min_child_weight=10,
                            gamma=0.2,
                            objective='rank:ndcg',
                            eval_metric='ndcg@8',
                            tree_method='hist',
                            max_bin=256,
                            n_jobs=-1,
                            random_state=42,
                        )
                    else:
                        clf = xgb.XGBClassifier(
                            n_estimators=clf_n_estimators,
                            learning_rate=0.05,
                            max_depth=3,
                            subsample=0.8,
                            colsample_bytree=0.5,
                            reg_alpha=1.0,
                            reg_lambda=1.0,
                            min_child_weight=5,
                            gamma=0.1,
                            objective='binary:logistic',
                            eval_metric='logloss',
                            tree_method='hist',
                            max_bin=256,
                            n_jobs=-1,
                            random_state=42,
                        )

                    acc, all_preds = calc_simple_cv_acc(
                        clf, dsres.X, dsres.Y, dsres.N_PROBLEMS, dsres.MAX_TRAJ,
                        n_folds=10
                    )

                    acc = acc / dsres.N_PROBLEMS
                    w_sc_acc = dsres.get_w_sc_acc(all_preds)

                    print(f'  CV Accuracy: {acc:.4f}')
                    print(f'  Weighted SC Accuracy: {w_sc_acc:.4f}')

                    results[(model, dataset)] = {
                        'acc': acc,
                        'w_sc_acc': w_sc_acc
                    }

                    ss = StandardScaler()
                    X_full = ss.fit_transform(dsres.X)
                    if args.rank:
                        qid_full = np.array([i for i in range(dsres.N_PROBLEMS) for _ in range(dsres.MAX_TRAJ)])
                        clf.fit(X_full, dsres.Y, qid=qid_full)
                    else:
                        clf.fit(X_full, dsres.Y)
                    model_file = f'{model}_{dataset}_xgb.pickle'
                    pickle.dump((ss, clf), open(model_file, 'wb'))
                    print(f'  Saved model to {model_file}')

                except FileNotFoundError as e:
                    print(f'  File not found: {e}')
                    results[(model, dataset)] = {'error': str(e)}
                except Exception as e:
                    print(f'  Error: {e}')
                    results[(model, dataset)] = {'error': str(e)}

    if args.all_datasets:
        print(f'\n{"="*60}')
        print('Training on all datasets concatenated')
        print(f'{"="*60}')

        for model in MODELS_CONFIG.keys():
            print(f'\nModel: {model}')
            print('-' * 40)

            try:
                X_list = []
                Y_list = []
                groups_list = []
                problem_offset = 0
                loaded_datasets = []

                for dataset in PROBLEMS_CNT.keys():
                    try:
                        dsres = DatasetResults(8, model, dataset)
                        dsres.read_qk_data()
                        dsres.parse_answers(verbose=False)
                        dsres.generate_features(add=['len', 'freq'])

                        X_list.append(dsres.X)
                        Y_list.append(dsres.Y)
                        groups_list.extend([problem_offset + i for i in range(dsres.N_PROBLEMS) for _ in range(dsres.MAX_TRAJ)])
                        problem_offset += dsres.N_PROBLEMS
                        loaded_datasets.append(dataset)
                    except FileNotFoundError as e:
                        print(f'  Skipping {dataset}: {e}')
                        continue

                if not X_list:
                    print(f'  Error: no datasets loaded for {model}')
                    continue

                X_all = np.vstack(X_list)
                Y_all = np.concatenate(Y_list)

                if args.rank:
                    clf = xgb.XGBRanker(
                        n_estimators=rank_n_estimators,
                        learning_rate=0.03,
                        max_depth=3,
                        subsample=0.8,
                        colsample_bytree=0.3,
                        reg_alpha=2.0,
                        reg_lambda=1.0,
                        min_child_weight=10,
                        gamma=0.2,
                        objective='rank:ndcg',
                        eval_metric='ndcg@8',
                        tree_method='hist',
                        max_bin=256,
                        n_jobs=-1,
                        random_state=42,
                    )
                else:
                    clf = xgb.XGBClassifier(
                        n_estimators=clf_n_estimators,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.8,
                        colsample_bytree=0.5,
                        reg_alpha=1.0,
                        reg_lambda=1.0,
                        min_child_weight=5,
                        gamma=0.1,
                        objective='binary:logistic',
                        eval_metric='logloss',
                        tree_method='hist',
                        max_bin=256,
                        n_jobs=-1,
                        random_state=42,
                    )

                ss = StandardScaler()
                X_scaled = ss.fit_transform(X_all)
                if args.rank:
                    qid = np.array(groups_list)
                    clf.fit(X_scaled, Y_all, qid=qid)
                else:
                    clf.fit(X_scaled, Y_all)

                model_file = f'{model}_all_xgb.pickle'
                pickle.dump((ss, clf), open(model_file, 'wb'))
                print(f'  Saved model to {model_file} (trained on {len(loaded_datasets)} datasets: {", ".join(loaded_datasets)}, {X_all.shape[0]} samples)')

            except Exception as e:
                print(f'  Error: {e}')

    print(f'\n{"="*60}')
    print('Results Summary')
    print(f'{"="*60}')
    for (model, dataset), res in results.items():
        if 'error' in res:
            print(f'{model:40s} {dataset:20s} ERROR: {res["error"]}')
        else:
            print(f'{model:40s} {dataset:20s} acc={res["acc"]:.4f} w_sc={res["w_sc_acc"]:.4f}')

    pickle.dump(results, open(output_file, 'wb'))
    print(f'\nResults saved to {output_file}')


if __name__ == '__main__':
    main()

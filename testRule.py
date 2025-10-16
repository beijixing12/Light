import argparse
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from KTScripts.DataLoader import KTDataset
from Scripts.Envs import KESEnv
from Scripts.Envs.KES.utils import load_d_agent
from Scripts.utils import get_data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rank(env, path):
    path = path.reshape(-1, 1)
    targets, initial_logs, _ = get_data(path.shape[0], env.skill_num, 3, 10, 0, 1)
    env.begin_episode(targets, initial_logs)
    env.n_step(path)
    rewards = env.end_episode().squeeze(-1)
    _, indices = torch.sort(rewards)
    return path.reshape(-1)[indices]

def testRuleBased(args, run_idx=None):
    dataset = KTDataset(os.path.join(args.data_dir, args.dataset))
    env = KESEnv(dataset, args.model, args.dataset)
    targets, initial_logs, origin_paths = get_data(args.batch, env.skill_num, 3, 10, args.p, args.n)
    ranked_paths = [None] * args.batch
    if args.agent == 'rule':
        for i in tqdm(range(args.batch)):
            path = rank(env, origin_paths[i])[-args.n:]
            ranked_paths[i] = path
        ranked_paths = torch.stack(ranked_paths, 0)
    elif args.agent == 'random':
        ranked_paths = origin_paths[:, -args.n:]
    elif args.agent == 'GRU4Rec':
        d_model = load_d_agent(args.agent, args.dataset, env.skill_num, False)
        ranked_paths = d_model.GRU4RecSelect(origin_paths, args.n, env.skill_num, initial_logs)
    prefix = f"[Run {run_idx}] " if run_idx is not None else ""
    print(f"{prefix}ranked paths:\n{ranked_paths}")
    env.begin_episode(targets, initial_logs)
    env.n_step(ranked_paths)
    mean_reward = env.end_episode().mean()
    print(f"{prefix}mean reward: {mean_reward.item() if hasattr(mean_reward, 'item') else mean_reward}")
    return ranked_paths, mean_reward

# python trainDKT.py -d assist09 -m GRU4Rec
# python trainDKT.py -d assist12 -m GRU4Rec
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # path
    parser.add_argument('--data_dir', type=str, default='./data/')
    # options
    parser.add_argument('-d', '--dataset', type=str, default='assist17', choices=['assist09', 'junyi', 'assist15'])
    parser.add_argument('-a', '--agent', type=str, default='GRU4Rec', choices=['rule', 'random', 'GRU4Rec'])
    parser.add_argument('-m', '--model', type=str, default='DKT', choices=['DKT', 'CoKT'])
    parser.add_argument('-c', '--cuda', type=int, default=0)
    parser.add_argument('-b', '--batch', type=int, default=128)
    parser.add_argument('-p', type=int, default=0)
    parser.add_argument('-n', type=int, default=20)
    parser.add_argument('--seed', type=int, default=24524)
    parser.add_argument('--runs', type=int, default=5)

    args_ = parser.parse_args()
    rewards = []
    for run in range(1, args_.runs + 1):
        if args_.seed is not None:
            set_seed(args_.seed + run - 1)
        _, reward = testRuleBased(args_, run_idx=run)
        rewards.append(reward.item() if hasattr(reward, 'item') else reward)
    print(f"Summary mean rewards over {args_.runs} runs: {rewards}")
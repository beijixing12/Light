# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
from argparse import ArgumentParser, Namespace

import torch


def get_exp_configure(agent):
    config_dict = {
        'embed_size': 48,
        'hidden_size': 64,
        'output_size': 1,
        'dropout': 0.5,
        'decay_step': 1000,
        'min_lr': 1e-5,
        'l2_reg': 1e-4,
        'predict_hidden_sizes': [256, 64, 16]
    }
    if agent == 'MPC':
        config_dict.update({'hor': 20})
    if agent == 'DQN':
        config_dict['hidden_size'] = 128
    return config_dict

def _add_argument_if_missing(parser: ArgumentParser, *name_or_flags, **kwargs):
    """Register a CLI argument only if it has not been defined already."""
    if any(flag in parser._option_string_actions for flag in name_or_flags):
        return
    parser.add_argument(*name_or_flags, **kwargs)


def get_options(parser: ArgumentParser, reset_args=None):
    if reset_args is None:
        reset_args = {}
    agent = ['MPC', 'DQN', 'SRC']
    model = ['DKT', 'CoKT']
    dataset = ['junyi', 'assist09', 'assist15', 'assist12', 'OLI']
    _add_argument_if_missing(parser, '-a', '--agent', type=str, choices=agent, default='SRC')
    _add_argument_if_missing(parser, '-m', '--model', type=str, choices=model, default='DKT',
                             help='Model used in MPC or KES')
    _add_argument_if_missing(parser, '-d', '--dataset', type=str, choices=dataset, default='OLI')
    _add_argument_if_missing(parser, '-w', '--worker', type=int, default=6)
    _add_argument_if_missing(parser, '-b', '--batch_size', type=int, default=256)
    _add_argument_if_missing(parser, '-p', '--path', type=int, default=3, choices=[0, 1, 2, 3])
    _add_argument_if_missing(parser, '--data_dir', type=str, default='./data')
    _add_argument_if_missing(parser, '--save_dir', type=str, default='./SavedModels')
    _add_argument_if_missing(parser, '--visual_dir', type=str, default='./VisualResults')
    _add_argument_if_missing(parser, '--steps', type=int, default=30)
    _add_argument_if_missing(parser, '--load_model', action='store_true', default=False)
    _add_argument_if_missing(parser, '--withKT', action='store_true', default=False,
                             help='Whether to use KT as a secondary task')
    _add_argument_if_missing(parser, '--binary', action='store_true', default=False,
                             help='Whether the reward is binary')

    _add_argument_if_missing(parser, '-c', '--cuda', type=int, default=0)
    _add_argument_if_missing(parser, '--num_epochs', type=int, default=10)
    _add_argument_if_missing(parser, '--lr', type=float, default=1e-3)
    _add_argument_if_missing(parser, '--postfix', type=str, default='')
    _add_argument_if_missing(parser, '--rand_seed', type=int, default=-1)
    _add_argument_if_missing(parser, '--num_runs', type=int, default=5,
                            help='Number of repeated training runs to execute')
    parser.set_defaults(**reset_args)
    args = parser.parse_args()
    # Get experiment configuration
    exp_configure = get_exp_configure(args.agent)
    args = Namespace(**vars(args), **exp_configure)

    args.exp_name = '_'.join([args.agent, args.model, args.dataset])
    if args.postfix != '':
        args.exp_name += '_' + args.postfix

    if args.cuda >= 0 and torch.cuda.is_available():
        args.device = torch.device(f'cuda:{args.cuda}')
    else:
        args.device = torch.device('cpu')
    return args

# python trainDKT.py -d assist17 -m GRU4Rec
# MAPPO - Multi-Agent Proximal Policy Optimization

基于 OpenAI 官方 [marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy) 的多智能体强化学习实现。

引用论文: [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955)

## 支持的算法

| 算法 | 说明 |
|:---|:---|
| **RMAPPO** | MAPPO with RNN 策略 (推荐) |
| **MAPPO** | 标准 MAPPO (MLP) |
| **IPPO** | 独立 PPO (每个 agent 单独训练) |

## 支持的环境

- StarCraft Multi-Agent Challenge (SMAC / SMACv2)
- Multi-Agent Particle Environments (MPE)
- Hanabi
- Google Research Football (GRF)

## 安装

```bash
# 创建环境 (推荐 Python 3.9)
conda create -n mappo python=3.9 -y
conda activate mappo

# 安装 PyTorch (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装项目
cd openai-mappo
pip install -e .

# 安装额外依赖
pip install setproctitle
pip install wandb tensorboardX
```

## 快速开始 - MPE 环境

### 训练（simple_spread - 3个agent分散覆盖地标）

```bash
python onpolicy/scripts/train/train_mpe.py \
  --env_name "MPE" \
  --scenario_name "simple_spread" \
  --algorithm_name "rmappo" \
  --experiment_name "my_first_run" \
  --num_agents 3 \
  --n_rollout_threads 4 \
  --episode_length 25 \
  --num_env_steps 500000 \
  --ppo_epoch 10 \
  --use_ReLU \
  --gain 0.01 \
  --lr 7e-4 \
  --critic_lr 7e-4 \
  --use_wandb False \
  --cuda False
```

### 算法选择说明

| 参数值 | 含义 |
|:---|:---|
| `rmappo` | **共享策略 + 带 RNN** — 推荐，利用时序信息 |
| `mappo` | 共享策略 + 不带 RNN |
| `ippo` | 独立策略（每个 agent 各自训练） |

### MPE 支持的其他场景

| scenario_name | 说明 |
|:---|:---|
| `simple_spread` | 3个agent分散覆盖3个地标 |
| `simple_speaker_listener` | 说话者-听者协作 |
| `simple_reference` | 参考地标协作 |
| `simple_tag` | 捕食者-猎物 |
| `simple_push` | 推搡对抗 |
| `simple_crypto` | 加解密通信 |
| `simple_adversary` | 对抗场景 |
| `simple_world_comm` | 世界通信场景 |

## 训练参数说明

| 参数 | 说明 |
|:---|:---|
| `--num_env_steps` | 训练总步数 |
| `--episode_length` | 每局最大步数 |
| `--n_rollout_threads` | 并行环境数 |
| `--ppo_epoch` | PPO训练轮数 (默认15) |
| `--num_mini_batch` | PPO minibatch数 (默认1) |
| `--clip_param` | PPO clip参数 (默认0.2) |
| `--entropy_coef` | 熵正则化系数 (默认0.01) |
| `--lr` | Actor学习率 (默认5e-4) |
| `--critic_lr` | Critic学习率 (默认5e-4) |
| `--share_policy` | 是否共享策略网络 (默认True) |
| `--use_centralized_V` | 是否使用 centralized critic (默认True) |
| `--use_wandb` | 是否使用wandb，False则用tensorboard |

## 结果存储

训练日志和模型保存在：
```
onpolicy/scripts/results/{env}/{scenario}/{algorithm}/{experiment}/
```

## 渲染结果可视化

使用 PettingZoo 配合随机策略来查看环境：

```bash
pip install "pettingzoo[mpe]==1.24.3"
```

```python
from pettingzoo.mpe import simple_spread_v3
import imageio

env = simple_spread_v3.parallel_env(
    N=3, local_ratio=0.5, max_cycles=50, 
    continuous_actions=False, render_mode='rgb_array')

frames = []
observations, infos = env.reset()
for step in range(50):
    frames.append(env.render())
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, term, trunc, infos = env.step(actions)
    if all(term.values()) or all(trunc.values()):
        break
env.close()

imageio.mimsave('simple_spread.gif', frames, fps=10)
```

## 参考资料

- 论文: [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955)
- 原始代码: [marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy)

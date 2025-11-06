"""
Main script for training.

Sample use is:

python train.py loss=ppo model=llama30b datasets=[shp,hh,oasst] exp_name=archangel_sft+ppo_llama30b mode=train \
     ++cache_dir=/data/models/archangel ++model.load_from=archangel_sft_llama30b/LATEST/policy.pt

where
- loss should have a file under config/loss that specifies the trainer in trainers.py and dataloader in dataloader.py
- model should have a file under config/model
- datasets is a list of datasets, each of which has a get_{name} function in dataloader.py
- exp_name is the experiment name (on WANDB); model will be saved to the cache_dir/exp_name
- model.load_from should be used for aligning a model that has already been finetuned

Remember to allocate enough RAM before running this (you need aroundd 800 GB for Llama-13B).
"""
import functools
import os

import fire
import torch
import lightning
from lightning import Trainer, seed_everything
from lightning.pytorch.strategies import FSDPStrategy
from lightning.pytorch.utilities import rank_zero_info
from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict

from omegaconf import DictConfig, OmegaConf
from torch.distributed.fsdp.wrap import (size_based_auto_wrap_policy,
                                         transformer_auto_wrap_policy)


from datasets import (FuGuang_ShardNPZDatasetXC_DMD_all, 
                      FuGuang_ShardNPZDatasetXC_V2V, 
                      collate_fn, 
                      AspectRatioBatchImageVideoSampler, 
                      RandomSampler)

from model_dit.utils.util import instantiate

num_nodes = int(os.environ.get("SLURM_NNODES", 1))


def modify_state_dict(state_dict):  # TODO (DMD2): debug
    new_state_dict = {}
    crucial_key = ["vae", "module"]     
    crucial_dict = [dict(), dict()]
    if any("wanx_unimodel.guidance_model.feedforward_model." in key for key in state_dict.keys()):
        tag = 1
    else:
        tag = 0
    for key, value in state_dict.items():
        if tag == 1:
            if "wanx_unimodel.guidance_model.fe edforward_model." in key:
                new_key = key.replace("wanx_unimodel.guidance_model.feedforward_model.", "")
                crucial_dict[1][new_key] = value
            elif "vae." in key:
                new_key = key.replace("vae.", "")
                crucial_dict[0][new_key] = value  
            else:
                new_state_dict[key] = value
        else:
            if "model." in key:
                new_key = key[6:]
                if not new_key in crucial_dict[1]:
                    crucial_dict[1][new_key] = value
            elif "model_ema." in key:
                new_key = key[10:]
                crucial_dict[1][new_key] = value
            elif "vae." in key:
                new_key = key.replace("vae.", "")
                crucial_dict[0][new_key] = value  
            else:
                new_state_dict[key] = value
    new_state_dict[crucial_key[0]] = crucial_dict[0]
    new_state_dict[crucial_key[1]] = crucial_dict[1]
    return new_state_dict
        
def main(config: DictConfig):
    """Main entry point for training. Validates config, creates/initializes model(s), and kicks off worker process(es)."""

    # check missing key
    missing_keys = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    # seed everything
    seed_everything(config.seed)
    # Callback loading
    rank_zero_info(f"Loading callbacks from {config.callbacks}")
    callbacks = [instantiate(cb) for cb in config.callbacks]

    if config.debug == False:
        if hasattr(config.logger, "neptune_api_token") and config.logger.neptune_api_token is not None:
            from lightning.pytorch.loggers import NeptuneLogger

            logger = NeptuneLogger(
                api_key=config.logger.neptune_api_token,
                project=config.logger.neptune_project,
                name=config.exp_name,
                log_model_checkpoints=False,
            )
            rank_zero_info(f"Using Neptune Logger in project {config.logger.neptune_project}")
        else:
            from lightning.pytorch.loggers import WandbLogger

            logger = WandbLogger(
                project=config.logger.wandb.project,
                name=config.exp_name,
            )
            logger.log_hyperparams(config)
    else:
        logger = None

    # Trainer loading
    rank_zero_info(f"Loading trainer from {config.trainer}")
    # from diffusers.models.transformers.transformer_allegro import AllegroTransformerBlock
    # Model loading
    module = instantiate(config.model, instantiate_module=False)
    rank_zero_info(f"Loading model from {config.model.module_name}.{config.model.class_name}")
    if config.trainer.strategy == "fsdp":
        activation_checkpointing_policy = {
            instantiate(ac, instantiate_module=False) for ac in config.model.activation_checkpointing_models
        }
        rank_zero_info(f"{activation_checkpointing_policy=}")
        auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=int(1e8))
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import BackwardPrefetch
        strategy = FSDPStrategy(
            sharding_strategy=config.trainer.sharding_strategy, # FULL_SHARD SHARD_GRAD_OP HYBRID_SHARD NO_SHARD
            state_dict_type="sharded",
            auto_wrap_policy=auto_wrap_policy,
            activation_checkpointing_policy=activation_checkpointing_policy,
        )
        # remove the strategy key from the config
        del config.trainer.strategy, config.trainer.sharding_strategy
        trainer = Trainer(
            **config.trainer,
            callbacks=callbacks,
            logger=logger,
            strategy=strategy,
        )
    else:
        trainer = Trainer(
            **config.trainer,
            callbacks=callbacks,
            logger=logger
        )
    device = torch.device(f"cuda:{trainer.local_rank}")
    if trainer.is_global_zero:
        save_dir = f"{config.ckpt_dir}/{config.exp_name}"
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(config, f"{save_dir}/config.yaml")

    model = module(config=config, device=device)
    
    if config.data.dataloader == 'FuGuang_ShardNPZDatasetXC_DMD_all':
        train_dataset = FuGuang_ShardNPZDatasetXC_DMD_all(cfg=config)
    elif config.data.dataloader == 'FuGuang_ShardNPZDatasetXC_V2V':
        train_dataset = FuGuang_ShardNPZDatasetXC_V2V(cfg=config)
    else:
        raise ValueError(f"Invalid dataloader: {config.data.dataloader}")


    # TODO need to add this batch sampler stuff 
    if config.model.get('sp_size', 1) > 1:
        from datasets.sampler import SPAwareDistributedSampler
        rank = trainer.global_rank
        world_size = trainer.world_size
        sampler = SPAwareDistributedSampler(
            sp_size=config.model.sp_size,
            dataset=train_dataset,
            num_replicas=world_size,
            rank=rank,
        )
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=sampler, 
            dataset=train_dataset.data_list if hasattr(train_dataset, "data_list") else None, 
            batch_size=config.data.train_bs,
            sampling_anime_ratio=train_dataset.sampling_anime_ratio if hasattr(train_dataset, "sampling_anime_ratio") else 0.05,
            anime_idxs_len=train_dataset.anime_idxs_len if hasattr(train_dataset, "anime_idxs_len") else 0,
        )     
    else:
        batch_sampler_generator = torch.Generator().manual_seed(config.seed + trainer.global_rank)
        sampler = RandomSampler(train_dataset, generator=batch_sampler_generator)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=sampler, 
            dataset=train_dataset.data_list if hasattr(train_dataset, "data_list") else None, 
            batch_size=config.data.train_bs,
            sampling_anime_ratio=train_dataset.sampling_anime_ratio if hasattr(train_dataset, "sampling_anime_ratio") else 0.05,
            anime_idxs_len=train_dataset.anime_idxs_len if hasattr(train_dataset, "anime_idxs_len") else 0 ,
        )


    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=sampler,
        batch_size=config.data.train_bs,
        # Remove shuffle parameter when sampler is used
        # shuffle=config.data.shuffle if sampler is not None else False,
        num_workers=config.data.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=8,
        collate_fn=collate_fn if config.data.dataloader == "ShardNPZDatasetXC_DMD_all" else None,
    )
    rank_zero_info(model)

    resume_state_dict = False
    trainer.fit(model, train_dataloader, ckpt_path=config.resume_ckpt if not resume_state_dict else None)


def run(config="./configs/config.yaml", devices=1, num_nodes=1):
    cfg = OmegaConf.load(config)
    if "defaults" in cfg:
        config_dir = os.path.dirname(config)
        base_cfg = OmegaConf.create({})
        for default_config in cfg.defaults:
            if isinstance(default_config, str):
                default_path = os.path.join(config_dir, default_config)
                if os.path.exists(default_path):
                    try:
                        default_cfg = OmegaConf.load(default_path)
                        base_cfg = OmegaConf.merge(base_cfg, default_cfg)
                    except Exception as e:
                        raise
                else:
                    print(f"[Warning] {default_path} not found")
        
        main_cfg = OmegaConf.create(cfg)
        if "defaults" in main_cfg:
            del main_cfg["defaults"]
        
        cfg = OmegaConf.merge(base_cfg, main_cfg)

        try:
            resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
            cfg = OmegaConf.create(resolved_cfg)
        except Exception as e:
            print(f"[Warning] {e}")
    else:
        print("[Warning] No defaults found, using main config file")

    cfg.exp_name = os.path.basename(config)[:-5]
    cfg.trainer.devices = devices
    cfg.trainer.num_nodes = int(os.environ.get("SLURM_NNODES", 1))
    main(cfg)

if __name__ == "__main__":
    fire.Fire(run)
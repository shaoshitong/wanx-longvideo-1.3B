import os

import torch
import deepspeed
import contextlib
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

# from deepspeed.ops.adam import DeepSpeedCPUAdam
import numpy as np
# from pytorch_lightning.utilities import rank_zero_only
from deepspeed.runtime.zero import GatheredParameters
import torch.nn as nn
class DSEma(nn.Module):
    def __init__(self, model, decay=0.999, use_num_updates=True, rank=None, use_deepspeed=True):
        super().__init__()
        if decay < 0.0 or decay > 1.0:
            raise ValueError('Decay must be between 0 and 1')

        self.m_name2s_name = {}
        self.decay = decay
        self.num_updates = 0 if use_num_updates else -1
        self.use_deepspeed = use_deepspeed
        self.collected_params = []
        # print(f"Start register_buffer at {rank=} {self.use_deepspeed=}")
        if self.use_deepspeed:
            if rank == 0:
                with GatheredParameters(model.parameters(), fwd_module=self):
                    for name, p in model.named_parameters():
                        s_name = name.replace('.', '')
                        self.m_name2s_name.update({name: s_name})
                        self.register_buffer(s_name, p.clone().detach().data)
                        # remove as '.'-character is not allowed in buffers
        else:
            for name, p in model.named_parameters():
                # make sure all params are initialized after model.requires_grad_()
                s_name = name.replace('.', '')
                self.m_name2s_name.update({name: s_name})
                self.register_buffer(s_name, p.clone().detach().data)
        # print(f"Finish register_buffer at {rank=} {self.use_deepspeed=}")

    def forward(self, model):
        decay = self.decay

        if self.num_updates >= 0:
            self.num_updates += 1
            decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

        one_minus_decay = 1.0 - decay
        shadow_params = dict(self.named_buffers())

        with torch.no_grad():
            if self.use_deepspeed:
                with GatheredParameters(model.parameters()):
                    if deepspeed.comm.get_rank() == 0:
                        m_param = dict(model.named_parameters())

                        for key in m_param:
                            sname = self.m_name2s_name[key]
                            shadow_params[sname] = shadow_params[sname].type_as(m_param[key])
                            shadow_params[sname].sub_(one_minus_decay * (shadow_params[sname] - m_param[key]))
            else:
                m_param = dict(model.named_parameters())
                for key in m_param:
                    sname = self.m_name2s_name[key]
                    shadow_params[sname] = shadow_params[sname].type_as(m_param[key])
                    shadow_params[sname].sub_(one_minus_decay * (shadow_params[sname] - m_param[key]))

    def copy_to(self, model):
        shadow_params = dict(self.named_buffers())
        if self.use_deepspeed:
            with GatheredParameters(model.parameters(), modifier_rank=0):
                if deepspeed.comm.get_rank() == 0:
                    m_param = dict(model.named_parameters())
                    for key in m_param:
                        m_param[key].data.copy_(shadow_params[self.m_name2s_name[key]].data)
        else:
            m_param = dict(model.named_parameters())
            for key in m_param:
                m_param[key].data.copy_(shadow_params[self.m_name2s_name[key]].data)

    def copy_to_non_distributed(self, model):
        shadow_params = dict(self.named_buffers())
        m_param = dict(model.named_parameters())
        for key in m_param:
            m_param[key].data.copy_(shadow_params[self.m_name2s_name[key]].data)

    def store(self, model):
        """
        Save the current parameters for restoring later.
        Args:
          model: A model that parameters will be stored
        """
        if self.use_deepspeed:
            with GatheredParameters(model.parameters()):
                if deepspeed.comm.get_rank() == 0:
                    parameters = model.parameters()
                    self.collected_params = [param.clone() for param in parameters]
        else:
            parameters = model.parameters()
            self.collected_params = [param.clone() for param in parameters]

    def restore(self, model):
        """
        Restore the parameters stored with the `store` method.
        Useful to validate the model with EMA parameters without affecting the
        original optimization process. Store the parameters before the
        `copy_to` method. After validation (or model saving), use this to
        restore the former parameters.
        Args:
          model: A model that to restore its parameters.
        """
        if self.use_deepspeed:
            with GatheredParameters(model.parameters(), modifier_rank=0):
                if deepspeed.comm.get_rank() == 0:
                    parameters = model.parameters()
                    for c_param, param in zip(self.collected_params, parameters):
                        param.data.copy_(c_param.data)
        else:
            parameters = model.parameters()
            for c_param, param in zip(self.collected_params, parameters):
                param.data.copy_(c_param.data)
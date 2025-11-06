from collections import defaultdict

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import NeptuneLogger


class NeptuneLoggerCallback(Callback):
    def __init__(self, logger: NeptuneLogger, bulk_upload_frequency: int):
        super().__init__()

        self.logger = logger
        self.training_cache = defaultdict(list)
        self.bulk_upload_frequency = bulk_upload_frequency

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.global_rank == 0:
            batch_size = batch.shape[0]
            for idx, pil_image in enumerate(outputs):
                image_name = batch_size * batch_idx + idx
                self.logger.experiment[f"images/step{trainer.global_step:07d}_image{image_name:03d}.png"].upload(
                    pil_image
                )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_rank == 0:
            self.training_cache[trainer.global_step] = outputs["log"]

            if len(self.training_cache) == self.bulk_upload_frequency:
                steps = list(self.training_cache.keys())
                for key in outputs["log"].keys():
                    values = [self.training_cache[step][key] for step in steps]
                    self.logger.experiment[key].extend(values, steps=steps)

                self.training_cache.clear()

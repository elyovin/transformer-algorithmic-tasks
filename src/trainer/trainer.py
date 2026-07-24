from src.evaluation.algo_eval import exact_match_at_length, token_accuracy_at_length
from src.evaluation.attention_stats import measure_attention
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def _evaluation_epoch(self, epoch, part, dataloader):
        """Run the standard evaluation, then (on ``val``) log the greedy
        autoregressive OOD length sweep **and** the mechanistic attention stats.

        Both are task-generic: the ``val`` dataset is used directly as the eval
        task (it exposes ``eval_problem/prompt_ids/answer_ids/max_new_tokens``), so
        this works for addition and every algorithmic task without task-specific
        code. Logged for analysis only; model selection stays on the teacher-forced
        ``val_ExactMatch`` monitor. Configure via ``trainer.ood_sweep``
        (``lengths``, ``n_samples``, ``seed``); omit it to disable.
        """
        logs = super()._evaluation_epoch(epoch, part, dataloader)

        ood_cfg = self.cfg_trainer.get("ood_sweep")
        if ood_cfg is None or part != "val" or self.writer is None:
            return logs

        task = dataloader.dataset  # the val dataset is the eval task
        # super() already set the writer step/part to this val epoch.
        for length in ood_cfg.lengths:
            acc, _ = exact_match_at_length(
                self.model,
                task,
                length,
                ood_cfg.n_samples,
                seed=ood_cfg.seed,
                device=self.device,
                batch_size=self.config.dataloader.batch_size,
            )
            self.writer.add_scalar(f"OOD_ExactMatch_len{length}", acc)
            logs[f"OOD_ExactMatch_len{length}"] = acc

            # Teacher-forced per-token accuracy: separates real per-token
            # robustness from the exact-match ~= p**answer_len threshold (matters
            # for multi-token answers; ~= exact match for single-token tasks).
            tok = token_accuracy_at_length(
                self.model,
                task,
                length,
                ood_cfg.n_samples,
                seed=ood_cfg.seed,
                device=self.device,
                batch_size=self.config.dataloader.batch_size,
            )
            self.writer.add_scalar(f"OOD_TokenAcc_len{length}", tok)
            logs[f"OOD_TokenAcc_len{length}"] = tok

            if ood_cfg.get("attention_stats", True):
                n_attn = min(ood_cfg.get("attention_samples", 64), ood_cfg.n_samples)
                stats = measure_attention(
                    self.model,
                    task,
                    length,
                    n_attn,
                    seed=ood_cfg.seed,
                    device=self.device,
                )
                for name, value in stats.items():
                    self.writer.add_scalar(f"{name}_len{length}", value)
                    logs[f"{name}_len{length}"] = value

        return logs

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            # Measure the norm before the optimizer step (grads are still the
            # clipped ones; _clip_grad_norm returns the pre-clip total).
            self._last_grad_norm = self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                # Never step past total_steps (e.g. OneCycleLR raises when
                # exhausted, which can happen when resuming across runs). Uses the
                # scheduler's own last_epoch so it is correct after a resume.
                total_steps = getattr(self.lr_scheduler, "total_steps", None)
                if total_steps is None or self.lr_scheduler.last_epoch < total_steps:
                    self.lr_scheduler.step()

        # Weight aggregates by batch size so averages are correct even when the
        # last batch is smaller than the rest.
        batch_size = batch["input_ids"].shape[0]

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item(), n=batch_size)

        for met in metric_funcs:
            metrics.update(met.name, met(**batch), n=batch_size)
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            # Log Stuff
            pass
        else:
            # Log Stuff
            pass

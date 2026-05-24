import os
import os.path as osp
import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler

from tqdm import tqdm
from trainers.losses import LogitAdjustedLoss
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

CUSTOM_TEMPLATES = {
    'OxfordPets': 'a photo of a {}, a type of pet.',
    'OxfordFlowers': 'a photo of a {}, a type of flower.',
    'FGVCAircraft': 'a photo of a {}, a type of aircraft.',
    'DescribableTextures': '{} texture.',
    'EuroSAT': 'a centered satellite photo of {}.',
    'StanfordCars': 'a photo of a {}.',
    'Food101': 'a photo of a {}, a type of food.',
    'SUN397': 'a photo of a {}.',
    'Caltech101': 'a photo of a {}.',
    'UCF101': 'a photo of a person doing {}.',
    'ImageNet': 'a photo of a {}.',
    'ImageNetSketch': 'a photo of a {}.',
    'ImageNetV2': 'a photo of a {}.',
    'ImageNetA': 'a photo of a {}.',
    'ImageNetR': 'a photo of a {}.',
}


def lbo_gamma_schedule(total_epochs: int, base_gamma: float, final_gamma: float = 0.0, warmup_epochs: int = 0):
    """Cosine schedule for LBO learning rate γ (paper Sec.3.2.3)."""

    def lr_fn(epoch: int) -> float:
        if epoch <= 0:
            return base_gamma
        if epoch >= total_epochs:
            return final_gamma
        progress = epoch / float(max(1, total_epochs))
        return final_gamma + (base_gamma - final_gamma) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_fn


def load_clip_to_cpu(cfg, model_name="LAMP"):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    tl = list(cfg.TRAINER.LAMP.REP_LAYERS)
    assert len(tl) > 0, "TRAINER.LAMP.REP_LAYERS (or SHARED_LAYERS) must be non-empty for LAMP"
    M, K = int(cfg.TRAINER.LAMP.M), int(cfg.TRAINER.LAMP.K)
    assert 1 <= K <= M, f"LAMP requires 1 <= K <= M, got K={K}, M={M}"
    design_details = {
        "trainer": "LAMP",
        "rep_tokens_layers": tl,
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
        "maple_length": getattr(cfg.TRAINER.MAPLE, "N_CTX", 2),
        "lamp_M": int(cfg.TRAINER.LAMP.M),
        "lamp_K": int(cfg.TRAINER.LAMP.K),
        "lamp_S": int(getattr(cfg.TRAINER.LAMP, "MSP_TOKENS", 4)),
        "lamp_D": int(cfg.TRAINER.LAMP.REP_DIM),
        "lamp_retrieval_mode": str(getattr(cfg.TRAINER.LAMP, "RETRIEVAL_MODE", "visual")),
    }
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


class TextEncoder_LAMP(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.lamp_bank = clip_model.visual.lamp_bank
        self.n_prompt = clip_model.visual._lamp_K + clip_model.visual._lamp_S

    def forward(self, prompts, tokenized_prompts, spi):
        x = prompts + self.positional_embedding.type(self.dtype)[: prompts.shape[1], :]
        x = x.permute(1, 0, 2)
        eot_index = tokenized_prompts.argmax(dim=-1)
        x = self.transformer([x, self.lamp_bank, eot_index], lbo_bias=None, K=None, spi=spi)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        nx = self.n_prompt
        x = x[torch.arange(x.shape[0], device=x.device), eot_index + nx] @ self.text_projection
        return x


class PromptLearner(nn.Module):
    """Frozen class tokens + zero placeholders for LAMP (K+S) slots after SOS (paper Eq.7)."""

    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.dtype = clip_model.dtype
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})"

        self.K = int(cfg.TRAINER.LAMP.K)
        self.S = int(getattr(cfg.TRAINER.LAMP, "MSP_TOKENS", 4))
        self.n_prompt = self.K + self.S

        dataset = cfg.DATASET.NAME
        template = CUSTOM_TEMPLATES.get(dataset, "a photo of a {}.")
        tokenized_prompts = []
        for text in classnames:
            tokenized_prompts.append(clip.tokenize(template.format(text.replace('_', ' '))))
        self.register_buffer("tokenized_prompts", torch.cat(tokenized_prompts), persistent=False)

        with torch.no_grad():
            full = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", full[:, :1, :], persistent=False)
        self.register_buffer("token_suffix", full[:, 1:, :], persistent=False)

        ctx_len = clip_model.positional_embedding.shape[0]
        max_seq = 1 + self.n_prompt + self.token_suffix.shape[1]
        if max_seq > ctx_len:
            raise ValueError(
                f"LAMP text length {max_seq} exceeds CLIP context_length {ctx_len}. "
                f"Reduce K+S (now {self.n_prompt}) or shorten templates."
            )

    def forward(self, n_repeat: int = 1):
        """Returns (n_repeat * n_cls, 1+n_prompt+suffix_len, dim) token tensor for text encoder."""
        prefix = self.token_prefix
        suffix = self.token_suffix
        n_cls = prefix.shape[0]
        pad = torch.zeros(n_cls, self.n_prompt, prefix.shape[-1], device=prefix.device, dtype=self.dtype)
        prompts = torch.cat([prefix, pad, suffix], dim=1)
        if n_repeat > 1:
            prompts = prompts.unsqueeze(0).expand(n_repeat, n_cls, prompts.shape[1], prompts.shape[2]).reshape(
                n_repeat * n_cls, prompts.shape[1], prompts.shape[2]
            )
            tok = self.tokenized_prompts.unsqueeze(0).expand(n_repeat, n_cls, -1).reshape(n_repeat * n_cls, -1)
        else:
            tok = self.tokenized_prompts
        return prompts, tok


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.cfg = cfg
        self.classnames = classnames
        self.n_cls = len(classnames)
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model).type(clip_model.dtype)
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.text_encoder = TextEncoder_LAMP(clip_model)
        self.dtype = clip_model.dtype
        self.K = int(cfg.TRAINER.LAMP.K)
        nl = len(cfg.TRAINER.LAMP.REP_LAYERS)
        M = int(cfg.TRAINER.LAMP.M)
        self.register_buffer("lbo_bias", torch.zeros(nl, M))

    def forward(self, image, lbo_bias=None):
        bsz = image.shape[0]
        if lbo_bias is None:
            lbo_bias = self.lbo_bias
        image_features, spi, load_mat, sim_vis = self.image_encoder(
            [image.type(self.dtype)], lbo_bias=lbo_bias, K=self.K
        )
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prompts, tok = self.prompt_learner(n_repeat=bsz)
        n_cls = self.n_cls
        if spi is not None:
            n_layers = spi.shape[0]
            spi_exp = spi.unsqueeze(2).expand(n_layers, bsz, n_cls, spi.shape[-1]).reshape(n_layers, bsz * n_cls, -1)
        else:
            spi_exp = None

        text_features = self.text_encoder(prompts, tok, spi_exp)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = text_features.view(bsz, n_cls, -1)

        logits = self.logit_scale.exp() * torch.einsum("bd,bcd->bc", image_features, text_features)
        return logits, image_features, text_features, load_mat, sim_vis


@TRAINER_REGISTRY.register()
class LAMP(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.LAMP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.all_classnames
        self.num_classes = len(classnames)

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg, "LAMP")

        if cfg.TRAINER.LAMP.PREC in ("fp32", "amp"):
            clip_model.float()

        phase = cfg.TRAINER.PHASE
        task = cfg.TRAINER.TASK
        self.task = task + phase
        if phase == "train" and task == "B2N":
            cachepath = osp.join(cfg.OUTPUT_DIR, "cache.txt")
            self.num_classes_all = len(classnames)
            self.num_classes_train = self.dm.dataset.num_classes
            self.save_variable([self.num_classes_all, self.num_classes_train], cachepath)

        self.dtype = clip_model.dtype
        print("Building custom CLIP (LAMP)")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        for name, param in self.model.named_parameters():
            train = ("prompt_learner" in name) or ("lamp_bank" in name)
            param.requires_grad_(train)

        enabled = {n for n, p in self.model.named_parameters() if p.requires_grad}
        print(f"Trainable: {sorted(enabled)}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)

        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.LAMP.PREC == "amp" else None

        use_la = getattr(cfg.TRAINER.LAMP, "USE_LOGIT_ADJUSTED", True)
        if use_la and hasattr(self.dm.dataset, "get_cls_num_list"):
            cls_num_list = torch.tensor(self.dm.dataset.get_cls_num_list(), dtype=torch.float32)
            self.criterion = LogitAdjustedLoss(cls_num_list=cls_num_list)
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.criterion.to(self.device)

        n_layers = len(cfg.TRAINER.LAMP.REP_LAYERS)
        M = int(cfg.TRAINER.LAMP.M)
        self.lbo_gamma_fn = lbo_gamma_schedule(
            cfg.OPTIM.MAX_EPOCH,
            float(getattr(cfg.TRAINER.LAMP, "LBO_LR_INIT", 5e-4)),
        )
        self.sim_loss_w = float(getattr(cfg.TRAINER.LAMP, "SIM_LOSS_W", 1.0))
        self.lbo_a = torch.zeros(n_layers, M)
        self.lbo_G = 0
        self._lbo_epoch_marker = -1
        self.new_class_lbo_calib = bool(getattr(cfg.TRAINER.LAMP, "NEW_CLASS_LBO_CALIB", True))
        self.log_lbo_stats = bool(getattr(cfg.TRAINER.LAMP, "LOG_LBO_STATS", False))
        self.lbo_stats_dir = getattr(cfg.TRAINER.LAMP, "LBO_STATS_DIR", "") or osp.join(cfg.OUTPUT_DIR, "lbo_stats")

    def _maybe_log_lbo_stats(self, load_mat):
        if not self.log_lbo_stats or load_mat is None:
            return
        import json

        out_dir = self.lbo_stats_dir
        os.makedirs(out_dir, exist_ok=True)
        rec = {
            "epoch": int(self.epoch),
            "batch": int(self.batch_idx),
            "load_mean": load_mat.detach().cpu().tolist(),
            "lbo_a": self.lbo_a.detach().cpu().tolist(),
            "lbo_bias": self.model.lbo_bias.detach().cpu().tolist(),
        }
        with open(osp.join(out_dir, f"epoch{self.epoch:03d}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    @torch.no_grad()
    def calibrate_lbo_on_unlabeled_new(self):
        """Transductive LBO bias calibration on unlabeled new-class train images (paper Sec.3.2.3)."""
        if not self.new_class_lbo_calib:
            return
        # B2N test uses DATASET.SUBSAMPLE_CLASSES=new; train_loader_x is unlabeled new-class train.
        loader = getattr(self.dm, "train_loader_x", None)
        if loader is None:
            print("[LAMP] NEW_CLASS_LBO_CALIB=True but train_loader_x is missing; skip calibration.")
            return
        calib_log = osp.join(self.cfg.OUTPUT_DIR, "lbo_calib_new.log")
        with open(calib_log, "w", encoding="utf-8") as f:
            f.write("LBO new-class calibration log\n")
        self.set_model_mode("eval")
        self.lbo_a.zero_()
        self.lbo_G = 0
        print("[LAMP] Calibrating LBO bias on unlabeled new-class train split ...")
        for batch in tqdm(loader, desc="LBO new-class calib"):
            inp, _ = self.parse_batch_train(batch)
            _, _, load_mat, _ = self.model(inp)
            if load_mat is None:
                continue
            self.lbo_G += 1
            g = max(1, self.lbo_G)
            ld = load_mat.detach().cpu()
            self.lbo_a = (g - 1) / g * self.lbo_a + ld / g
        K = int(self.cfg.TRAINER.LAMP.K)
        M = int(self.cfg.TRAINER.LAMP.M)
        target = K / float(M)
        gamma = self.lbo_gamma_fn(max(0, self.epoch))
        self.model.lbo_bias.add_(gamma * torch.sign(self.lbo_a.to(self.model.lbo_bias.device) - target))
        torch.save(
            {
                "lbo_bias": self.model.lbo_bias.detach().cpu(),
                "lbo_a": self.lbo_a.detach().cpu(),
            },
            osp.join(self.cfg.OUTPUT_DIR, "lbo_calib_state.pt"),
        )
        print(f"[LAMP] LBO calibration finished. Saved {calib_log} and lbo_calib_state.pt")

    def save_variable(self, v, fp):
        import pickle

        with open(fp, "wb") as f:
            pickle.dump(v, f, 0)

    def model_inference(self, input):
        out = self.model(input)[0]
        m = getattr(self, "num_classes_train", out.shape[-1])
        if self.task in ("B2Ntrainbase", "B2Ntestbase", "XDtrainall"):
            return out[..., :m]
        return out

    def forward_backward(self, batch):
        if self._lbo_epoch_marker != self.epoch:
            self._lbo_epoch_marker = self.epoch
            self.lbo_a.zero_()
            self.lbo_G = 0

        image, label = self.parse_batch_train(batch)
        logits, _, _, load_mat, sim_vis = self.model(image)

        loss = self.criterion(logits, label)
        if sim_vis is not None and self.sim_loss_w > 0:
            loss = loss + self.sim_loss_w * sim_vis

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        if load_mat is not None:
            with torch.no_grad():
                self.lbo_G += 1
                g = max(1, self.lbo_G)
                ld = load_mat.detach()
                if ld.device.type != "cpu":
                    ld = ld.cpu()
                self.lbo_a = self.lbo_a.to(ld.dtype)
                self.lbo_a = (g - 1) / g * self.lbo_a + ld / g
                K = int(self.cfg.TRAINER.LAMP.K)
                M = int(self.cfg.TRAINER.LAMP.M)
                target = K / float(M)
                gamma = self.lbo_gamma_fn(self.epoch)
                bbuf = self.model.lbo_bias
                delta = gamma * torch.sign(self.lbo_a.to(bbuf.device) - target)
                bbuf.add_(delta.to(dtype=bbuf.dtype))
            self._maybe_log_lbo_stats(load_mat)

        acc = compute_accuracy(logits, label)[0].item()
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return {"loss": loss.item(), "acc": acc}

    def parse_batch_train(self, batch):
        inp = batch["img"].to(self.device)
        lab = batch["label"].to(self.device)
        return inp, lab

    @torch.no_grad()
    def test(self, split=None):
        self.set_model_mode("eval")
        self.evaluator.reset()
        sub_cls = self.cfg.DATASET.SUBSAMPLE_CLASSES
        task = self.cfg.TASK
        split = split or self.cfg.TEST.SPLIT
        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"
            data_loader = self.test_loader

        print(f"Evaluate on *{split}-{sub_cls}* set")
        if sub_cls == "new" and self.new_class_lbo_calib:
            self.calibrate_lbo_on_unlabeled_new()
        for batch in tqdm(data_loader):
            inp, lab = self.parse_batch_test(batch)
            logits = self.model(inp)[0]
            self.evaluator.process(logits, lab)
        results = self.evaluator.evaluate()
        for k, v in results.items():
            self.write_scalar(f"{split}/{k}", v, self.epoch)
        import json

        metrics_path = osp.join(self.cfg.OUTPUT_DIR, f"metrics_{split}_{sub_cls}.json")
        payload = {
            "split": split,
            "subsample_classes": sub_cls,
            "epoch": int(self.epoch),
            "results": results,
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[LAMP] Wrote metrics to {metrics_path}")
        return list(results.values())[0]

    def load_model(self, directory, epoch=None):
        if not directory:
            print("load_model skipped: no directory")
            return
        for name in self.get_model_names():
            model_path_prefix = osp.join(directory, name)
            model_path = None
            for file in os.listdir(model_path_prefix):
                if "model-best.pth" in file:
                    model_path = osp.join(model_path_prefix, file)
                    break
                if "model.pth" in file:
                    model_path = osp.join(model_path_prefix, file)
            if model_path is None or not osp.exists(model_path):
                raise FileNotFoundError(model_path_prefix)
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            state_dict = {k: v for k, v in state_dict.items() if "tokenized_prompts" not in k}
            print(f"Loading {name} from {model_path} (epoch={checkpoint.get('epoch')})")
            self._models[name].load_state_dict(state_dict, strict=False)
